"""Play a shot on a TableState with pooltool and report what happened.

Works for any game: the table size, ball size and pocket openings come from a
GameTable (mr147.snooker.table.SNOOKER_TABLE, mr147.pool.table.POOL_TABLE, ...).

pooltool uses different coordinates from the rest of the code:

    ours:     (0, 0) at the table centre, x along the length, y across.
    pooltool: (0, 0) at a corner,         x across the width, y along the length.

So x and y swap and shift. All conversion happens in this file and nowhere else.
"""

import math
from dataclasses import dataclass, field

import attrs
import numpy as np
import pooltool as pt
from pooltool.evolution.event_based import simulate as pt_loop
from pooltool.objects.ball.datatypes import BallState
from pooltool.objects import PocketTableSpecs, SnookerTableSpecs

from mr147.game_table import GameTable, Position
from mr147.interfaces.cue_arm import Shot
from mr147.physics import fast_loop
from mr147.physics.rack_contact import push_apart
from mr147.snooker.table import SNOOKER_TABLE
from mr147.table_memory.table_state import TableState

_CUSHION_EVENTS = {pt.EventType.BALL_LINEAR_CUSHION, pt.EventType.BALL_CIRCULAR_CUSHION}


@dataclass(frozen=True)
class ShotResult:
    final_table: TableState  # balls still on the table, where they stopped
    potted_ball_ids: tuple[str, ...]  # in the order they went down
    first_ball_hit: str | None  # the first ball the cue ball touched
    first_ball_hit_direction_deg: float | None  # which way that ball moved off
    cue_ball_path: tuple[Position, ...]  # cue ball position at each bounce/collision
    pockets_entered: tuple[int, ...] = ()  # pocket (index into PhysicsSimulator.pockets) for each potted ball
    cushion_after_first_hit: bool = False  # did any ball touch a cushion after the first contact?
    cue_ball_hits: tuple[str, ...] = ()  # every ball the cue ball touched, in order (first_ball_hit first)
    # What happened to first_ball_hit from the moment it was struck: one entry per event
    # it took part in, (what, where it was, which way it moved off). `what` is "ball",
    # "cushion", "pocket" or "motion" (it started rolling, stopped, ...). Direction is
    # None once it has stopped. Used to aim bank shots.
    first_ball_path: tuple[tuple[str, Position, float | None], ...] = ()
    # Balls the simulator let slip out past the cushions through a pocket's jaws without
    # counting them as down (a pooltool glitch: they come to rest where the rail would be).
    # They are counted as potted (in the nearest pocket) and also listed here, so the
    # planner can refuse shots that only "work" through the glitch.
    escaped_ball_ids: tuple[str, ...] = ()
    # The simulation was stopped at MAX_EVENTS (a ball rattling for ever between two jaws):
    # every ball froze where it was at that moment, so the end positions can't be relied on.
    cut_short: bool = False
    # The smallest x each object ball that moved reached (x runs from the head end, negative,
    # to the foot end), read at its events. Chinese 8-ball counts the balls a break
    # sends back over the head string.
    lowest_x: dict[str, float] = field(default_factory=dict)

    @property
    def unreliable(self) -> bool:
        """A simulator glitch shaped this result: the planner must not choose the shot."""
        return self.cut_short or bool(self.escaped_ball_ids)


def _involves_ball(event, ball_id: str) -> bool:
    """Is this ball one of the event's agents? (Cushion segments have ids like "1" too.)"""
    return any(a.agent_type == pt.events.AgentType.BALL and a.id == ball_id for a in event.agents)


def _clear_of(x: float, y: float, from_x: float, from_y: float, far: float,
              least: float | None = None) -> Position:
    """(x, y), moved straight away from the other point until it is at least `far` from it."""
    away = math.hypot(x - from_x, y - from_y)
    if away >= far - 1e-9 or away < (far / 2 if least is None else least):  # clear, or too deep to tell the way out
        return x, y
    return from_x + (x - from_x) * far / away, from_y + (y - from_y) * far / away


def from_pooltool_velocity(pooltool_velocity) -> float:
    """Direction of a pooltool velocity vector, in our degrees."""
    vx, vy = pooltool_velocity[0], pooltool_velocity[1]
    return math.degrees(math.atan2(vx, vy))  # (vx, vy) in pooltool is (vy, vx) in ours


def to_pooltool_direction(direction_deg: float) -> float:
    """Swapping x and y mirrors angles about the 45 degree line: a -> 90 - a."""
    return (90.0 - direction_deg) % 360


# A rack counts as tight when at least this many pairs of balls are this close (metres):
# a 9-ball rack has 16 touching pairs, 15 balls have 30.
TIGHT_RACK_CONTACTS = 12
TIGHT_GAP = 0.0015
CLEAR_GAP = 0.00001  # metres; see PhysicsSimulator.on_the_cloth
HANGS_WITHIN = 0.005  # metres: a ball this little over a hole is really on its edge
MAX_EVENTS = 1000  # per shot; see PhysicsSimulator._run


class PhysicsSimulator:
    def __init__(self, table: GameTable = SNOOKER_TABLE):
        self.table = table
        if table.simulator_style == "snooker":
            specs_type, game_type = SnookerTableSpecs, pt.GameType.SNOOKER
        elif table.simulator_style == "pool":
            specs_type, game_type = PocketTableSpecs, pt.GameType.NINEBALL
        else:
            raise ValueError(f"unknown simulator_style {table.simulator_style!r}")

        jaws = {}
        if table.jaws == "rounded" and table.simulator_style == "pool":
            # Snooker-style pockets on a pool table (Chinese 8-ball): pooltool's rounded
            # snooker jaws, scaled up for the bigger pool ball. The holes stay pool size
            # (a snooker-sized corner hole would reach out past the jaws onto the cloth).
            snooker, k = SnookerTableSpecs(), 0.05715 / 0.0525
            jaws = {name: getattr(snooker, name) * k for name in (
                "corner_pocket_depth", "corner_jaw_radius", "side_pocket_depth", "side_pocket_radius", "side_jaw_radius")}
            jaws.update(corner_pocket_angle=0.0, side_pocket_angle=0.0, corner_pocket_radius=0.062)
            # A ball is down once its centre is in the hole, so the middle hole must sit
            # behind the narrowest point between the rounded jaws (one jaw radius back from
            # the cushion line), or balls drop before they have passed the jaws.
            jaws["side_pocket_depth"] = jaws["side_jaw_radius"] + jaws["side_pocket_radius"]
            # Corners: the American table's hole edge is about 3 cm past the narrowest point
            # (its shelf); the same here. pooltool puts the hole centre `depth` in from the corner.
            jaws["corner_pocket_depth"] = 0.095
        elif table.jaws != "angled" and table.simulator_style == "pool":
            raise ValueError(f"unknown jaws {table.jaws!r}")
        specs = specs_type(
            l=table.length,
            w=table.width,
            corner_pocket_width=table.corner_pocket_opening,
            side_pocket_width=table.middle_pocket_opening,
            **jaws,
        )
        self.pooltool_table = pt.Table.from_table_specs(specs)
        self._table_shape = fast_loop.TableShape(self.pooltool_table)
        segments = self.pooltool_table.cushion_segments
        self._cushion_lines = [(*map(float, s.p1[:2]), *map(float, s.p2[:2])) for s in segments.linear.values()]
        self._holes = [(float(p.center[0]), float(p.center[1]), float(p.radius))
                       for p in self.pooltool_table.pockets.values()]
        self._cushion_arcs = [(float(a.center[0]), float(a.center[1]), float(a.radius))
                              for a in segments.circular.values()]

        ball = pt.BallParams.default(game_type=game_type)
        self._ball_params = attrs.asdict(attrs.evolve(ball, R=table.ball_radius))

        pockets_by_name = sorted(self.pooltool_table.pockets.items())
        self.pocket_names: list[str] = [name for name, _ in pockets_by_name]
        self.pockets: list[Position] = [self.from_pooltool_position(p.center) for _, p in pockets_by_name]

    @property
    def pocket_radii(self) -> list[float]:
        """Radius of each pocket's hole (where a ball counts as down), same order as `pockets`."""
        return [float(p.radius) for _, p in sorted(self.pooltool_table.pockets.items())]

    def cushion_outline(self, points_per_jaw: int = 8) -> list[Position]:
        """The cushion noses all the way round, as one closed outline (for drawing).

        Straight cushions and jaw facings joined by the rounded jaw tips, going into
        each pocket's mouth and across it. Balls roll inside this line.
        """
        segments = self.pooltool_table.cushion_segments
        pieces = [[self.from_pooltool_position(seg.p1), self.from_pooltool_position(seg.p2)]
                  for seg in segments.linear.values()]
        ends = [p for piece in pieces for p in (piece[0], piece[-1])]
        for arc in segments.circular.values():
            c, r = self.from_pooltool_position(arc.center), float(arc.radius)
            # The arc runs between the two straight ends that touch it.
            touching = sorted(ends, key=lambda p: abs(math.dist(p, c) - r) + 0.01 * math.dist(p, c))[:2]
            a0, a1 = (math.atan2(p[1] - c[1], p[0] - c[0]) for p in touching)
            turn = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi  # the short way round
            pieces.append([(c[0] + r * math.cos(a0 + turn * i / points_per_jaw),
                            c[1] + r * math.sin(a0 + turn * i / points_per_jaw)) for i in range(points_per_jaw + 1)])
        # Chain the pieces end to end (across a pocket the next piece is the far jaw).
        outline = pieces.pop(0)
        while pieces:
            tail = outline[-1]
            i, flip = min(((i, f) for i in range(len(pieces)) for f in (False, True)),
                          key=lambda t: math.dist(tail, pieces[t[0]][-1 if t[1] else 0]))
            piece = pieces.pop(i)
            outline.extend(piece[::-1] if flip else piece)
        return outline

    # ---- coordinate conversion -------------------------------------------------------

    def to_pooltool_position(self, position: Position) -> tuple[float, float]:
        x, y = position
        return (y + self.table.width / 2, x + self.table.length / 2)

    def from_pooltool_position(self, pooltool_xyz) -> Position:
        px, py = float(pooltool_xyz[0]), float(pooltool_xyz[1])
        return (py - self.table.length / 2, px - self.table.width / 2)

    # ---- simulation ------------------------------------------------------------------

    def simulate(self, table: TableState, shot: Shot) -> ShotResult:
        """Play `shot` on `table` and let every ball come to rest."""
        system = self._run(table, shot, keep_history=False)
        return self._read_result(system, cue_ball_start=table.positions[self.table.cue_ball])

    def work_ahead(self, jobs) -> None:
        """A hint that these (table, shot) pairs are needed next. See SimulatorWithHelpers."""

    def work_ahead_running(self, function, list_of_arguments) -> None:
        """A hint that function(simulator, *arguments) is run next for each of these."""

    def simulate_motion(self, table: TableState, shot: Shot, fps: float = 30.0) -> tuple[ShotResult, list[dict[str, Position]]]:
        """Like simulate(), plus where every ball is at each moment (for animations).

        Returns the result and one {ball id: position} per frame, `fps` frames a
        second, from the strike until everything stops. A potted ball drops out of
        the frames once it is in the pocket.
        """
        system = self._run(table, shot)
        result = self._read_result(system, cue_ball_start=table.positions[self.table.cue_ball])
        moving = pt.continuize(system, dt=1.0 / fps, inplace=False)
        histories = {ball_id: ball.history_cts.states for ball_id, ball in moving.balls.items()}
        n = max(len(h) for h in histories.values())
        frames = []
        for i in range(n):
            frame = {}
            for ball_id, states in histories.items():
                state = states[min(i, len(states) - 1)]
                if state.s != pt.constants.pocketed:
                    frame[ball_id] = self.from_pooltool_position(state.rvw[0])
            frames.append(frame)
        return result, frames

    def on_the_cloth(self, table: TableState) -> TableState:
        """The same table, with balls that touch or overlap a cushion, each other or the edge of a
        pocket's hole moved just clear.

        Half a millimetre of camera error is enough to place a ball a hair inside another or inside
        a cushion. Real balls can't be there, and pooltool only notices things *arriving* at each
        other: whatever starts out touching rolls straight through. Of 121 hits on a ball frozen to
        a long rail, 45 left it inside the wood; a cue ball frozen to a ball went through it; and a
        cue ball seen 0.3 mm over the edge of a hole dropped at once, whatever the shot.
        A tight rack is left alone: the break has its own way with touching balls.
        """
        places = {b: self.to_pooltool_position(p) for b, p in table.positions.items()}
        reach, r = 2 * self.table.ball_radius + CLEAR_GAP, self.table.ball_radius + CLEAR_GAP
        moved_any = False
        for _ in range(5):  # clear of one thing can be into the next
            moved = False
            todo = list(places)
            for i, a in enumerate(todo):
                for b in todo[i + 1:]:
                    (xa, ya), (xb, yb) = places[a], places[b]
                    if abs(xa - xb) >= reach or abs(ya - yb) >= reach:
                        continue
                    gap = math.hypot(xa - xb, ya - yb)
                    if reach / 2 < gap < reach - 1e-9:
                        if not moved_any and self._has_tight_rack(table):
                            return table
                        k = (reach - gap) / (2 * gap)
                        places[a] = xa + k * (xa - xb), ya + k * (ya - yb)
                        places[b] = xb - k * (xa - xb), yb - k * (ya - yb)
                        moved = moved_any = True
            for b, (x, y) in places.items():
                if r < x < self.table.width - r and r < y < self.table.length - r:
                    continue
                clear = self._off_the_cushions(x, y, r)
                if clear != (x, y):
                    places[b] = clear
                    moved = moved_any = True
            if not moved:
                break
        return TableState({b: self.from_pooltool_position(p) for b, p in places.items()}) if moved_any else table

    def _off_the_cushions(self, x: float, y: float, r: float) -> Position:
        """(x, y) in pooltool's axes, moved until it is r from every cushion nose and jaw."""
        for x1, y1, x2, y2 in self._cushion_lines:
            dx, dy = x2 - x1, y2 - y1
            along = ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)
            if 0.0 <= along <= 1.0:
                x, y = _clear_of(x, y, x1 + along * dx, y1 + along * dy, r)
        for cx, cy, radius in self._cushion_arcs:
            x, y = _clear_of(x, y, cx, cy, radius + r, least=radius)
        for cx, cy, radius in self._holes:  # over the hole a ball would have dropped: it hangs on the edge
            x, y = _clear_of(x, y, cx, cy, radius + CLEAR_GAP, least=radius - HANGS_WITHIN)
        return x, y

    def _run(self, table: TableState, shot: Shot, keep_history: bool = True) -> "pt.System":
        table = self.on_the_cloth(table)
        balls = {
            ball_id: pt.Ball.create(ball_id, xy=self.to_pooltool_position(position), **self._ball_params)
            for ball_id, position in table.positions.items()
        }
        cue = pt.Cue(cue_ball_id=self.table.cue_ball)
        cue.set_state(
            V0=shot.speed,
            phi=to_pooltool_direction(shot.direction_deg),
            theta=shot.elevation_deg,
            a=shot.side,
            b=shot.height,
        )
        system = pt.System(cue=cue, table=self.pooltool_table, balls=balls)
        if self.table.rack_contact == "together" and self._has_tight_rack(table):
            self._simulate_break(system)
            return system
        # A ball can get trapped bouncing between two rounded jaws (tight Chinese 8-ball
        # pockets), and pooltool then never finishes. The longest of 300 hard 15-ball breaks
        # took 223 events, so stop at MAX_EVENTS, leave the trapped ball in the jaws and
        # mark the result `cut_short`.
        if keep_history or shot.speed <= 0:
            pt.simulate(system, inplace=True, max_events=MAX_EVENTS)
        else:
            fast_loop.simulate(system, self._table_shape, MAX_EVENTS)
        return system

    def _has_tight_rack(self, table: TableState) -> bool:
        """Are most of a rack's balls still touching (or as good as)?"""
        reach = self.table.ball_diameter + TIGHT_GAP
        spots = [p for b, p in table.positions.items() if b != self.table.cue_ball]
        return sum(math.dist(p, q) < reach for i, p in enumerate(spots) for q in spots[:i]) >= TIGHT_RACK_CONTACTS

    def _simulate_break(self, system: pt.System) -> None:
        """pt.simulate(), except that the cue ball's first hit on the balls is worked out with
        every ball pushing at once (rack_contact.py). The same steps as pooltool 0.5.0's loop."""
        cue_id, engine = self.table.cue_ball, pt_loop.DEFAULT_ENGINE
        system.reset_history()
        system._update_history(pt.events.null_event(time=0))
        strike = pt.events.stick_ball_collision(stick=system.cue, ball=system.balls[cue_id], time=0, set_initial=True)
        engine.resolver.resolve(system, strike)
        system._update_history(strike)

        pushed = False
        transitions, collisions = pt_loop.TransitionCache.create(system), pt_loop.CollisionCache.create()
        for _ in range(MAX_EVENTS + 1):
            event = pt_loop.get_next_event(system, transition_cache=transitions, collision_cache=collisions)
            if event.time == math.inf:
                system._update_history(pt.events.null_event(time=system.t))
                return
            pt_loop._evolve(system, event.time - system.t)
            if event.event_type == pt.EventType.BALL_BALL and not pushed:
                pushed = True
                self._push_rack_apart(system, event)
                # Every ball may have moved: what pooltool had worked out ahead is out of date.
                transitions, collisions = pt_loop.TransitionCache.create(system), pt_loop.CollisionCache.create()
            else:
                engine.resolver.resolve(system, event)
                transitions.update(event)
                collisions.invalidate(event)
                system._update_history(event)
        system.stop_balls()

    def _push_rack_apart(self, system: pt.System, first_hit) -> None:
        balls = list(system.balls.values())
        for agent in first_hit.agents:
            agent.set_initial(system.balls[agent.id])
        positions, velocities, spins = (np.array([b.state.rvw[k] for b in balls]) for k in range(3))
        took = push_apart(positions, velocities, spins, self.table.ball_radius, self._ball_params["m"],
                          self._ball_params["e_b"], self.table.length / 2, self.table.width / 2,
                          (self.table.width / 2, self.table.length / 2))
        now = system.t + took
        for ball, position, velocity, spin in zip(balls, positions, velocities, spins):
            moving = np.any(velocity) or np.any(spin)
            ball.state = BallState(np.array([position, velocity, spin]),
                                   pt.constants.sliding if moving else ball.state.s, now)
        for agent in first_hit.agents:
            agent.set_final(system.balls[agent.id])
        system._update_history(attrs.evolve(first_hit, time=now))

    def _read_result(self, system: pt.System, cue_ball_start: Position) -> ShotResult:
        cue_id = self.table.cue_ball

        # Where everything ended up.
        final_positions = {}
        for ball_id, ball in system.balls.items():
            if ball.state.s != pt.constants.pocketed:
                final_positions[ball_id] = self.from_pooltool_position(ball.state.rvw[0])

        # Go through the events in time order.
        potted: list[str] = []
        pockets_entered: list[int] = []
        first_ball_hit = None
        first_ball_hit_direction = None
        cushion_after_first_hit = False
        cue_ball_hits: list[str] = []
        cue_ball_path = [cue_ball_start]
        first_ball_path: list[tuple[str, Position, float | None]] = []
        lowest_x: dict[str, float] = {}
        for event in system.events:
            for agent in event.agents:
                if agent.agent_type == pt.events.AgentType.BALL and agent.id != cue_id:
                    x, _ = self.from_pooltool_position(event.get_ball(agent.id, initial=False).state.rvw[0])
                    lowest_x[agent.id] = min(x, lowest_x.get(agent.id, x))

            if first_ball_hit is not None and _involves_ball(event, first_ball_hit):
                first_ball_path.append(self._path_entry(event, first_ball_hit))

            if event.event_type == pt.EventType.BALL_POCKET:
                ball_id = next(i for i in event.ids if i in system.balls)
                pocket_id = next(i for i in event.ids if i in self.pooltool_table.pockets)
                potted.append(ball_id)
                pockets_entered.append(self.pocket_names.index(pocket_id))

            if event.event_type in _CUSHION_EVENTS and first_ball_hit is not None:
                cushion_after_first_hit = True

            if cue_id in event.ids and event.event_type != pt.EventType.STICK_BALL:
                cue_ball_after = event.get_ball(cue_id, initial=False)
                cue_ball_path.append(self.from_pooltool_position(cue_ball_after.state.rvw[0]))

            is_cue_hit = event.event_type == pt.EventType.BALL_BALL and cue_id in event.ids
            if is_cue_hit:
                cue_ball_hits.append(next(i for i in event.ids if i != cue_id))
            if is_cue_hit and first_ball_hit is None:
                first_ball_hit = next(i for i in event.ids if i != cue_id)
                object_ball_after = event.get_ball(first_ball_hit, initial=False)
                first_ball_hit_direction = from_pooltool_velocity(object_ball_after.state.rvw[1])
                first_ball_path.append(self._path_entry(event, first_ball_hit))

        # Stopping at MAX_EVENTS also "stops" the balls already down, which puts them back
        # among the balls at rest (at the bottom of their pocket).
        for ball_id in potted:
            final_positions.pop(ball_id, None)

        escaped = self._escaped(final_positions)
        for ball_id in escaped:
            where = final_positions.pop(ball_id)
            potted.append(ball_id)
            pockets_entered.append(min(range(len(self.pockets)), key=lambda i: math.dist(self.pockets[i], where)))

        if cue_id in final_positions:
            cue_ball_path.append(final_positions[cue_id])

        return ShotResult(
            final_table=TableState(final_positions),
            potted_ball_ids=tuple(potted),
            first_ball_hit=first_ball_hit,
            first_ball_hit_direction_deg=first_ball_hit_direction,
            cue_ball_path=tuple(cue_ball_path),
            pockets_entered=tuple(pockets_entered),
            cushion_after_first_hit=cushion_after_first_hit,
            cue_ball_hits=tuple(cue_ball_hits),
            first_ball_path=tuple(first_ball_path),
            escaped_ball_ids=tuple(escaped),
            cut_short=len(system.events) > MAX_EVENTS,
            lowest_x=lowest_x,
        )

    def _escaped(self, final_positions: dict[str, Position]) -> list[str]:
        """Balls at rest well outside the cushion lines (more than a ball width plus a middle
        pocket's set-back beyond them): a ball can hang in the jaws, but never get that far."""
        margin = self.table.ball_diameter + 0.03
        return [b for b, (x, y) in final_positions.items()
                if abs(x) > self.table.length / 2 + margin or abs(y) > self.table.width / 2 + margin]

    def _path_entry(self, event, ball_id: str) -> tuple[str, Position, float | None]:
        if event.event_type == pt.EventType.BALL_BALL:
            what = "ball"
        elif event.event_type in _CUSHION_EVENTS:
            what = "cushion"
        elif event.event_type == pt.EventType.BALL_POCKET:
            what = "pocket"
        else:
            what = "motion"
        ball = event.get_ball(ball_id, initial=False)
        velocity = ball.state.rvw[1]
        moving = math.hypot(float(velocity[0]), float(velocity[1])) > 1e-9
        return what, self.from_pooltool_position(ball.state.rvw[0]), from_pooltool_velocity(velocity) if moving else None
