"""The shot search.

Works for any game. The game's own folder says what a shot must do (a ShotGoal)
and the simulator knows the table (a GameTable), so nothing here is snooker-
or pool-specific except the snooker shortcut `plan()`.

Given the table and the ball on, find the shot that pots it and leaves the cue
ball in a good place for the next ball. Cheapest filters first:

  1. List pots:        geometry lists every sensible (ball, pocket) pair;
                       keep the easiest few. Also a few banks (object ball off one
                       cushion into the pocket) and, when there is no direct pot,
                       kicks (cue ball off one cushion first). They compete on the
                       same score, so a bank is only chosen when it really is the
                       better shot. Still no direct pot: a backup of banks and
                       kicks off two or three cushions (mirror routes).
  2. Tune the aim:     ghost-ball aiming ignores "throw" (friction between the
                       balls), so adjust the direction in the simulator until the
                       object ball really heads for the pocket. For a bank, until it
                       comes off the cushion heading for the pocket (cushions don't
                       bounce like a mirror: speed and spin change the angle).
  3. Try variations:   simulate each pot at several speeds and spins. Keep those
                       that do the job (pot the ball on, cue ball stays on).
                       Score where the cue ball stops.
     Split search:     if balls are tied up, also try a wider range of speeds and
                       spins on the best pots, looking for shots that pot the ball
                       AND send the cue ball into the cluster ("split" shots).
  4. Stress test:      replay the best few with arm and camera error, then
                       re-test the top 3 with fresh replays (picking the best of
                       many short tests over-rates the winner). For every
                       replay that goes in, look one shot ahead: is there a next
                       ball to pot from where the cue ball stopped, and how open is
                       the table? A split changes the table differently every time,
                       so it is judged on these averages, never on one simulation.
  5. Choose:           score = chance it goes in
                               x chance there is a next ball afterwards (the safety net)
                               x quality of the position (easy next ball, open table).
                       This is "how likely the break carries on, and how well".

The robot then plays only this one shot, looks at the table again and plans the
next one (plan a little ahead, play one, replan).

Snookered (no pot at all, and no straight line to the ball on): plan_escape()
lists routes off one to three cushions onto the ball on (escape_routes.py, the
mirror method), corrects each aim in the simulator until the cue ball really
meets the ball, and picks the route that hits it most often with arm and camera
error added.
"""

import math
import random
from dataclasses import dataclass, field, replace

from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator, ShotResult
from mr147.shot_planner import escape_routes, pot_geometry
from mr147.shot_planner.escape_routes import EscapeOption
from mr147.shot_planner.pocket_window import PocketWindows
from mr147.shot_planner.pot_geometry import PotOption
from mr147.shot_planner.shot_goal import ShotGoal
from mr147.shot_planner.table_openness import ball_is_tied_up, table_openness
from mr147.shot_planner.uncertainty import Uncertainty
from mr147.snooker.balls import Colour
from mr147.snooker.table import Position
from mr147.table_memory.table_state import TableState


@dataclass
class PlannerSettings:
    pot_options_to_try: int = 6  # how many (ball, pocket) pairs to simulate
    # Combination shots (only for games whose ShotGoal asks for them): this many of
    # the easiest-looking ones are simulated alongside the ordinary pots.
    combinations_to_try: int = 3
    # Banks (object ball off one cushion) are always considered: this many of the
    # easiest-looking ones are simulated. Kicks (cue ball off one cushion first) only
    # when there is no direct pot at all. 0 switches them off.
    banks_to_try: int = 3
    kicks_to_try: int = 3
    # The backup: when there is no direct pot, also this many of the easiest banks and
    # kicks off two to `multi_cushion_max` cushions. 0 switches them off.
    multi_cushion_shots_to_try: int = 4
    multi_cushion_max: int = 3
    speeds: tuple[float, ...] = (0.8, 1.3, 2.0, 3.0)  # metres per second
    heights: tuple[float, ...] = (-0.5, -0.25, 0.0, 0.25, 0.5)  # screw ... follow
    sides: tuple[float, ...] = (0.0,)  # side spin (off by default)

    aim_good_enough_deg: float = 0.02  # stop tuning when the object ball is this close
    aim_tuning_attempts: int = 4

    stress_tests_per_pot_option: int = 2  # best-position shots per (ball, pocket) to stress test
    stress_test_replays: int = 24
    # Picking the best of many short stress tests flatters the winner (some of its luck
    # is counted as skill). So the top few are tested again with fresh replays, and the
    # choice is made on those fresh numbers only.
    confirm_top: int = 3
    confirm_replays: int = 30
    uncertainty: Uncertainty = field(default_factory=Uncertainty)

    # 0 = only care about potting this ball, 1 = position counts as much as the pot.
    # Kept low on purpose: in a 147, one miss ends everything.
    position_weight: float = 0.4
    # Within "position": 0 = only the next ball matters, 1 = only how open the table is.
    # This is what makes the robot split a pack instead of leaving it tied up. It is
    # scaled by how tied up the table is before the shot: on an open table it counts
    # for nothing, so it never trades an easy next ball for openness it doesn't need.
    openness_weight: float = 0.35

    # Split search: only when the table is tied up (openness below `tied_up_below`).
    tied_up_below: float = 0.7
    split_search_pots: int = 2  # the best this-many pots get the wider search
    split_speeds: tuple[float, ...] = (1.6, 2.4, 3.2, 4.0)
    split_heights: tuple[float, ...] = (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6)
    split_sides: tuple[float, ...] = (-0.35, 0.0, 0.35)
    split_finalists_per_pot_option: int = 1  # split shots stress-tested per (ball, pocket)
    random_seed: int = 0
    # Look one shot ahead for real: for the top few, check in the simulator that the
    # next ball can actually be potted from where the cue ball should stop (the quick
    # geometry check alone is often fooled: kisses, throw, jaws). If not, the shot's
    # score is multiplied by this. 1.0 switches the check off.
    no_real_next_shot_factor: float = 1.0
    # Send the object ball through the middle of the pocket's opening as seen from the
    # ball (pocket_window.py), not at the simulator's pocket centre behind the jaws.
    aim_through_mouth: bool = True
    # Judge where the cue ball stops by the real chance of potting the next ball from
    # there (pocket_window.pot_chance), not the rough ease score. Needs aim_through_mouth.
    position_from_chance: bool = True

    # Escapes (plan_escape): when there is nothing to pot, the easiest-looking this-many
    # routes onto the ball on (straight, or off up to `escape_max_cushions` cushions) are
    # tuned in the simulator at each speed, then stress tested. 0 switches them off.
    escapes_to_try: int = 6
    escape_max_cushions: int = 3
    escape_speeds: tuple[float, ...] = (1.5, 2.5, 3.5)  # metres per second: three cushions need pace
    escape_aim_good_enough_m: float = 0.002  # stop tuning when the cue ball is this close to full ball
    escape_aim_tuning_attempts: int = 8


@dataclass(frozen=True)
class PlannedShot:
    shot: Shot
    target: str  # ball id being potted, e.g. "red_07"
    pocket: int  # index into PhysicsSimulator.pockets
    chance_of_potting: float  # share of stress-test replays that went in
    position_quality: float  # 0..1, how easy the next pot is from where the cue ball stops (average over the stress test)
    score: float
    cue_ball_stops_at: Position
    cue_ball_path: tuple[Position, ...]
    predicted_table: TableState  # the table after the shot (with any respot done)
    table_openness: float = 1.0  # 0..1, how open the table is afterwards (average over the stress test)
    chance_break_continues: float = 1.0  # of the replays that went in: share that left a next ball to pot
    splits_the_pack: bool = False  # the cue ball runs into tied-up balls after the pot
    combination_onto: str | None = None  # a combination: `target` is hit first and pots this ball
    push_out: bool = False  # 9-ball push out: just roll the cue ball to a better spot
    kind: str = "pot"  # "pot", "combination", "bank", "kick" or "escape"
    cushion_point: Position | None = None  # bank/kick: where the ball should meet the cushion (mirror guess)
    # Banks and kicks off two or three cushions, and escapes: every cushion point in
    # order (mirror guess). Escape: nothing is aimed at a pocket (pocket is -1), the cue
    # ball meets these points and then `target`; chance_of_fair_hit is the share of
    # stress-test replays that hit the ball on legally, and chance_of_potting is 0.
    cushion_points: tuple[Position, ...] = ()
    chance_of_fair_hit: float = 1.0

    @property
    def potted_ball(self) -> str:
        return self.combination_onto or self.target


@dataclass(frozen=True)
class TriedShot:
    """One shot that potted the ball in the one perfect simulation (step 3), kept for pictures."""

    target: str
    pocket: int
    shot: Shot
    cue_ball_path: tuple[Position, ...]
    cue_ball_stops_at: Position
    position_value: float  # 0..1, what step 4 used to pick finalists
    splits_the_pack: bool


@dataclass(frozen=True)
class PlanSearch:
    """Everything one plan_for() call looked at, so a person can see why it chose what it did.

    tried:      every shot that potted the ball in the perfect simulation
    finalists:  the ones stress tested, with their scores (best first)
    confirmed:  the top few re-tested with fresh replays (best first; [0] is the choice)
    """

    table: TableState
    targets: tuple[str, ...]
    tried: tuple[TriedShot, ...]
    finalists: tuple["PlannedShot", ...]
    confirmed: tuple["PlannedShot", ...]

    @property
    def chosen(self) -> "PlannedShot | None":
        if self.confirmed:
            return self.confirmed[0]
        return self.finalists[0] if self.finalists else None


@dataclass(frozen=True)
class _Candidate:
    """A shot that pots the ball on in the simulator (before stress testing)."""

    pot: PotOption
    shot: Shot
    result: ShotResult
    table_after: TableState
    position_quality: float
    openness: float
    splits: bool = False  # the cue ball touched a tied-up ball after the first contact

    def position_value(self, openness_weight: float) -> float:
        return (1 - openness_weight) * self.position_quality + openness_weight * self.openness


class ShotPlanner:
    def __init__(self, physics: PhysicsSimulator, settings: PlannerSettings | None = None):
        self.physics = physics
        self.settings = settings or PlannerSettings()
        self.windows = PocketWindows(physics) if self.settings.aim_through_mouth else None
        self.last_search: PlanSearch | None = None  # what the latest plan_for() looked at

    def plan(
        self,
        table: TableState,
        ball_on: Colour,
        next_ball_on: Colour | None,
        respotted_colours: set[Colour] = frozenset(),
    ) -> PlannedShot | None:
        """Snooker: the best shot to pot `ball_on` while playing position for `next_ball_on`.

        Returns None if no pot could be found.
        """
        from mr147.snooker.shot_goal import snooker_goal  # snooker imports the planner, not the other way round

        return self.plan_for(table, snooker_goal(table, ball_on, next_ball_on, respotted_colours))

    def plan_for(self, table: TableState, goal: ShotGoal) -> PlannedShot | None:
        """Any game: the best shot that does what `goal` asks. None if no pot could be found."""
        rng = random.Random(self.settings.random_seed)
        openness_now = self._openness(table, goal)
        self._openness_weight = self.settings.openness_weight * (1.0 - openness_now)
        self._tied_up = self._tied_up_balls(table, goal)

        pots = pot_geometry.all_pot_options(
            table, goal.targets, self.physics.pockets, self.physics.table, self.windows)
        pots = pots[: self.settings.pot_options_to_try]
        if goal.combination_onto is not None and self.settings.combinations_to_try:
            combos = pot_geometry.all_combination_options(
                table, goal.targets, goal.combination_onto(table), self.physics.pockets, self.physics.table
            )
            pots += combos[: self.settings.combinations_to_try]
        pots += self._cushion_shots(table, goal, have_direct_pot=bool(pots))

        candidates = self._shots_that_pot(table, pots, goal)
        if openness_now < self.settings.tied_up_below and self._tied_up:
            candidates += self._split_shots(table, pots[: self.settings.split_search_pots], goal)
        tried = tuple(self._tried(c) for c in candidates)
        self.last_search = PlanSearch(table, tuple(sorted(goal.targets)), tried, (), ())
        if not candidates:
            return None

        tested = [(self._stress_test(table, c, goal, rng), c) for c in self._pick_finalists(candidates)]
        tested.sort(key=lambda pair: pair[0].score, reverse=True)
        finalists = tuple(p for p, _ in tested)
        confirmed: tuple[PlannedShot, ...] = ()
        if self.settings.confirm_top and self.settings.confirm_replays and self.settings.stress_test_replays:
            top = tested[: self.settings.confirm_top]
            tested = [(self._stress_test(table, c, goal, rng, self.settings.confirm_replays), c) for _, c in top]
            if self.settings.no_real_next_shot_factor < 1.0:
                tested = [(self._check_next_shot(p, c, goal), c) for p, c in tested]
            tested.sort(key=lambda pair: pair[0].score, reverse=True)
            confirmed = tuple(p for p, _ in tested)
        self.last_search = PlanSearch(table, tuple(sorted(goal.targets)), tried, finalists, confirmed)
        return tested[0][0] if tested else None

    def _cushion_shots(self, table: TableState, goal: ShotGoal, have_direct_pot: bool) -> list[PotOption]:
        s, pockets, game = self.settings, self.physics.pockets, self.physics.table
        shots: list[PotOption] = []
        if s.banks_to_try:
            shots += pot_geometry.all_bank_options(table, goal.targets, pockets, game)[: s.banks_to_try]
        if s.kicks_to_try and not have_direct_pot:
            shots += pot_geometry.all_kick_options(table, goal.targets, pockets, game)[: s.kicks_to_try]
        if s.multi_cushion_shots_to_try and not have_direct_pot:
            shots += pot_geometry.all_multi_cushion_options(
                table, goal.targets, pockets, game, s.multi_cushion_max)[: s.multi_cushion_shots_to_try]
        return shots

    # ---- escaping a snooker -------------------------------------------------------------

    def plan_escape(self, table: TableState, goal: ShotGoal) -> PlannedShot | None:
        """No pot: just hit the ball on legally, off as many cushions as it takes (up to three).

        Routes come from the mirror method (escape_routes.py), easiest first. Each one is
        corrected in the simulator at every escape speed, then the shots that hit are
        replayed with arm and camera error. The choice is the one that hits the ball on
        most often; on a tie, fewer cushions, then the slower shot. None if no route hits.
        """
        s, game = self.settings, self.physics.table
        if not s.escapes_to_try:
            return None
        rng = random.Random(s.random_seed)
        fair = goal.is_fair_hit or self._default_fair_hit(goal)
        options = escape_routes.all_escape_options(
            table, sorted(goal.targets), self.physics.pockets, game, s.escape_max_cushions)[: s.escapes_to_try]

        best: tuple[tuple, PlannedShot] | None = None
        for option in options:
            for speed in s.escape_speeds:
                direction = self._tune_escape_aim(table, option, Shot(option.aim_direction_deg, speed))
                if direction is None:
                    continue
                shot = Shot(direction, speed)
                result = self._simulate(table, shot)
                if result is None or not fair(result):
                    continue
                chance = self._fair_hit_chance(table, shot, fair, rng)
                cue = game.cue_ball
                plan = PlannedShot(
                    shot=shot, target=result.first_ball_hit, pocket=-1, chance_of_potting=0.0,
                    position_quality=0.0, score=chance,
                    cue_ball_stops_at=result.final_table.positions.get(cue, result.cue_ball_path[-1]),
                    cue_ball_path=result.cue_ball_path, predicted_table=goal.respot(result.final_table, result),
                    kind="escape", cushion_points=option.cushion_points, chance_of_fair_hit=chance,
                )
                rank = (chance, -option.number_of_cushions, -speed)
                if best is None or rank > best[0]:
                    best = (rank, plan)
        return None if best is None else best[1]

    def _default_fair_hit(self, goal: ShotGoal):
        cue = self.physics.table.cue_ball

        def fair(result: ShotResult) -> bool:
            return (result.first_ball_hit in goal.targets
                    and cue in result.final_table.positions
                    and all(b in goal.targets for b in result.potted_ball_ids))
        return fair

    def _simulate(self, table: TableState, shot: Shot) -> ShotResult | None:
        try:
            return self.physics.simulate(table, shot)
        except ValueError:  # a rare numerical failure inside pooltool (see plan_push_out)
            return None

    def _tune_escape_aim(self, table: TableState, option: EscapeOption, shot: Shot) -> float | None:
        """Correct the mirror aim until the cue ball meets the target full ball."""
        return self._tune_cue_ball_onto(table, table.positions[option.target], option.target, shot)

    def _tune_cue_ball_onto(self, table: TableState, target: Position, ball: str, shot: Shot) -> float | None:
        """Correct the aim until the cue ball arrives at `target` and touches `ball` (secant method).

        `target` is the ball's centre (an escape: full ball) or a ghost ball (a kick).
        The error is how far to the side of `target` the cue ball arrives
        (escape_routes.cue_ball_miss_m), so it is measured on misses too. Returns the
        best direction found, or None if no simulation could be read.
        """
        s, d = self.settings, self.physics.table.ball_diameter
        tried_directions: list[float] = []
        errors: list[float] = []
        direction = shot.direction_deg
        for _ in range(s.escape_aim_tuning_attempts):
            result = self._simulate(table, replace(shot, direction_deg=direction))
            if result is None:
                break
            hit_at = table.positions.get(result.first_ball_hit) if result.first_ball_hit else None
            error = escape_routes.cue_ball_miss_m(result.cue_ball_path, target, hit_at, d)
            if error is None:
                break
            tried_directions.append(direction)
            errors.append(error)
            if abs(error) < s.escape_aim_good_enough_m and result.first_ball_hit == ball:
                break
            if len(errors) < 2 or errors[-1] == errors[-2]:
                direction += 0.1  # small nudge to learn how the error responds
            else:
                per_degree = (errors[-1] - errors[-2]) / (tried_directions[-1] - tried_directions[-2])
                step = -errors[-1] / per_degree
                direction += max(-3.0, min(3.0, step))  # a wild step usually means another route was found
        if not tried_directions:
            return None
        best = min(range(len(errors)), key=lambda i: abs(errors[i]))
        return tried_directions[best]

    def _fair_hit_chance(self, table: TableState, shot: Shot, fair, rng: random.Random) -> float:
        """Share of replays, with arm and camera error, that still hit the ball on legally."""
        s = self.settings
        replays = s.stress_test_replays
        if replays == 0:
            return 1.0
        hits = 0
        for _ in range(replays):
            result = self._simulate(s.uncertainty.add_camera_error(table, rng), s.uncertainty.cue_arm.add_to(shot, rng))
            hits += result is not None and fair(result)
        return hits / replays

    def plan_push_out(self, table: TableState, goal: ShotGoal) -> PlannedShot | None:
        """9-ball push out: roll the cue ball, touching nothing, to where the ball on is easiest.

        Tries directions all round and a few soft speeds; keeps the spot with the
        easiest pot of a target ball, if there is one.
        """
        cue = self.physics.table.cue_ball
        best, best_ease = None, 0.0
        for k in range(24):
            for speed in (0.5, 0.8, 1.2, 1.7):
                shot = Shot(15.0 * k + 0.37, speed)  # off the exact axes: pooltool's solver can fail there
                try:
                    result = self.physics.simulate(table, shot)
                except ValueError:  # a rare numerical failure inside pooltool: skip this one
                    continue
                if result.potted_ball_ids or result.cue_ball_hits or cue not in result.final_table.positions:
                    continue
                ease = pot_geometry.next_pot_ease(result.final_table, goal.targets, self.physics.pockets,
                                                  self.physics.table, self.windows)
                if ease > best_ease:
                    best, best_ease = (shot, result), ease
        if best is None:
            return None
        shot, result = best
        stop = result.final_table.positions[cue]
        return PlannedShot(shot=shot, target=cue, pocket=0, chance_of_potting=1.0, position_quality=best_ease,
                           score=best_ease, cue_ball_stops_at=stop, cue_ball_path=result.cue_ball_path,
                           predicted_table=result.final_table, push_out=True)

    def _check_next_shot(self, plan: "PlannedShot", c: "_Candidate", goal: ShotGoal) -> "PlannedShot":
        next_targets = goal.next_targets(c.result, c.table_after)
        if next_targets is None or self._next_shot_exists(c.table_after, list(next_targets)):
            return plan
        return replace(plan, score=plan.score * self.settings.no_real_next_shot_factor)

    def _next_shot_exists(self, table: TableState, targets: list[str]) -> bool:
        """Can one of `targets` really be potted from here (perfect simulation, a few tries)?"""
        cue = self.physics.table.cue_ball
        pots = pot_geometry.all_pot_options(
            table, targets, self.physics.pockets, self.physics.table, self.windows)[:4]
        for pot in pots:
            for speed in (1.0, 2.0):
                direction = self._tune_aim(table, pot, Shot(pot.aim_direction_deg, speed))
                if direction is None:
                    continue
                result = self.physics.simulate(table, Shot(direction, speed))
                if pot.target in result.potted_ball_ids and cue not in result.potted_ball_ids:
                    return True
        return False

    def _tried(self, c: "_Candidate") -> TriedShot:
        return TriedShot(
            c.pot.target,
            c.pot.pocket,
            c.shot,
            c.result.cue_ball_path,
            c.table_after.positions.get(self.physics.table.cue_ball, c.result.cue_ball_path[-1]),
            c.position_value(self._openness_weight),
            c.splits,
        )

    # ---- step 2 and 3: tune the aim, try speeds and spins ----------------------------

    def _shots_that_pot(self, table: TableState, pots: list[PotOption], goal: ShotGoal) -> list[_Candidate]:
        s = self.settings
        candidates = []
        for pot in pots:
            for speed in s.speeds:
                direction = self._tune_aim(table, pot, Shot(pot.aim_direction_deg, speed))
                if direction is None:
                    continue
                for height in s.heights:
                    for side in s.sides:
                        shot = Shot(direction, speed, side=side, height=height)
                        candidate = self._try_shot(table, pot, shot, goal)
                        if candidate is not None:
                            candidates.append(candidate)
        return candidates

    def _split_shots(self, table: TableState, pots: list[PotOption], goal: ShotGoal) -> list[_Candidate]:
        """Wider search on the best pots, keeping only shots whose cue ball goes into the cluster."""
        s = self.settings
        splits = []
        for pot in pots:
            for speed in s.split_speeds:
                direction = self._tune_aim(table, pot, Shot(pot.aim_direction_deg, speed))
                if direction is None:
                    continue
                for height in s.split_heights:
                    for side in s.split_sides:
                        candidate = self._try_shot(table, pot, Shot(direction, speed, side=side, height=height), goal)
                        if candidate is not None and candidate.splits:
                            splits.append(candidate)
        return splits

    def _tied_up_balls(self, table: TableState, goal: ShotGoal) -> frozenset[str]:
        """Balls still to clear that are touching (or nearly touching) another ball."""
        if goal.balls_to_clear is None:
            return frozenset()
        game = self.physics.table
        return frozenset(
            b
            for b in goal.balls_to_clear(table)
            if b in table.positions
            and ball_is_tied_up(table.positions[b], table.positions_except(b, game.cue_ball), game)
        )

    def _tune_aim(self, table: TableState, pot: PotOption, shot: Shot) -> float | None:
        """Adjust the shot's direction until the object ball leaves straight at the pocket.

        Each attempt simulates the shot and measures how far off the object ball's
        direction is. After two attempts we know roughly how much the error changes
        per degree of aim, and jump to where the error should be zero (the secant
        method). Returns the best direction found, or None if the cue ball misses
        the target entirely.
        """
        object_ball = table.positions[pot.target]
        pocket = self.physics.pockets[pot.pocket]
        heads_to = pot.target_heads_to or pocket
        wanted = pot_geometry.direction_deg(object_ball, heads_to)

        mouth = pot_geometry.pocket_mouth(pocket, self.physics.table)
        multi = len(pot.cushion_points) > 1
        route_length = sum(pot_geometry.distance(a, b) for a, b in
                           zip((object_ball, *pot.cushion_points), (*pot.cushion_points, mouth)))

        def aim_error(result: ShotResult) -> float | None:
            if result.first_ball_hit != pot.target or result.first_ball_hit_direction_deg is None:
                return None
            if pot.kind == "bank" and multi:
                # Off several cushions: how far to the side of the pocket's mouth the object
                # ball went, as an angle seen over the length of its route.
                miss = pot_geometry.path_miss_m([p for _, p, _ in result.first_ball_path], mouth)
                return None if miss is None else math.degrees(miss / max(route_length, 0.1))
            if pot.kind == "bank":  # judge the bounce, not the line to the mirror guess
                return pot_geometry.bank_aim_error_deg(result.first_ball_path, mouth)
            return pot_geometry.angle_between_deg(wanted, result.first_ball_hit_direction_deg)

        direction = shot.direction_deg
        if pot.kind == "kick" and multi:
            # The mirror guess off two or three cushions often misses the object ball
            # altogether, so first steer the cue ball onto the ghost ball, then fine-tune the cut.
            ghost = pot_geometry.ghost_ball_position(object_ball, heads_to, self.physics.table.ball_diameter)
            direction = self._tune_cue_ball_onto(table, ghost, pot.target, shot)
            if direction is None:
                return None

        tried_directions: list[float] = []
        errors: list[float] = []
        # A cushion between the cue and the pocket makes the first guess rougher: allow more tries.
        attempts = self.settings.aim_tuning_attempts + (3 if pot.kind in ("bank", "kick") else 0) + (3 if multi else 0)
        for _ in range(attempts):
            result = self.physics.simulate(table, replace(shot, direction_deg=direction))
            error = aim_error(result)
            if error is None:
                break
            tried_directions.append(direction)
            errors.append(error)
            if abs(error) < self.settings.aim_good_enough_deg:
                break

            if len(errors) < 2 or errors[-1] == errors[-2]:
                direction += 0.05  # small nudge to learn how the error responds
            else:
                error_per_degree = (errors[-1] - errors[-2]) / (tried_directions[-1] - tried_directions[-2])
                direction -= errors[-1] / error_per_degree

        if not tried_directions:
            return None
        best = min(range(len(errors)), key=lambda i: abs(errors[i]))
        return tried_directions[best]

    def _try_shot(self, table: TableState, pot: PotOption, shot: Shot, goal: ShotGoal) -> _Candidate | None:
        """Simulate the shot. If it does its job, score where the cue ball ends up."""
        result = self.physics.simulate(table, shot)
        if not goal.is_success(result, pot.pocket):
            return None
        if pot.potted_ball not in result.potted_ball_ids:
            return None  # a fluke on another ball: legal, but not the shot we are planning

        table_after = goal.respot(result.final_table, result)
        next_targets = goal.next_targets(result, table_after)
        position = self._next_position(table_after, next_targets)
        splits = any(b in self._tied_up for b in result.cue_ball_hits[1:])
        return _Candidate(pot, shot, result, table_after, position, self._openness(table_after, goal), splits)

    def _next_position(self, table_after: TableState, next_targets) -> float:
        """How good the cue ball's position is for the next pot: its chance, or the rough ease score."""
        if self.windows is not None and self.settings.position_from_chance:
            u = self.settings.uncertainty
            return pot_geometry.next_pot_chance(table_after, next_targets, self.physics.pockets, self.physics.table,
                                                self.windows, u.cue_arm.direction_deg, u.camera_error_m)
        return pot_geometry.next_pot_ease(table_after, next_targets, self.physics.pockets, self.physics.table,
                                          self.windows)

    def _openness(self, table_after: TableState, goal: ShotGoal) -> float:
        if goal.balls_to_clear is None:
            return 1.0
        return table_openness(table_after, goal.balls_to_clear(table_after), self.physics.pockets, self.physics.table)

    # ---- step 4 and 5: stress test the best and choose ---------------------------------

    def _pick_finalists(self, candidates: list[_Candidate]) -> list[_Candidate]:
        """The best-position shots of *every* pot option.

        Picking per pot option means a safe pot isn't dropped just because another
        pocket gives slightly better position.
        """
        w = self._openness_weight
        by_position = sorted(candidates, key=lambda c: c.position_value(w), reverse=True)
        picked: dict[tuple, int] = {}
        finalists = []
        for candidate in by_position:
            key = (candidate.pot.target, candidate.pot.combination_onto, candidate.pot.pocket, candidate.pot.kind,
                   candidate.pot.cushion_points or candidate.pot.cushion_point, candidate.splits)
            limit = (
                self.settings.split_finalists_per_pot_option
                if candidate.splits
                else self.settings.stress_tests_per_pot_option
            )
            if picked.get(key, 0) < limit:
                picked[key] = picked.get(key, 0) + 1
                finalists.append(candidate)
        return finalists

    def _stress_test(
        self, table: TableState, candidate: _Candidate, goal: ShotGoal, rng: random.Random, replays: int | None = None
    ) -> PlannedShot:
        s = self.settings
        replays = s.stress_test_replays if replays is None else replays

        # Re-tune the aim for this exact speed and spin (spin changes the throw a little).
        direction = self._tune_aim(table, candidate.pot, candidate.shot)
        if direction is not None:
            retuned = self._try_shot(table, candidate.pot, replace(candidate.shot, direction_deg=direction), goal)
            candidate = retuned or candidate

        # Replay with errors, and for every replay that goes in, look one shot ahead:
        # is there a next ball, how easy is it, how open is the table? Averaging over
        # the replays is what makes a pack split judgeable at all.
        went_in = 0
        next_ease_when_in: list[float] = []
        openness_when_in: list[float] = []
        continues = 0
        for _ in range(replays):
            table_as_seen = s.uncertainty.add_camera_error(table, rng)
            shot_as_played = s.uncertainty.cue_arm.add_to(candidate.shot, rng)
            result = self.physics.simulate(table_as_seen, shot_as_played)
            if not goal.is_success(result, candidate.pot.pocket):
                continue
            went_in += 1
            table_after = goal.respot(result.final_table, result)
            next_targets = goal.next_targets(result, table_after)
            ease = self._next_position(table_after, next_targets)
            continues += ease > 0
            next_ease_when_in.append(ease)
            openness_when_in.append(self._openness(table_after, goal))

        if replays == 0:  # no stress test: trust the one perfect simulation
            chance, carries_on = 1.0, float(candidate.position_quality > 0)
            position, openness = candidate.position_quality, candidate.openness
        elif went_in == 0:
            chance, carries_on, position, openness = 0.0, 0.0, 0.0, candidate.openness
        else:
            chance = went_in / replays
            carries_on = continues / went_in
            position = sum(next_ease_when_in) / went_in
            openness = sum(openness_when_in) / went_in

        w = self._openness_weight
        position_value = (1 - w) * position + w * openness
        score = chance * carries_on * ((1 - s.position_weight) + s.position_weight * position_value)
        return PlannedShot(
            shot=candidate.shot,
            target=candidate.pot.target,
            pocket=candidate.pot.pocket,
            chance_of_potting=chance,
            position_quality=position,
            score=score,
            cue_ball_stops_at=candidate.table_after.positions[self.physics.table.cue_ball],
            cue_ball_path=candidate.result.cue_ball_path,
            predicted_table=candidate.table_after,
            table_openness=openness,
            chance_break_continues=carries_on,
            splits_the_pack=candidate.splits,
            combination_onto=candidate.pot.combination_onto,
            kind=candidate.pot.kind,
            cushion_point=candidate.pot.cushion_point,
            cushion_points=candidate.pot.cushion_points,
        )

