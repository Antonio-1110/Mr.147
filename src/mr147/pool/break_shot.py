"""The pool break: where to put the cue ball, where to hit the rack, how hard.

The break is chaotic: a fraction of a millimetre of gap in the rack changes
where every ball goes. So a break is never judged on one simulation. Each
candidate break is played on many slightly different racks (the same racks for
every candidate, to compare fairly), and we count how often:

    it is legal and keeps the table (something drops, no scratch), and
    there is then a ball we are allowed to pot from where the cue ball stopped.

The break with the best share of "drops a ball AND leaves a shot" wins. Like the
shot planner, the top few are re-tested on fresh racks so a lucky one isn't
over-rated.

The robot has ball in hand behind the head string for the break, so the cue
ball's position is part of the search.
"""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, replace

from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator
from mr147.pool.balls import ball_id
from mr147.pool.chinese_eight_ball import ChineseEightBallGame
from mr147.pool.eight_ball import EightBallGame
from mr147.pool.layouts import HEAD_BALL_WITH_NINE_ON_SPOT, eight_ball_rack, nine_ball_rack, ten_ball_rack
from mr147.pool.nine_ball import NineBallGame
from mr147.pool.shot_goals import outcome_of
from mr147.pool.table import FOOT_SPOT, HEAD_STRING_X, Position, distance
from mr147.pool.ten_ball import TenBallGame
from mr147.shot_planner import pot_geometry
from mr147.shot_planner.uncertainty import CueArmError
from mr147.table_memory.table_state import TableState


@dataclass
class BreakSettings:
    cue_x: float = HEAD_STRING_X - 0.03  # just behind the head string
    cue_ys: tuple[float, ...] = (-0.45, -0.25, 0.0, 0.25, 0.45)  # across the table (the rail is at +-0.6)
    # 2026-12-04 break study (480 breaks x 60 racks, today's arm error): from the side of the
    # head string (y +-0.45), 0.6 radii off full on the 1-ball at 11 m/s potted 95% with no
    # scratches; a soft 5 m/s break almost never scratches either. Both are in the search.
    speeds: tuple[float, ...] = (5.0, 8.0, 11.0)  # metres per second
    aim_offsets: tuple[float, ...] = (-0.6, -0.3, 0.0, 0.3, 0.6)  # where on the head ball, in ball radii (0 = full)
    height: float = 0.0  # centre ball (tested: a touch of screw scratched more often)
    racks: int = 12  # racks each candidate is tried on
    confirm_top: int = 3
    confirm_racks: int = 20
    rack_gap: float = 0.0005  # metres: how imperfect a rack is (largest gap between balls)
    # "pot": best share of "drops a ball AND leaves a shot" (the real rules: a dry break ends the turn).
    # "safe": best share of "cue ball stays up AND leaves a shot", dropped ball or not. For when
    # the robot keeps shooting after a dry break, so only a scratch really hurts.
    # "drop": best share of "drops a ball, no foul" (9-ball: a push out can fix a bad leave).
    aim_for: str = "pot"
    # A break only counts if it opens the pack: at most this many object balls may stay
    # within `unmoved_m` of where they were racked. Without this the search picked a thin
    # clip on the side of the 1 that pots a ball and keeps the cue ball safe but leaves
    # half the rack untouched, so the run-out stalls on a buried ball a few shots later.
    max_unmoved_balls: int = 1
    unmoved_m: float = 0.03
    # "grid": search the cue ball spots, hits and speeds above.
    # "side_rail": the side-rail break good players use to drop the wing ball: cue ball a
    # few centimetres off a long rail, an almost full hit on the 1, hard, a touch of follow.
    # Only the versions in SIDE_RAIL_BREAKS (both rails) are judged.
    # "display": always the one break in `display` (no search, same rail every time), for a
    # display robot that should break the same way each time (see pool.break_repeat).
    # "chinese": CHINESE_BREAK, or CHINESE_TEMPLATE_BREAK when rack_gap says the balls touch
    # (no search, judged on fresh racks).
    # "middle_pocket": the 1 into the middle pocket (MIDDLE_POCKET_BREAKS). Needs `nine_on_spot`
    # and a tight rack. "ten_middle_pocket": the same in 10-ball (TEN_BALL_MIDDLE_POCKET_BREAKS).
    # "nine_ball", "ten_ball": the best breaks on a loose rack (NINE_BALL_BREAKS, TEN_BALL_BREAKS).
    style: str = "grid"
    display: tuple[float, float, float, float] | None = None  # (cue y, hit, speed, tip height); None = DISPLAY_BREAK
    nine_on_spot: bool = False  # 9-ball racked with the 9, not the 1, on the foot spot


# Breaks as (cue ball distance from the table's centre line in metres, hit on the head ball in
# ball radii toward that rail, speed m/s, tip height). Shares are from the 2026-12-24 study:
# rack balls pushing at once (physics/rack_contact.py), today's arm error, 0.5 mm racks that the
# breaks were not chosen on. Numbers before that date came from a rack model that dropped too many.

# Speeds here are the cue's. The cue ball leaves about 1.5 times faster, and professionals break at
# 25-30 mph, 11-13 m/s for the cue ball (drdavepoolinfo.com), so 9-ball and 10-ball breaks stay at
# 8.5 m/s (12.7 m/s for the ball) or less. Before 2027-01-02 they went up to 12 (18 m/s, 40 mph).

# 9-ball on a loose rack (0.5 mm gaps, racked by hand), where nothing sends the 1 to a middle
# pocket: straight at the 1 from the middle. Drops a ball without a foul on 62% of 500 racks
# (71% at the old 11 m/s).
NINE_BALL_BREAKS: tuple[tuple[float, float, float, float], ...] = (
    (0.0, 0.0, 8.5, 0.05),
)

# 9-ball from beside a long rail, to drop the wing ball. Behind the centre break on hand racks
# (50%); about level with it on template racks with 0.1 mm gaps (62%).
SIDE_RAIL_BREAKS: tuple[tuple[float, float, float, float], ...] = (
    (0.57, 0.1, 10.0, 0.2),
    (0.59, -0.1, 11.0, 0.2),
)

# 10-ball on a loose rack: drops a ball on 58% of 500 racks (75% at the old 12 m/s).
TEN_BALL_BREAKS: tuple[tuple[float, float, float, float], ...] = (
    (0.0, 0.6, 8.5, 0.05),
    (0.4, 0.0, 8.5, 0.05),  # 56%
)

# 9-ball, the professionals' cut break: 9 on the foot spot, cue ball off to one side, a cut on the
# 1 that sends it across into the middle pocket on the other side. A little backspin keeps the
# cue ball up. 2027-01-02 study, 500 racks per gap that it was not chosen on, today's arm, cue
# ball placed 2 mm off and the shot re-aimed at where it lies (BreakPlanner.aim_again):
#   gap between balls (mm)         0    0.01  0.02  0.03  0.04  0.05  0.1
#   1 in that pocket, no scratch   64%  90%   94%   79%   62%   49%   22%
#   some ball drops, no foul       78%  95%   95%   89%   77%   71%   59%
# Only for a template rack. Speed against other speeds, the same 3200 racks with gaps of 0.01-0.04 mm:
#   speed m/s (cue)                6.5   6.0   4.5 (re-tuned: 0.567, 0.327, -0.17)
#   cue ball drops                 5.2%  2.8%  0.8%
#   1 in that middle pocket        85%   83%   77%
#   leaves a ball to pot           66%   65%   63%
#   racked balls that never moved  0.6   0.9   1.4
#   cleared, 120 whole racks       68    74    77   (too few to tell them apart)
MIDDLE_POCKET_BREAKS: tuple[tuple[float, float, float, float], ...] = (
    (0.45, 0.55, 6.0, -0.12),
)
# 10-ball, the same idea with the 1 on the foot spot. The 1 has 10 cm further to go than in 9-ball,
# so it misses more. The cue ball's place matters more than the speed here: from 0.49 m out it
# dropped on 3.1%, from here on 1.9%, and at 6.5 m/s on 1.1% but then the 1 goes in less often
# (31% against 42% at 0.03 mm). Same study, 500 unseen racks per gap:
#   gap between balls (mm)         0    0.01  0.02  0.03  0.04  0.05  0.1
#   1 in that pocket, no scratch   76%  81%   69%   46%   27%   21%   10%
#   some ball drops, no foul       82%  87%   88%   71%   58%   52%   48%
TEN_BALL_MIDDLE_POCKET_BREAKS: tuple[tuple[float, float, float, float], ...] = (
    (0.329, 0.584, 7.0, 0.11),
)
# Racks looser than this are broken with NINE_BALL_BREAKS or TEN_BALL_BREAKS instead (pool.play).
LOOSEST_MIDDLE_POCKET_RACK = 0.00005  # metres
KNOWN_BREAKS = {"middle_pocket": MIDDLE_POCKET_BREAKS, "ten_middle_pocket": TEN_BALL_MIDDLE_POCKET_BREAKS,
                "nine_ball": NINE_BALL_BREAKS, "side_rail": SIDE_RAIL_BREAKS, "ten_ball": TEN_BALL_BREAKS}


# The most repeatable break found (2026-12-24, realistic rack, about 750 breaks searched): soft,
# from beside a long rail, as SIDE_RAIL_BREAKS (cue y, hit on the 1 in radii, speed m/s, tip
# height). It only repeats when EVERY ball touches. Today's arm, unseen racks: with gaps up to
# 0.03 mm the 5 (the wing ball by the far rail) goes in the same foot corner on 99%, the same
# balls drop on 90%, the others stop within about 6 cm and the cue ball within 20 cm. The 5
# drops on 89% at 0.05 mm, 45-50% at 0.1 mm. On hand racks (0.5 mm) no break repeats.
DISPLAY_BREAK: tuple[float, float, float, float] = (0.59, -0.2, 3.5, -0.25)

# Chinese 8-ball breaks, from the 2026-12-24 study (today's arm error, rack balls pushing at
# once, see physics/rack_contact.py): (cue x, cue y, hit in ball radii off the head ball,
# speed m/s, tip height). The cue ball must start within 16 cm of a long cushion, and an
# illegal break (under 4 points, see chinese_eight_ball.py) loses the turn.
# Hand rack: full on the front ball, as hard as we go. 400 racks it was not chosen on, with
# 0.5 mm gaps: 98% legal, 49% drop a ball. The other hard breaks tried came out at 40-55%, so
# the pockets decide more than the aim: 45% at 80/85 mm pockets, 63% at 95/105 mm.
CHINESE_BREAK: tuple[float, float, float, float, float] = (-1.1, 0.48, 0.0, 13.0, 0.0)
# Template rack (balls touching, gaps of 0.03 mm at most): 400 such racks, 100% legal, 61% drop
# a ball. Useless on looser racks: 49% at 0.05 mm, 33% at 0.1 mm.
CHINESE_TEMPLATE_BREAK: tuple[float, float, float, float, float] = (-0.665, 0.535, 0.8, 11.5, -0.05)
TEMPLATE_GAP = 0.00003  # metres


@dataclass(frozen=True)
class BreakPlan:
    cue_ball: Position  # where to place the cue ball
    shot: Shot
    keeps_table: float  # share of racks where the break was legal and something dropped
    leaves_a_shot: float  # of those: share with a ball to pot next
    score: float  # keeps_table * leaves_a_shot ("safe": share up with a shot, + 0.1 x share that dropped a ball)


# game -> (its rules at the start of a rack, its rack)
GAMES: dict[str, tuple[Callable, Callable[[random.Random, float], TableState]]] = {
    "nine": (NineBallGame, nine_ball_rack),
    "ten": (TenBallGame, ten_ball_rack),
    "eight": (EightBallGame, eight_ball_rack),
    "chinese": (ChineseEightBallGame, eight_ball_rack),
}


def _new_game(game: str):
    return GAMES[game][0]()


def _rack(game: str) -> Callable[[random.Random, float], TableState]:
    return GAMES[game][1]


def _legal_targets(game_state) -> frozenset[int]:
    return frozenset({game_state.ball_on()}) if isinstance(game_state, NineBallGame) else game_state.legal_first_balls()


class BreakPlanner:
    def __init__(self, physics: PhysicsSimulator, game: str = "nine", settings: BreakSettings | None = None,
                 cue_arm: CueArmError | None = None):
        self.physics = physics
        self.game = game
        self.settings = settings or BreakSettings()
        # The arm's own error, added to every test break. Without it the planner picked
        # breaks that only work when struck perfectly (rated 90%, really about 50%).
        self.cue_arm = cue_arm
        if self.settings.nine_on_spot and game != "nine":
            raise ValueError("nine_on_spot is a 9-ball rack")
        self.head_ball = HEAD_BALL_WITH_NINE_ON_SPOT if self.settings.nine_on_spot else FOOT_SPOT

    def _new_rack(self, rng: random.Random) -> TableState:
        if self.settings.nine_on_spot:
            return nine_ball_rack(rng, self.settings.rack_gap, nine_on_spot=True)
        return _rack(self.game)(rng, self.settings.rack_gap)

    def plan(self, rng: random.Random | None = None) -> BreakPlan:
        s = self.settings
        rng = rng or random.Random(0)
        self._arm_rng = random.Random(rng.random())
        racks = [self._new_rack(random.Random(rng.random())) for _ in range(s.racks)]

        if s.style == "display":  # no search: the same break every time
            y, offset, speed, height = s.display or DISPLAY_BREAK
            cue_ball = (s.cue_x, y)
            return BreakPlan(cue_ball, self._shot(cue_ball, offset, speed, height), 1.0, 1.0, 1.0)
        if s.style == "chinese":
            x, y, offset, speed, height = CHINESE_TEMPLATE_BREAK if s.rack_gap <= TEMPLATE_GAP else CHINESE_BREAK
            return self._judge((x, y), self._shot((x, y), offset, speed, height), racks)
        tried = []
        if s.style in KNOWN_BREAKS:
            for y, offset, speed, height in KNOWN_BREAKS[s.style]:
                for side in (1, -1) if y or offset else (1,):  # mirror onto the other rail: aim mirrors too
                    cue_ball = (s.cue_x, side * y)
                    tried.append(self._judge(cue_ball, self._shot(cue_ball, side * offset, speed, height), racks))
        else:
            for y in s.cue_ys:
                cue_ball = (s.cue_x, y)
                for offset in s.aim_offsets:
                    for speed in s.speeds:
                        shot = self._shot(cue_ball, offset, speed)
                        tried.append(self._judge(cue_ball, shot, racks))
        tried.sort(key=lambda b: b.score, reverse=True)

        fresh = [self._new_rack(random.Random(rng.random())) for _ in range(s.confirm_racks)]
        confirmed = [self._judge(b.cue_ball, b.shot, fresh) for b in tried[: s.confirm_top]]
        return max(confirmed, key=lambda b: b.score)

    def _shot(self, cue_ball: Position, offset: float, speed: float, height: float | None = None) -> Shot:
        """Aim at the head ball, `offset` ball radii to the side of full."""
        head = self.head_ball
        direction = pot_geometry.direction_deg(cue_ball, head)
        r = self.physics.table.ball_radius
        dist = distance(cue_ball, head)
        direction += math.degrees(math.atan2(offset * r, dist))
        return Shot(direction, speed, height=self.settings.height if height is None else height)

    def aim_again(self, plan: BreakPlan, cue_ball: Position, head_ball: Position) -> BreakPlan:
        """The same hit on the head ball, from where the cue ball and head ball really are.

        A cue ball placed 2 mm to the side and struck in the planned direction hits the head
        ball 2 mm off, which is enough to miss the pocket.
        """
        meant = plan.shot.direction_deg - pot_geometry.direction_deg(plan.cue_ball, self.head_ball)
        sideways = math.tan(math.radians(meant)) * distance(plan.cue_ball, self.head_ball)
        direction = pot_geometry.direction_deg(cue_ball, head_ball)
        direction += math.degrees(math.atan2(sideways, distance(cue_ball, head_ball)))
        return replace(plan, cue_ball=cue_ball, shot=replace(plan.shot, direction_deg=direction))

    def _opens_pack(self, before: TableState, after: TableState) -> bool:
        unmoved = sum(
            1 for b, p in before.positions.items()
            if b != "white" and b in after.positions and distance(p, after.positions[b]) < self.settings.unmoved_m
        )
        return unmoved <= self.settings.max_unmoved_balls

    def _safe(self, game, result) -> tuple[bool, bool]:
        """(cue ball stayed on the table, and there is then a pot)."""
        if "white" in result.potted_ball_ids:
            return False, False
        if game.is_over:
            return True, game.winner == 0
        after = result.final_table
        on = game.on_table if isinstance(game, NineBallGame) else None
        targets = ([ball_id(min(on))] if on else
                   [ball_id(n) for n in _legal_targets(game)])
        targets = [t for t in targets if t in after.positions]
        return True, pot_geometry.next_pot_ease(after, targets, self.physics.pockets, self.physics.table) > 0

    def _judge(self, cue_ball: Position, shot: Shot, racks: list[TableState]) -> BreakPlan:
        keeps = 0
        leaves = 0
        dropped = 0
        tries = []
        for rack in racks:
            played = shot
            if self.cue_arm is not None:
                played = self.cue_arm.add_to(shot, getattr(self, "_arm_rng", random.Random(0)))
            tries.append((rack.with_ball_at("white", cue_ball), played))
        self.physics.work_ahead(tries)
        for table, played in tries:
            result = self.physics.simulate(table, played)
            game = _new_game(self.game)
            game.play(outcome_of(result))
            if not self._opens_pack(table, result.final_table):
                continue
            if self.settings.aim_for == "safe":
                ok, shot_next = self._safe(game, result)
                keeps += ok
                leaves += shot_next
                dropped += ok and any(b != "white" for b in result.potted_ball_ids)
                continue
            if game.last_foul is not None or not result.potted_ball_ids:
                continue
            if game.is_over:  # e.g. the 9 on the break
                keeps += 1
                leaves += 1
                continue
            if game.shooter != 0:
                continue
            keeps += 1
            after = result.final_table
            targets = [ball_id(n) for n in _legal_targets(game) if ball_id(n) in after.positions]
            if pot_geometry.next_pot_ease(after, targets, self.physics.pockets, self.physics.table) > 0:
                leaves += 1
        n = len(racks)
        if self.settings.aim_for == "safe":  # keeps = cue ball stayed up; leaves = of those, a shot next
            # Mostly "cue ball up and a shot next"; a dropped ball breaks ties (one less to pot).
            return BreakPlan(cue_ball, shot, keeps / n, leaves / keeps if keeps else 0.0, leaves / n + 0.1 * dropped / n)
        keeps_table = keeps / n
        leaves_a_shot = leaves / keeps if keeps else 0.0
        if self.settings.aim_for == "drop":  # a ball down first; leaving a shot only breaks ties
            return BreakPlan(cue_ball, shot, keeps_table, leaves_a_shot, keeps_table + 0.1 * keeps_table * leaves_a_shot)
        return BreakPlan(cue_ball, shot, keeps_table, leaves_a_shot, keeps_table * leaves_a_shot)
