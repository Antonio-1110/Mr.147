"""Break study: which pool break pots a ball most often, on imperfect racks with arm error.

Each candidate break (cue ball spot, where on the 1-ball, speed, spin) is played
on many random racks. Every rack is a little different (gaps between balls of a
chosen size, balls in random order), and every strike has the arm's own error
added, so a break only scores well if it works when things are not perfect.

    python -m mr147.pool.break_study --racks 4 --out small.json        # quick check
    python -m mr147.pool.break_study --racks 60 --workers 4 --out big.json

Output: one row per candidate with its pot rate, scratch rate, "pots and leaves a
shot" rate, and which pockets the balls went in.
"""

import argparse
import itertools
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from multiprocessing import Pool

from mr147.interfaces.cue_arm import Shot
from mr147.pool.balls import ball_id
from mr147.pool.break_shot import GAMES, _legal_targets
from mr147.pool.chinese_eight_ball import break_points
from mr147.pool.layouts import HEAD_BALL_WITH_NINE_ON_SPOT, nine_ball_rack
from mr147.pool.shot_goals import outcome_of
from mr147.pool.table import BALL_RADIUS, FOOT_SPOT, HEAD_STRING_X, Position, distance
from mr147.shot_planner import pot_geometry
from mr147.shot_planner.uncertainty import CueArmError

# Pocket names for people. Breaking from the left (x < 0) towards the rack at the right.
POCKET_LABELS = {
    "lb": "head corner (-y)",
    "lc": "side (-y)",
    "lt": "foot corner (-y)",
    "rb": "head corner (+y)",
    "rc": "side (+y)",
    "rt": "foot corner (+y)",
}


@dataclass(frozen=True)
class Candidate:
    cue_x: float  # along the table (head string is at -0.635)
    cue_y: float  # across (rails at about +-0.6 for the ball centre)
    aim: float  # where on the 1-ball, in ball radii from full (+ = hit its +y side)
    speed: float  # m/s
    height: float  # tip height in ball radii (- = draw, + = follow)
    nine_on_spot: bool = False  # 9-ball: rack with the 9, not the 1, on the foot spot

    def shot(self) -> Shot:
        cue = (self.cue_x, self.cue_y)
        head = HEAD_BALL_WITH_NINE_ON_SPOT if self.nine_on_spot else FOOT_SPOT
        direction = pot_geometry.direction_deg(cue, head)
        direction += math.degrees(math.atan2(self.aim * BALL_RADIUS, distance(cue, head)))
        return Shot(direction, self.speed, height=self.height)


@dataclass(frozen=True)
class Trial:
    legal_pot: bool  # a ball dropped, no foul (the robot keeps shooting)
    scratch: bool
    potted: tuple[str, ...]
    pockets: tuple[str, ...]
    leaves_shot: bool  # legal pot and the next ball can be potted from where the cue ball stopped
    nine_on_break: bool  # the 9 dropped on the break and won (never in 10-ball)
    cue_end: Position | None
    # No scratch and a pot for the next shot, whether or not anything dropped. What matters
    # when the robot keeps shooting after a dry break (see robot.PoolRobot keep_going_after_break).
    safe_and_shot: bool = False
    unmoved: int = 0  # object balls that stayed within 3 cm of their rack spot (pack not opened)
    legal: bool = True  # no foul (Chinese 8-ball: the break also scored its 4 points)
    points: int = 0  # Chinese 8-ball break points: balls back over the head string + balls potted
    one_in_middle: bool = False  # the 1 went in a middle pocket and the cue ball stayed up


def play_one(physics, cand: Candidate, rack_seed: int, gap: float, arm: CueArmError | None, place_error: float,
             game_kind: str = "nine", sight_error: float | None = None) -> Trial:
    """`sight_error` (metres, 1 sd): the robot looks at where the cue ball lies, this much off, and
    re-aims from there. None: it strikes as planned, however the cue ball was placed."""
    rng = random.Random(rack_seed)
    new_game, make_rack = GAMES[game_kind]
    rack = nine_ball_rack(rng, gap, nine_on_spot=True) if cand.nine_on_spot else make_rack(rng, gap)
    cue = (cand.cue_x + rng.gauss(0, place_error), cand.cue_y + rng.gauss(0, place_error))
    table = rack.with_ball_at("white", cue)
    shot = cand.shot()
    if sight_error is not None:
        seen = (cue[0] + rng.gauss(0, sight_error), cue[1] + rng.gauss(0, sight_error))
        shot = replace(cand, cue_x=seen[0], cue_y=seen[1]).shot()
    if arm is not None:
        shot = arm.add_to(shot, rng)
    result = physics.simulate(table, shot)
    game = new_game()
    game.play(outcome_of(result))
    potted = tuple(result.potted_ball_ids)
    pockets = tuple(physics.pocket_names[i] for i in result.pockets_entered)
    scratch = "white" in potted
    legal = game.last_foul is None and bool(potted) and not scratch
    has_shot = False
    if not scratch:
        if game.is_over:
            has_shot = True
        else:
            after = result.final_table
            targets = [ball_id(n) for n in _legal_targets(game) if ball_id(n) in after.positions]
            if targets:
                has_shot = pot_geometry.next_pot_ease(after, targets, physics.pockets, physics.table) > 0
    after = result.final_table.positions
    unmoved = sum(1 for b, p in rack.positions.items()
                  if b != "white" and b in after and distance(p, after[b]) < 0.03)
    has_shot = has_shot and unmoved <= 1
    return Trial(legal, scratch, potted, pockets, legal and has_shot, legal and game.is_over,
                 result.final_table.positions.get("white"), has_shot, unmoved,
                 game.last_foul is None, break_points(result),
                 not scratch and any(b == "1" and p in ("lc", "rc") for b, p in zip(potted, pockets)))


_physics = None


def _work(args):
    global _physics
    if _physics is None:
        from mr147.physics import PhysicsSimulator
        from mr147.pool.table import CHINESE_TABLE, POOL_TABLE
        _physics = PhysicsSimulator(CHINESE_TABLE if args[5] == "chinese" else POOL_TABLE)
    cand, seeds, gap, arm, place_error, game_kind, sight_error = args
    return cand, [play_one(_physics, cand, s, gap, arm, place_error, game_kind, sight_error) for s in seeds]


def summarise(cand: Candidate, trials: list[Trial]) -> dict:
    n = len(trials)
    pockets = Counter()
    balls = Counter()
    for t in trials:
        if t.legal_pot:
            for b, p in zip(t.potted, t.pockets):
                if b != "white":
                    pockets[p] += 1
                    balls[b] += 1
    return {
        **asdict(cand),
        "trials": n,
        "pot": sum(t.legal_pot for t in trials) / n,
        "pot_and_shot": sum(t.leaves_shot for t in trials) / n,
        "scratch": sum(t.scratch for t in trials) / n,
        "safe_and_shot": sum(t.safe_and_shot for t in trials) / n,
        "pack_stays": sum(t.unmoved > 1 for t in trials) / n,
        "legal": sum(t.legal for t in trials) / n,
        "points": sum(t.points for t in trials) / n,
        "one_in_middle": sum(t.one_in_middle for t in trials) / n,
        "nine": sum(t.nine_on_break for t in trials) / n,
        "pockets": dict(pockets),
        "balls": dict(balls),
    }


def candidates(full: bool, game_kind: str = "nine") -> list[Candidate]:
    if game_kind == "chinese":  # within 16 cm of a long cushion, behind the head string
        if not full:
            return [Candidate(HEAD_STRING_X - 0.03, y, a, 10.0, 0.0) for y in (0.48, 0.58) for a in (0.0, 0.3)]
        return [Candidate(*c) for c in itertools.product(
            (HEAD_STRING_X - 0.03, HEAD_STRING_X - 0.30), (0.48, 0.53, 0.59),
            (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6), (9.0, 11.0, 13.0), (-0.3, 0.0, 0.25))]
    if not full:
        return [Candidate(HEAD_STRING_X - 0.03, y, a, 9.0, 0.0) for y in (0.0, 0.5) for a in (0.0, 0.3)]
    xs = (HEAD_STRING_X - 0.03, HEAD_STRING_X - 0.30)
    ys = (0.0, 0.25, 0.45, 0.55)
    aims = (-0.6, -0.3, 0.0, 0.3, 0.6)
    speeds = (5.0, 7.0, 9.0, 11.0)
    heights = (-0.3, 0.0, 0.25)
    return [Candidate(*c) for c in itertools.product(xs, ys, aims, speeds, heights)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--game", choices=("nine", "ten", "chinese"), default="nine",
                    help="chinese: 15-ball rack on the Chinese table, legal only with 4 break points")
    ap.add_argument("--racks", type=int, default=4)
    ap.add_argument("--gap", type=float, default=0.0005, help="metres between racked balls (0.0005 = half a mm)")
    ap.add_argument("--no-arm-error", action="store_true")
    ap.add_argument("--arm-scale", type=float, default=1.0, help="multiply the arm's error (0.5 = twice as precise)")
    ap.add_argument("--play-arm", action="store_true",
                    help="the arm error pool.play uses (0.03 deg, 2%% speed, 0.01 tip) instead of the older 0.08 deg")
    ap.add_argument("--place-error", type=float, default=0.002, help="cue ball placement error, metres (1 sd)")
    ap.add_argument("--sight-error", type=float, default=None,
                    help="re-aim from where the cue ball is seen, this far off in metres (0.0003 = the head camera); "
                         "default: no re-aiming")
    ap.add_argument("--full", action="store_true", help="the whole candidate grid (default: 4 for a quick check)")
    ap.add_argument("--only", type=str, default=None, help="JSON list of candidate dicts to test instead")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--rank-by", choices=("pot_and_shot", "safe_and_shot", "one_in_middle"), default="pot_and_shot",
                    help="safe_and_shot: no scratch and a pot next, even if nothing dropped; "
                         "one_in_middle: the 1 in a middle pocket")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    cands = [Candidate(**c) for c in json.load(open(a.only))] if a.only else candidates(a.full, a.game)
    seeds = [a.seed * 100_000 + i for i in range(a.racks)]  # same racks for every candidate
    base = CueArmError(0.03, 0.02, 0.01) if a.play_arm else CueArmError()
    arm = None if a.no_arm_error else CueArmError(base.direction_deg * a.arm_scale, base.speed_fraction * a.arm_scale,
                                                  base.tip_offset * a.arm_scale)
    jobs = [(c, seeds, a.gap, arm, a.place_error, a.game, a.sight_error) for c in cands]
    t0 = time.time()
    if a.workers > 1:
        with Pool(a.workers) as pool:
            done = pool.map(_work, jobs, chunksize=1)
    else:
        done = [_work(j) for j in jobs]
    rows = [summarise(c, t) for c, t in done]
    rows.sort(key=lambda r: (r[a.rank_by], r["pot"]), reverse=True)
    json.dump({"settings": vars(a), "seconds": time.time() - t0, "rows": rows}, open(a.out, "w"), indent=1)
    for r in rows[:15]:
        print(f"x={r['cue_x']:.2f} y={r['cue_y']:+.2f} aim={r['aim']:+.1f} v={r['speed']:.0f} h={r['height']:+.2f}  "
              f"pot {r['pot']:.0%}  1 in middle {r['one_in_middle']:.0%}  pot+shot {r['pot_and_shot']:.0%}  safe+shot {r['safe_and_shot']:.0%}  pack stays {r['pack_stays']:.0%}  scratch {r['scratch']:.0%}  legal {r['legal']:.0%}  {r['pockets']}")
    print(f"{len(rows)} candidates x {a.racks} racks in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
