"""How repeatable is a 9-ball break? Play the same break many times and see how much the result moves.

For a display robot the goal is a break that looks the same every time: the same
balls into the same pockets, the cue ball stopping in the same place, the pack
spreading the same way. A break can never be copied exactly (it is chaotic), so
this measures how close each break gets, under a few levels of real-world error:

    today     today's arm error, a hand rack (0.5 mm gaps), cue ball placed to 2 mm
    template  today's arm, a racking template (0.1 mm gaps), cue ball placed to 1 mm
    touching  today's arm, every ball touching (0.03 mm gaps at most), cue ball placed to 1 mm
    precise   a 4x more precise arm, template rack, cue ball placed to 0.5 mm
    perfect   almost no error at all (0.02 mm gaps, a twentieth of today's arm error)

The rack is always set up in the same order (a display racks the same way each
time); only the tiny gaps and nudges change. Every break is played on the same
trials, so breaks are compared fairly.

    python -m mr147.pool.break_repeat --trials 6 --out small.json              # quick check
    python -m mr147.pool.break_repeat --trials 60 --workers 4 --out big.json   # full grid

What it reports for each break (and each error level):
    drop          share of breaks where a ball drops and nothing fouls
    same pockets  share of breaks matching the most common "which ball into which pocket"
    cue spread    how far the cue ball usually stops from its usual spot (median, cm)
    ball spread   the same for the object balls left on the table (median over balls, cm)
    same zone     share of balls that end in their usual eighth of the table
    opens         share of breaks where at most one ball stays near its rack spot
"""

import argparse
import itertools
import json
import math
import random
import statistics
import time
from collections import Counter
from dataclasses import asdict, dataclass
from multiprocessing import Pool

from mr147.pool.break_study import Candidate
from mr147.pool.layouts import nine_ball_rack
from mr147.pool.nine_ball import NineBallGame
from mr147.pool.shot_goals import outcome_of
from mr147.pool.table import HEAD_STRING_X, TABLE_LENGTH, TABLE_WIDTH, Position, distance
from mr147.shot_planner.uncertainty import CueArmError

TODAY_ARM = CueArmError(0.03, 0.02, 0.01)  # what pool.play uses for "today's arm"


@dataclass(frozen=True)
class Conditions:
    name: str
    arm_scale: float  # x today's arm error
    gap: float  # metres between racked balls
    place_error: float  # cue ball placement error, metres (1 sd)

    def arm(self) -> CueArmError | None:
        if self.arm_scale == 0:
            return None
        return CueArmError(TODAY_ARM.direction_deg * self.arm_scale, TODAY_ARM.speed_fraction * self.arm_scale,
                           TODAY_ARM.tip_offset * self.arm_scale)


CONDITIONS = {
    "today": Conditions("today", 1.0, 0.0005, 0.002),
    "template": Conditions("template", 1.0, 0.0001, 0.001),
    "touching": Conditions("touching", 1.0, 0.00003, 0.001),
    "precise": Conditions("precise", 0.25, 0.0001, 0.0005),
    "perfect": Conditions("perfect", 0.05, 0.00002, 0.0001),
    # One source of error at a time (the others "perfect"), to see which matters most.
    "arm_only": Conditions("arm_only", 1.0, 0.00002, 0.0001),
    "rack_only": Conditions("rack_only", 0.05, 0.0005, 0.0001),
    "template_rack_only": Conditions("template_rack_only", 0.05, 0.0001, 0.0001),
    "place_only": Conditions("place_only", 0.05, 0.00002, 0.002),
    "half_arm_template": Conditions("half_arm_template", 0.5, 0.0001, 0.001),
}

RACK_ORDER_SEED = 147  # the one rack order the display always uses


@dataclass(frozen=True)
class Outcome:
    potted: tuple[str, ...]  # object balls, in order
    pockets: tuple[str, ...]  # pocket for each of `potted`
    scratch: bool
    foul: bool
    final: dict[str, Position]  # every ball left on the table (cue ball included)
    unmoved: int  # object balls still within 3 cm of their rack spot


def play_one(physics, cand: Candidate, cond: Conditions, trial_seed: int) -> Outcome:
    rng = random.Random(trial_seed)
    rack = nine_ball_rack(rng, cond.gap, order=random.Random(RACK_ORDER_SEED))
    cue = (cand.cue_x + rng.gauss(0, cond.place_error), cand.cue_y + rng.gauss(0, cond.place_error))
    table = rack.with_ball_at("white", cue)
    shot = cand.shot()
    arm = cond.arm()
    if arm is not None:
        shot = arm.add_to(shot, rng)
    result = physics.simulate(table, shot)
    game = NineBallGame()
    game.play(outcome_of(result))
    names = [physics.pocket_names[i] for i in result.pockets_entered]
    pairs = [(b, p) for b, p in zip(result.potted_ball_ids, names) if b != "white"]
    after = result.final_table.positions
    unmoved = sum(1 for b, p in rack.positions.items()
                  if b != "white" and b in after and distance(p, after[b]) < 0.03)
    return Outcome(tuple(b for b, _ in pairs), tuple(p for _, p in pairs), "white" in result.potted_ball_ids,
                   game.last_foul is not None, dict(after), unmoved)


def zone(p: Position) -> int:
    """Which eighth of the table (4 along x 2 across) a position is in."""
    col = min(3, max(0, int((p[0] + TABLE_LENGTH / 2) / (TABLE_LENGTH / 4))))
    return col * 2 + (p[1] >= 0)


def _median_point(points: list[Position]) -> Position:
    return statistics.median(p[0] for p in points), statistics.median(p[1] for p in points)


def spread_cm(points: list[Position]) -> float:
    """Median distance from the median spot, in cm."""
    if len(points) < 2:
        return 0.0
    m = _median_point(points)
    return 100 * statistics.median(distance(p, m) for p in points)


def summarise(outcomes: list[Outcome]) -> dict:
    n = len(outcomes)
    drop = sum(bool(o.potted) and not o.foul and not o.scratch for o in outcomes)
    patterns = Counter(tuple(sorted(zip(o.potted, o.pockets))) for o in outcomes)
    pattern, pattern_n = patterns.most_common(1)[0]
    cue_points = [o.final["white"] for o in outcomes if "white" in o.final]
    balls = {b for o in outcomes for b in o.final if b != "white"}
    ball_spreads, zone_hits, zone_total = [], 0, 0
    for b in sorted(balls):
        pts = [o.final[b] for o in outcomes if b in o.final]
        if len(pts) >= max(2, n // 2):  # only balls usually left on the table
            ball_spreads.append(spread_cm(pts))
            zones = Counter(zone(p) for p in pts)
            zone_hits += zones.most_common(1)[0][1]
            zone_total += len(pts)
    return {
        "trials": n,
        "drop": drop / n,
        "scratch": sum(o.scratch for o in outcomes) / n,
        "opens": sum(o.unmoved <= 1 for o in outcomes) / n,
        "same_pockets": pattern_n / n,
        "usual_pattern": [f"{b}->{p}" for b, p in pattern],
        "cue_spread_cm": spread_cm(cue_points),
        "ball_spread_cm": statistics.median(ball_spreads) if ball_spreads else 0.0,
        "same_zone": zone_hits / zone_total if zone_total else 0.0,
        "pockets": dict(Counter(p for o in outcomes for p in o.pockets)),
    }


def repeat_score(row: dict) -> float:
    """One number to rank breaks for a display (higher = more repeatable).

    A break only counts if it drops a ball and opens the pack; past that, the same
    balls in the same pockets and a cue ball that stops in the same place matter most.
    """
    useful = row["drop"] * row["opens"]
    return useful * (0.4 * row["same_pockets"] + 0.3 * row["same_zone"]
                     + 0.3 * max(0.0, 1 - row["cue_spread_cm"] / 30))


_physics = None


def _work(args):
    global _physics
    if _physics is None:
        from mr147.physics import PhysicsSimulator
        from mr147.pool.table import POOL_TABLE
        _physics = PhysicsSimulator(POOL_TABLE)
    cand, cond, seeds = args
    return cand, cond.name, summarise([play_one(_physics, cand, cond, s) for s in seeds])


def candidates(full: bool) -> list[Candidate]:
    x = HEAD_STRING_X - 0.03
    if not full:
        return [Candidate(x, 0.0, 0.0, 9.0, 0.0), Candidate(x, 0.57, 0.1, 10.0, 0.2)]
    grid = [Candidate(x, y, a, v, h) for y, a, v, h in itertools.product(
        (0.0, 0.3, 0.57), (-0.1, 0.0, 0.1), (5.0, 7.0, 9.0, 11.0), (-0.3, 0.0, 0.2))]
    return grid + [Candidate(x, 0.59, -0.1, 11.0, 0.2)]  # the other side-rail break in use


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--conditions", default="today,template,precise,perfect",
                    help="comma list from: " + ",".join(CONDITIONS))
    ap.add_argument("--full", action="store_true", help="the whole candidate grid (default: 2 breaks)")
    ap.add_argument("--only", default=None, help="JSON list of candidate dicts to test instead")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    cands = [Candidate(**c) for c in json.load(open(a.only))] if a.only else candidates(a.full)
    conds = [CONDITIONS[c] for c in a.conditions.split(",")]
    seeds = [a.seed * 100_000 + i for i in range(a.trials)]
    jobs = [(c, k, seeds) for c in cands for k in conds]
    t0 = time.time()
    if a.workers > 1:
        with Pool(a.workers) as pool:
            done = pool.map(_work, jobs, chunksize=1)
    else:
        done = [_work(j) for j in jobs]
    rows = [{**asdict(c), "conditions": k, **s} for c, k, s in done]
    for r in rows:
        r["score"] = repeat_score(r)
    rows.sort(key=lambda r: (r["conditions"], -r["score"]))
    json.dump({"settings": vars(a), "seconds": time.time() - t0, "rows": rows}, open(a.out, "w"), indent=1)
    for k in conds:
        print(f"--- {k.name}")
        for r in [r for r in rows if r["conditions"] == k.name][:10]:
            print(f"y={r['cue_y']:+.2f} aim={r['aim']:+.1f} v={r['speed']:.0f} h={r['height']:+.1f}  "
                  f"score {r['score']:.2f}  drop {r['drop']:.0%}  same pockets {r['same_pockets']:.0%}  "
                  f"cue {r['cue_spread_cm']:.0f} cm  balls {r['ball_spread_cm']:.0f} cm  same zone {r['same_zone']:.0%}  "
                  f"opens {r['opens']:.0%}  scratch {r['scratch']:.0%}  usual {r['usual_pattern']}")
    print(f"{len(jobs)} jobs x {a.trials} trials in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
