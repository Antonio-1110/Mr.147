"""Snooker break-off study: how often each break-off pots a red, on imperfect racks with arm error.

Same idea as mr147.pool.break_study. Each candidate (cue ball spot in the D, which
red to hit and how thick, speed, spin) is played on many slightly different racks
with the arm's error added.

    python -m mr147.snooker.break_study --racks 4 --out small.json      # quick check
    python -m mr147.snooker.break_study --full --racks 30 --workers 4 --out big.json

A break-off "pots" when a red goes down, the first ball hit was a red, and no
colour or the cue ball went down. "pot_and_shot" also needs a colour to be
pottable from where the cue ball stopped (the next shot of a clearance).
"""

import argparse
import itertools
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from multiprocessing import Pool

from mr147.interfaces.cue_arm import Shot
from mr147.shot_planner import pot_geometry
from mr147.shot_planner.uncertainty import CueArmError
from mr147.snooker.balls import Colour, colour_of, make_red_id
from mr147.snooker.layouts import full_rack
from mr147.snooker.table import BALL_RADIUS, BAULK_LINE_X, Position, distance

# Reds by (row, place in row): row 0 is the apex, place 0 is the -y end of the row.
RED_INDEX = {(r, i): k for k, (r, i) in enumerate((r, i) for r in range(5) for i in range(r + 1))}
TARGETS = {  # a few reds worth trying, on the +y half (the -y half is the mirror image)
    "apex": (0, 0),
    "row2 edge": (1, 1),
    "row3 edge": (2, 2),
    "row4 edge": (3, 3),
    "back corner": (4, 4),
}


@dataclass(frozen=True)
class Candidate:
    cue_y: float  # across the D, metres (D radius 0.292; brown at 0, so keep |y| > 0.06)
    target: str  # a key of TARGETS
    aim: float  # ball radii from a full hit on the target (+ = hit its +y side, so it goes -y)
    speed: float
    side: float
    height: float

    def shot(self, rack) -> tuple[Position, Shot]:
        cue = (BAULK_LINE_X - 0.02, self.cue_y)
        red = rack.positions[make_red_id(RED_INDEX[TARGETS[self.target]])]
        direction = pot_geometry.direction_deg(cue, red)
        direction += math.degrees(math.atan2(self.aim * BALL_RADIUS, distance(cue, red)))
        return cue, Shot(direction, self.speed, side=self.side, height=self.height)


@dataclass(frozen=True)
class Trial:
    reds: int  # reds potted on a legal break-off (0 if a foul)
    foul: bool
    pot_and_shot: bool


def play_one(physics, cand: Candidate, rack_seed: int, arm: CueArmError | None, place_error: float) -> Trial:
    rng = random.Random(rack_seed)
    rack = full_rack(rng, cue_ball=(BAULK_LINE_X - 0.02, 0.0))
    cue, shot = cand.shot(rack)
    cue = (cue[0] + rng.gauss(0, place_error), cue[1] + rng.gauss(0, place_error))
    table = rack.with_ball_at("white", cue)
    if arm is not None:
        shot = arm.add_to(shot, rng)
    result = physics.simulate(table, shot)
    potted = [colour_of(b) for b in result.potted_ball_ids]
    first = result.first_ball_hit
    foul = first is None or colour_of(first) != Colour.RED or any(c != Colour.RED for c in potted)
    reds = 0 if foul else potted.count(Colour.RED)
    shot_next = False
    if reds:
        after = result.final_table
        colours = [b for b in after.positions if colour_of(b) not in (Colour.RED, Colour.WHITE)]
        shot_next = pot_geometry.next_pot_ease(after, colours, physics.pockets, physics.table) > 0
    return Trial(reds, foul, shot_next)


_physics = None


def _work(args):
    global _physics
    if _physics is None:
        from mr147.physics import PhysicsSimulator
        from mr147.snooker.table import SNOOKER_TABLE
        _physics = PhysicsSimulator(SNOOKER_TABLE)
    cand, seeds, arm, place_error = args
    return cand, [play_one(_physics, cand, s, arm, place_error) for s in seeds]


def summarise(cand: Candidate, trials: list[Trial]) -> dict:
    n = len(trials)
    return {
        **asdict(cand),
        "trials": n,
        "pot": sum(t.reds > 0 for t in trials) / n,
        "pot_and_shot": sum(t.pot_and_shot for t in trials) / n,
        "foul": sum(t.foul for t in trials) / n,
        "reds_per_break": sum(t.reds for t in trials) / n,
        "reds_count": dict(Counter(t.reds for t in trials)),
    }


def candidates(full: bool) -> list[Candidate]:
    if not full:
        return [Candidate(0.2, "apex", 0.0, 8.0, 0.0, 0.0), Candidate(0.08, "back corner", 0.6, 5.0, 0.3, 0.0)]
    ys = (-0.2, -0.08, 0.08, 0.2)  # brown sits at 0
    aims = (-0.6, -0.3, 0.0, 0.3, 0.6)
    speeds = (4.0, 7.0, 10.0)
    spins = ((0.0, -0.3), (0.0, 0.25), (0.35, 0.0), (-0.35, 0.0))
    return [Candidate(y, t, a, v, s, h) for y, t, a, v, (s, h) in itertools.product(ys, TARGETS, aims, speeds, spins)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--racks", type=int, default=4)
    ap.add_argument("--no-arm-error", action="store_true")
    ap.add_argument("--arm-scale", type=float, default=1.0, help="multiply the arm's error (0.5 = twice as precise)")
    ap.add_argument("--place-error", type=float, default=0.002)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--only", type=str, default=None, help="JSON list of candidate dicts to test instead")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    cands = [Candidate(**c) for c in json.load(open(a.only))] if a.only else candidates(a.full)
    seeds = [a.seed * 100_000 + i for i in range(a.racks)]
    base = CueArmError()
    arm = None if a.no_arm_error else CueArmError(base.direction_deg * a.arm_scale, base.speed_fraction * a.arm_scale,
                                                  base.tip_offset * a.arm_scale)
    jobs = [(c, seeds, arm, a.place_error) for c in cands]
    t0 = time.time()
    if a.workers > 1:
        with Pool(a.workers) as pool:
            done = pool.map(_work, jobs, chunksize=1)
    else:
        done = [_work(j) for j in jobs]
    rows = sorted((summarise(c, t) for c, t in done), key=lambda r: (r["pot_and_shot"], r["pot"]), reverse=True)
    json.dump({"settings": vars(a), "seconds": time.time() - t0, "rows": rows}, open(a.out, "w"), indent=1)
    for r in rows[:15]:
        print(f"y={r['cue_y']:+.2f} {r['target']:<11} aim={r['aim']:+.1f} v={r['speed']:.0f} side={r['side']:+.2f} "
              f"h={r['height']:+.2f}  pot {r['pot']:.0%}  pot+shot {r['pot_and_shot']:.0%}  foul {r['foul']:.0%}")
    print(f"{len(rows)} candidates x {a.racks} racks in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
