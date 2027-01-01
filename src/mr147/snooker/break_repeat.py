"""How repeatable is a snooker break-off? The snooker version of mr147.pool.break_repeat.

Same error levels (today / template / precise / perfect: arm error, how loosely the
reds are racked, cue ball placement) and the same spread numbers. Reds are all
alike, so "same pockets" counts colours ("red->rt"), and each red's spread is
measured from the rack spot it started on.

A snooker break-off does not have to pot anything for a solo display: the robot
plays on either way. So "useful" here means no foul, the cue ball stays up, and
the robot has a ball it may pot next (a red, or a colour if a red dropped).

    python -m mr147.snooker.break_repeat --trials 6 --out small.json
    python -m mr147.snooker.break_repeat --full --trials 60 --workers 4 --out big.json
"""

import argparse
import itertools
import json
import random
import time
from dataclasses import asdict, dataclass
from multiprocessing import Pool

from mr147.pool.break_repeat import CONDITIONS, Conditions, Outcome, summarise
from mr147.shot_planner import pot_geometry
from mr147.snooker.balls import Colour, colour_of
from mr147.snooker.break_study import Candidate
from mr147.snooker.layouts import full_rack
from mr147.snooker.table import BAULK_LINE_X, distance

# The most repeatable break-off found (2026-12-13, 60 racks per error level): gentle, thin
# on the back-corner red, a touch of left side. Today's error: 98% leave a red to pot,
# reds spread 3.5 cm; with a racking template 0.6-1.1 cm.
DISPLAY_BREAK_OFF = Candidate(0.2, "back corner", 0.3, 4.0, -0.35, 0.0)

SNOOKER_NUDGE = {"today": 0.0005, "template": 0.0001, "precise": 0.0001, "perfect": 0.00002, "arm_only": 0.00002,
                 "rack_only": 0.0005, "template_rack_only": 0.0001, "place_only": 0.00002, "half_arm_template": 0.0001}


@dataclass(frozen=True)
class SnookerOutcome(Outcome):
    has_next_pot: bool = False


def play_one(physics, cand: Candidate, cond: Conditions, trial_seed: int) -> SnookerOutcome:
    rng = random.Random(trial_seed)
    rack = full_rack(rng, cue_ball=(BAULK_LINE_X - 0.02, 0.0), nudge=SNOOKER_NUDGE[cond.name])
    cue, shot = cand.shot(rack)
    cue = (cue[0] + rng.gauss(0, cond.place_error), cue[1] + rng.gauss(0, cond.place_error))
    table = rack.with_ball_at("white", cue)
    arm = cond.arm()
    if arm is not None:
        shot = arm.add_to(shot, rng)
    result = physics.simulate(table, shot)
    potted = [colour_of(b) for b in result.potted_ball_ids]
    first = result.first_ball_hit
    scratch = Colour.WHITE in potted
    foul = first is None or colour_of(first) != Colour.RED or any(c != Colour.RED for c in potted)
    names = [physics.pocket_names[i] for i in result.pockets_entered]
    pairs = [(colour_of(b).value, p) for b, p in zip(result.potted_ball_ids, names) if b != "white"]
    after = result.final_table
    unmoved = sum(1 for b, p in rack.positions.items()
                  if colour_of(b) == Colour.RED and b in after.positions and distance(p, after.positions[b]) < 0.03)
    has_next = False
    if not foul:
        red_down = Colour.RED in potted
        targets = [b for b in after.positions
                   if (colour_of(b) not in (Colour.RED, Colour.WHITE)) == red_down]
        has_next = pot_geometry.next_pot_ease(after, targets, physics.pockets, physics.table) > 0
    return SnookerOutcome(tuple(b for b, _ in pairs), tuple(p for _, p in pairs), scratch, foul,
                          dict(after.positions), unmoved, has_next)


def summarise_snooker(outcomes: list[SnookerOutcome]) -> dict:
    row = summarise(outcomes)
    n = len(outcomes)
    row["useful"] = sum(not o.foul and o.has_next_pot for o in outcomes) / n
    row["no_foul"] = sum(not o.foul for o in outcomes) / n
    row["reds_moved"] = sum(15 - o.unmoved for o in outcomes) / n  # reds knocked 3 cm or more off their spot
    return row


def repeat_score(row: dict) -> float:
    """Like the pool score, but a break-off counts when it is useful (no foul, a ball to pot next)."""
    return row["useful"] * (0.4 * row["same_pockets"] + 0.3 * row["same_zone"]
                            + 0.3 * max(0.0, 1 - row["cue_spread_cm"] / 30))


_physics = None


def _work(args):
    global _physics
    if _physics is None:
        from mr147.physics import PhysicsSimulator
        from mr147.snooker.table import SNOOKER_TABLE
        _physics = PhysicsSimulator(SNOOKER_TABLE)
    cand, cond, seeds = args
    return cand, cond.name, summarise_snooker([play_one(_physics, cand, cond, s) for s in seeds])


def candidates(full: bool) -> list[Candidate]:
    if not full:  # a gentle safety break-off and a hard one into the pack
        return [Candidate(0.2, "back corner", 0.6, 5.0, 0.0, 0.0), Candidate(0.08, "apex", 0.0, 10.0, 0.0, 0.0)]
    return [Candidate(y, t, a, v, s, h) for y, t, a, v, (s, h) in itertools.product(
        (0.08, 0.2), ("apex", "row3 edge", "back corner"), (0.0, 0.3, 0.6), (4.0, 7.0, 10.0),
        ((0.0, 0.0), (0.0, -0.3), (-0.35, 0.0)))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--conditions", default="today,template,precise,perfect")
    ap.add_argument("--full", action="store_true")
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
            print(f"y={r['cue_y']:+.2f} {r['target']:<11} aim={r['aim']:+.1f} v={r['speed']:.0f} side={r['side']:+.2f} "
                  f"h={r['height']:+.1f}  score {r['score']:.2f}  useful {r['useful']:.0%}  "
                  f"same pockets {r['same_pockets']:.0%}  cue {r['cue_spread_cm']:.0f} cm  "
                  f"balls {r['ball_spread_cm']:.1f} cm  same zone {r['same_zone']:.0%}  reds moved {r['reds_moved']:.1f}  "
                  f"usual {r['usual_pattern']}")
    print(f"{len(jobs)} jobs x {a.trials} trials in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
