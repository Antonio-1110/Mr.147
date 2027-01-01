"""How well do the robot's eyes work over whole 9-ball racks? Old eyes against new, with any ball finder.

    uv run python scripts/score_eyes.py --racks 1                                   # try it small first
    uv run python scripts/score_eyes.py --racks 20 --camera models/pool.pt --reader models/pool-reader.pt
    uv run python scripts/score_eyes.py --racks 20 --camera models/pool.pt --reader models/pool-reader.pt --old

Plays racks as `mr147.pool.play --keep-going-after-break` does, and before every shot compares where
the robot thinks each ball is with where it really is. One JSON line per shot goes to --out, then one per rack.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from mr147.pool import play
from mr147.pool.robot import PoolRobot
from mr147.pool.simulated_table import SimulatedPoolTable


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--racks", type=int, default=1)
    ap.add_argument("--camera", default="rendered", help="'rendered' or a trained finder (.pt)")
    ap.add_argument("--reader", help="close-up number reader (.pt)")
    ap.add_argument("--old", action="store_true", help="the older eyes (play --no-sharp)")
    ap.add_argument("--helpers", type=int, default=0, help="see play --helpers; 0 when several of these run at once")
    ap.add_argument("--out", type=Path, default=Path("results/score-eyes.jsonl"))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out = args.out.open("w")

    now: dict = {}
    shots: list[dict] = []
    reports = []
    run_rack, hit = PoolRobot.run_rack, SimulatedPoolTable.play

    def watched_run_rack(self, *a, **k):
        now["robot"] = self
        report = run_rack(self, *a, **k)
        reports.append((now["seed"], report))
        return report

    def watched_hit(self, shot):
        robot = now["robot"]
        if robot.shots:  # not the break
            believed, really = robot.memory.table.positions, self.true_table.positions
            shots.append(dict(seed=now["seed"], shot=robot.shots + 1,
                              off_mm={b: round(1000 * math.dist(p, really[b]), 3) for b, p in believed.items() if b in really},
                              not_there=sorted(set(believed) - set(really)), unseen=sorted(set(really) - set(believed))))
            out.write(json.dumps(shots[-1]) + "\n")
            out.flush()
        hit(self, shot)

    PoolRobot.run_rack, SimulatedPoolTable.play = watched_run_rack, watched_hit
    options = ["--camera", args.camera, "--keep-going-after-break", "--helpers", str(args.helpers)]
    options += ["--reader", args.reader] if args.reader else []
    options += ["--no-sharp"] if args.old else []
    started = time.time()
    # One call for all racks, because only one 3D renderer can be opened per program.
    first_table = SimulatedPoolTable.__init__

    def count_racks(self, *a, **k):
        first_table(self, *a, **k)
        now["seed"] = k.get("random_seed", now.get("seed"))

    SimulatedPoolTable.__init__ = count_racks
    play.main(["--seed", str(args.seed), "--racks", str(args.racks), *options])
    for seed, r in reports:  # only now: play first checks that the last ball really dropped
        out.write(json.dumps(dict(seed=seed, won=r.won, note=r.note, shots=r.shots)) + "\n")
    out.close()

    def spread(values):
        if not values:
            return "none"
        return f"half within {np.median(values):.2f} mm, 9 in 10 within {np.percentile(values, 90):.2f} mm, worst {max(values):.1f} mm"

    print(f"\n{'old' if args.old else 'new'} eyes, finder {args.camera}, racks {args.seed}-{args.seed + args.racks - 1}, "
          f"{(time.time() - started) / 60:.1f} min")
    print("cue ball: ", spread([s["off_mm"]["white"] for s in shots if "white" in s["off_mm"]]))
    print("all balls:", spread([v for s in shots for v in s["off_mm"].values()]))
    print(f"shots {len(shots)}, with a ball unseen {sum(bool(s['unseen']) for s in shots)}, "
          f"with a ball that isn't there {sum(bool(s['not_there']) for s in shots)}")
    print(f"racks cleared: {sum(r.won for _, r in reports)} of {len(reports)}")


if __name__ == "__main__":
    main()
