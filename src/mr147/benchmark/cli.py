"""mr147-bench: a fixed test for the snooker shot planner.

    mr147-bench run --suite quick --out benchmarks/my-change.json
    mr147-bench run --suite full --workers 4 --out benchmarks/my-change-full.json
    mr147-bench compare benchmarks/baseline-main-quick.json benchmarks/my-change.json
    mr147-bench branches main my-branch --suite quick --workers 4
    mr147-bench show benchmarks/baseline-main-quick.json
    mr147-bench list
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from mr147.benchmark.suite import ERROR_LEVELS, KINDS, PLANNER_PRESETS, SUITES, Position


def _add_run_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--suite", choices=sorted(SUITES), default="quick")
    p.add_argument("--levels", nargs="+", choices=sorted(ERROR_LEVELS), help="override the suite's error levels")
    p.add_argument("--kinds", nargs="+", choices=KINDS, help="only these kinds of table")
    p.add_argument("--planner", choices=PLANNER_PRESETS, default="default",
                   help="planner settings (default = what the robot uses)")
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p.add_argument("--max-shots", type=int, default=40)


def _run_args(a: argparse.Namespace) -> list[str]:
    args = ["--suite", a.suite, "--planner", a.planner, "--workers", str(a.workers), "--max-shots", str(a.max_shots)]
    if a.levels:
        args += ["--levels", *a.levels]
    if a.kinds:
        args += ["--kinds", *a.kinds]
    return args


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="mr147-bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="play the suite and save the results")
    _add_run_options(run)
    run.add_argument("--out", type=Path, required=True, help="results file (.json)")
    run.add_argument("--label", help="name shown in comparisons (default: the git branch)")

    cmp_ = sub.add_parser("compare", help="compare two results files (A = before, B = after)")
    cmp_.add_argument("a", type=Path)
    cmp_.add_argument("b", type=Path)

    br = sub.add_parser("branches", help="run the suite on two git branches and compare them")
    br.add_argument("a", help="git branch or commit (before)")
    br.add_argument("b", help="git branch or commit (after)")
    _add_run_options(br)
    br.add_argument("--out-dir", type=Path, default=Path("benchmarks/runs"))

    show = sub.add_parser("show", help="print one results file's headline numbers")
    show.add_argument("results", type=Path)

    sub.add_parser("list", help="list the suites, error levels and kinds of table")

    a = ap.parse_args(argv)
    if a.command == "run":
        _run(a)
    elif a.command == "compare":
        from mr147.benchmark.compare import compare
        from mr147.benchmark.runner import load_results

        print(compare(load_results(a.a), load_results(a.b)))
    elif a.command == "branches":
        from mr147.benchmark.branches import run_on_ref, safe_name
        from mr147.benchmark.compare import compare
        from mr147.benchmark.runner import load_results

        tag = f"{a.suite}-{a.planner}"
        outs = [run_on_ref(ref, a.out_dir / f"{safe_name(ref)}-{tag}.json", _run_args(a)) for ref in (a.a, a.b)]
        print()
        print(compare(load_results(outs[0]), load_results(outs[1])))
    elif a.command == "show":
        from mr147.benchmark.metrics import format_summary
        from mr147.benchmark.runner import load_results

        data = load_results(a.results)
        print(f"{data['label']} ({data['code'].get('commit')}), suite {data['suite']}, planner "
              f"{data['planner_preset']}, {data['wall_seconds']:.0f}s")
        print(format_summary(data["summary"]))
    else:
        for name, spec in SUITES.items():
            print(f"{name}: {len(spec['positions'])} tables x levels {', '.join(spec['levels'])}")
        for name, lvl in ERROR_LEVELS.items():
            print(f"  {name}: aim {lvl.aim_deg} deg, speed {lvl.speed_fraction:.0%}, tip {lvl.tip_offset}, "
                  f"camera {lvl.camera_mm} mm")
        print("kinds of table: " + ", ".join(KINDS))


def _run(a: argparse.Namespace) -> None:
    from mr147.benchmark.metrics import format_summary
    from mr147.benchmark.runner import jobs_for, run, write_results

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    positions = None
    if a.kinds:
        positions = [p for p in SUITES[a.suite]["positions"] if p.kind in a.kinds]
    jobs = jobs_for(a.suite, a.levels, positions)
    started = time.time()

    def progress(frame, done, total):
        print(f"[{done}/{total}] {frame.level}/{frame.position}: {frame.score} of {frame.best_possible} "
              f"({frame.ending}, {len(frame.shots)} shots, {frame.seconds:.0f}s)", flush=True)

    frames = run(jobs, preset=a.planner, workers=a.workers, max_shots=a.max_shots, on_frame=progress)
    data = write_results(a.out, frames, suite=a.suite, preset=a.planner, max_shots=a.max_shots,
                         wall_seconds=time.time() - started, workers=a.workers, label=a.label)
    print()
    print(format_summary(data["summary"]))
    print(f"saved {a.out} ({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main(sys.argv[1:])
