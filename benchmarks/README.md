# Benchmark results

Results files from `mr147-bench` (see the main README, "Is the planner getting better?").

| File | What |
|---|---|
| `baseline-main-quick.json` | main at 02c9e0e, quick suite, default planner |
| `snooker-escapes-quick.json` | PR #33 (claude/snooker-escapes) at b33d1ef, same suite |

Compare a new run against the baseline:

    uv run mr147-bench run --suite quick --out benchmarks/my-change.json
    uv run mr147-bench compare benchmarks/baseline-main-quick.json benchmarks/my-change.json

These were run on a 4-core cloud machine (Linux, Python 3.13, pooltool 0.5.0, panda3d
1.10.16 from PyPI). Scores don't depend on the machine; plan times do, so compare
times only between runs on the same computer. When the planner on main gets better,
record a new baseline.

`benchmarks/runs/` (made by `mr147-bench branches`) is not kept in git.
