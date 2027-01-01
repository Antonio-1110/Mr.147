"""Fixed tests for the shot planner: is the new version really better?

The same starting tables, the same arm and camera error, the same random draws,
every time. Play each table until the break ends, score it, and compare two runs.

    uv run mr147-bench run --suite quick --out benchmarks/my-change.json
    uv run mr147-bench compare benchmarks/baseline-main-quick.json benchmarks/my-change.json
    uv run mr147-bench branches main my-branch --suite quick

    suite.py     the starting tables, the error levels and the planner presets
    runner.py    plays one table through the real robot loop, and a whole suite
    metrics.py   clearance rate, breaks, pot rate, position error, fallback use, timing
    compare.py   the difference between two runs, and whether it is more than luck
    branches.py  run the suite on two git branches side by side

9-ball, 10-ball and Chinese 8-ball have their own test, scored by the chance of clearing:

    uv run mr147-bench pool --out benchmarks/my-change.json

    pool_tables.py (and .json)  the fixed tables, as the break left them
    pool_suite.py               plays them, the scorecard and the comparison
"""

from mr147.benchmark.suite import ERROR_LEVELS, PLANNER_PRESETS, SUITES, Position

__all__ = ["ERROR_LEVELS", "PLANNER_PRESETS", "SUITES", "Position"]
