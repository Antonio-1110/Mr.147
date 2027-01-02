# Benchmark results

Results files from `mr147-bench` (see the main README, "Is the planner getting better?").

| File | What |
|---|---|
| `baseline-main-quick.json` | main at 02c9e0e, quick suite, default planner |
| `snooker-escapes-quick.json` | PR #33 (claude/snooker-escapes) at b33d1ef, same suite |
| `baseline-main-full.json` | main at 02c9e0e, full suite, default planner |
| `snooker-escapes-full.json` | PR #33 at b33d1ef, full suite |

Compare a new run against the baseline:

    uv run mr147-bench run --suite quick --out benchmarks/my-change.json
    uv run mr147-bench compare benchmarks/baseline-main-quick.json benchmarks/my-change.json

Baseline numbers (main, full suite):

| | perfect | realistic | rough |
|---|---|---|---|
| tables cleared | 25 of 30 | 0 of 30 | 0 of 30 |
| mean break | 82.6 | 7.7 | 2.0 |
| max break | 147 | 32 | 9 |
| pot rate (planner's predicted chance) | 100% (100%) | 70% (68%) | 46% (45%) |
| cue ball position error, median / 90th percentile | 0 / 0 mm | 101 / 727 mm | 116 / 588 mm |
| fallback shots (banks, kicks) | 2.5% | 7.3% | 13% |
| plan time per shot | 7.2 s | 9.9 s | 12.7 s |

With perfect hardware all 5 tables that weren't cleared ended with no plan (no
pot the planner could find). With realistic error the breaks end on misses: at a
70% pot rate a break lasts about 3 shots, and a 147 needs 36 in a row.

These were run on a 4-core cloud machine (Linux, Python 3.13, pooltool 0.5.0, panda3d
1.10.16 from PyPI). Scores don't depend on the machine; plan times do, so compare
times only between runs on the same computer. When the planner on main gets better,
record a new baseline.

`benchmarks/runs/` (made by `mr147-bench branches`) is not kept in git.

## Pool (9-ball, 10-ball, Chinese 8-ball)

`pool-baseline.json`: the standard pool test on main at 2ed832c (2027-01-01), all 60 tables of each game,
with the planner as the robot plays. Compare a change against it:

    uv run mr147-bench pool --out benchmarks/my-change.json
    uv run mr147-bench compare benchmarks/pool-baseline.json benchmarks/my-change.json

| | clears | gets through | shot success | tables with no chance |
|---|---|---|---|---|
| 9-ball | 68.9% +-4 | 80.2% +-4 | 95.6% | 1 of 60 |
| 10-ball | 41.0% +-7 | 59.9% +-6 | 91.6% | 7 of 60 |
| Chinese 8-ball | 2.4% +-1 | 37.4% +-3 | 65.4% | 20 of 60 |

| Push outs | tables that used one | clears with one | clears without | cleared with no push out |
|---|---|---|---|---|
| 9-ball | 31 of 60 | 68.3% | 69.6% | 33.7% |
| 10-ball | 27 of 60 | 45.8% | 37.1% | 20.4% |

With push outs switched off (`--no-push-out`, `pool-baseline-no-push-out.json`, same planner), the goal itself:
9-ball clears 51.6% (17 points below the standard run), 10-ball 33.1% (8 points below).

It took 11 minutes on 4 cores. When the planner on main gets better, record a new baseline.

`pool-fine-tuning.json` (9-ball) and `pool-fine-tuning-ten.json` (10-ball): after the planner started to
fine-tune its best shots (2027-01-01). 83.7% and 68.9% clears. They use a newer simulator than `pool-baseline.json` (balls no longer roll through what they
start out touching), so `compare` warns: main's planner on that simulator gets 70.7% at 9-ball, not 68.9%.
