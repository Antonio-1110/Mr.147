"""The standard test for the pool planner: 9-ball, 10-ball and Chinese 8-ball on one scorecard.

    mr147-bench pool --out benchmarks/my-change.json             # every game, 60 tables each
    mr147-bench pool --suite quick --out /tmp/try.json           # 20 tables each
    mr147-bench compare benchmarks/pool-baseline.json benchmarks/my-change.json

Everything that could move the score, apart from the planner, is fixed: the tables (pool_tables),
the arm and ball-position error, the pockets, and how often each shot is replayed. So a score
from today can be set next to one from last month. What is *not* fixed is the simulator itself:
each results file carries a fingerprint of it, and `compare` warns when two files differ there.

The score is the chance of clearing the table from after the break (see pool.clear_chance): each
chosen shot is replayed 100 times, and the shares that did their job are multiplied. That has
far less luck in it than counting cleared tables. Next to it stands the share of the table the
robot gets through before its first failure: where clears are close to 0 (Chinese 8-ball with
today's arm), only that one can tell a better planner from a worse one. Push outs are counted too, because the
goal is to clear the rack without one. The planner plays with the settings the robot
uses for that game; --set and --forgiving change them, and the results file says so.
"""

import hashlib
import json
import math
import os
import platform
import statistics
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from mr147.benchmark.pool_tables import POOL_GAMES, StartTable, start_tables

# The name of this set of conditions. Scores only compare under the same name, so change any
# number below (or the tables) only together with the name.
STANDARD = "pool-1"
REPLAYS = 100
ARMS = {
    # aim (deg), speed (share), tip (ball radii), ball positions (m): 1 standard deviation each
    "today": (0.03, 0.02, 0.01, 0.0005),  # what pool.play assumes
    "tough": (0.044, 0.02, 0.01, 0.0005),  # the harder aim error used in earlier studies
}
SUITES = {"quick": 20, "full": 60}  # tables per game
RESULTS_VERSION = 1
PUSH_OUT_GAMES = ("nine", "ten")  # right after the break; heyball rules have no push out


@dataclass
class PoolResult:
    game: str
    seed: int
    chance: float  # of clearing the table
    progress: float  # share of the balls it has to pot that go down before the first failure, on average
    ending: str
    seconds: float
    shots: list[dict] = field(default_factory=list)  # what, chance, expected, thinking (pool.clear_chance.ShotChance)


def progress_of(shots: list, won: bool, balls: int) -> float:
    """Average share of `balls` potted before something fails, from each shot's chance. 1 for a win.

    A win counts as the whole table, also when a combination on the 9 made it short.
    """
    alive, potted, total = 1.0, 0, 0.0  # alive: the chance that every shot so far did its job
    for s in shots:
        total += alive * (1 - s.chance) * min(potted / balls, 1)
        alive *= s.chance
        potted += s.what != "push"
    return total + alive * (1.0 if won else min(potted / balls, 1))


def play_table(start: StartTable, arm: str = "today", changes: dict | None = None, forgiving: bool | None = None,
               replays: int = REPLAYS, push_out: bool = True) -> PoolResult:
    """Play one fixed table to the end. A crash is an ending too (chance 0), so one can't stop the test."""
    from mr147.physics import PhysicsSimulator
    from mr147.pool.clear_chance import ReplayedTable
    from mr147.pool.play import FORGIVING_GAMES
    from mr147.pool.robot import PoolRobot
    from mr147.shot_planner import CueArmError, PlannerSettings, ShotPlanner, Uncertainty

    started = time.perf_counter()
    aim, speed, tip, camera = ARMS[arm]
    error = CueArmError(aim, speed, tip)
    if forgiving is None:
        forgiving = start.game in FORGIVING_GAMES
    make_settings = PlannerSettings.forgiving if forgiving else PlannerSettings
    settings = make_settings(uncertainty=Uncertainty(error, camera), random_seed=start.seed, **(changes or {}))
    physics = PhysicsSimulator(POOL_GAMES[start.game][1])
    table = ReplayedTable(start.table, physics, cue_arm_error=error, camera_error_m=camera,
                          random_seed=start.seed, replays=replays)
    planner = table.watch_planner(ShotPlanner(physics, settings))
    won = False
    try:
        report = PoolRobot(table, table, table, planner, start.game, push_out=push_out).run_from(scratched=start.scratched)
        won, ending = report.won, report.note
    except Exception as e:  # noqa: BLE001
        ending = f"error: {type(e).__name__}: {e}"[:200]
    chance = math.prod(s.chance for s in table.shots) if won else 0.0
    balls = 8 if start.game == "chinese" else len(start.table.positions) - 1  # a group and the 8
    return PoolResult(start.game, start.seed, chance, progress_of(table.shots, won, balls), ending, round(time.perf_counter() - started, 1),
                      [asdict(s) for s in table.shots])


def run(games: list[str], count: int, which: str = "test", arm: str = "today", changes: dict | None = None,
        forgiving: bool | None = None, workers: int = 1, push_out: bool = True,
        on_table: Callable[[PoolResult, int, int], None] | None = None) -> list[PoolResult]:
    # Slowest game first, so the workers finish together.
    starts = [s for game in reversed(games) for s in start_tables(game, which, count)]
    done = []
    with ProcessPoolExecutor(workers) as pool:
        for job in as_completed([pool.submit(play_table, s, arm, changes, forgiving, push_out=push_out) for s in starts]):
            done.append(job.result())
            if on_table:
                on_table(done[-1], len(done), len(starts))
    return sorted(done, key=lambda r: (games.index(r.game), r.seed))


# ---- results files -------------------------------------------------------------------------


def simulator_fingerprint() -> str:
    """Changes when the simulator, the tables' pockets or the way of scoring does."""
    import mr147.physics
    import mr147.pool.clear_chance
    import mr147.pool.table

    files = sorted(Path(mr147.physics.__file__).parent.glob("*.py"))
    files += [Path(m.__file__) for m in (mr147.pool.clear_chance, mr147.pool.table)]
    text = b"\0".join(f.name.encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n") for f in files)
    return hashlib.sha256(text + _pooltool().encode()).hexdigest()[:12]


def _pooltool() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("pooltool-billiards")
    except PackageNotFoundError:
        return "unknown"


def game_summary(results: list[dict]) -> dict:
    chances = [r["chance"] for r in results]
    shots = [s for r in results for s in r["shots"] if s["what"] != "push"]
    thinking = sorted(s["thinking"] for r in results for s in r["shots"]) or [0.0]
    n = len(shots) or 1
    return {
        "tables": len(results),
        "clears": statistics.fmean(chances),
        "give_or_take": _half_range(chances),
        "progress": statistics.fmean(r["progress"] for r in results),
        "progress_give_or_take": _half_range([r["progress"] for r in results]),
        "shot_success": sum(s["chance"] for s in shots) / n,
        "hard_shots": sum(s["chance"] < 0.8 for s in shots) / n,
        "stuck": sum(r["chance"] == 0 for r in results),
        "crashes": sum(r["ending"].startswith("error") for r in results),
        "push_outs": push_outs(results),
        "thinking": statistics.fmean(thinking),
        "thinking_p90": thinking[int(0.9 * (len(thinking) - 1))],
    }


def pushed_out(result: dict) -> bool:
    return any(s["what"] == "push" for s in result["shots"])


def push_outs(results: list[dict]) -> dict:
    """How often the robot pushed out after the break, and the clears with and without.

    Worked out from the shots, so it also works on results saved before push outs were reported.
    """
    with_one = [r["chance"] for r in results if pushed_out(r)]
    without = [r["chance"] for r in results if not pushed_out(r)]
    return {
        "tables": len(with_one),
        "clears_with": statistics.fmean(with_one) if with_one else None,
        "clears_without": statistics.fmean(without) if without else None,
        "clears_no_push": sum(without) / len(results),  # over all tables: one with a push out counts as not cleared
    }


def _half_range(values: list[float]) -> float | None:
    """Half the 95% range of the mean (None with fewer than two values)."""
    return 1.96 * statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None


def write_results(path: Path, results: list[PoolResult], *, suite: str, which: str, arm: str, changes: dict | None,
                  forgiving: bool | None, wall_seconds: float, workers: int, label: str | None = None,
                  push_out: bool = True) -> dict:
    from mr147.benchmark.runner import code_version

    code = code_version()
    rows = [asdict(r) for r in results]
    for r in rows:
        r.update(chance=round(r["chance"], 5), progress=round(r["progress"], 5))
        for s in r["shots"]:
            s.update(chance=round(s["chance"], 3), expected=round(s["expected"], 3), thinking=round(s["thinking"], 2))
    games = list(dict.fromkeys(r["game"] for r in rows))
    data = {
        "test": "pool", "results_version": RESULTS_VERSION, "standard": STANDARD,
        "label": label or code["branch"], "suite": suite, "tables": which, "arm": arm,
        "push_out": push_out,
        "planner": {"changes": changes or {}, "forgiving": "as the robot" if forgiving is None else forgiving},
        "simulator": simulator_fingerprint(), "code": code,
        "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": {"python": platform.python_version(), "pooltool": _pooltool(), "cpus": os.cpu_count(),
                    "workers": workers},
        "wall_seconds": round(wall_seconds, 1),
        "summary": {g: game_summary([r for r in rows if r["game"] == g]) for g in games},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    head = json.dumps(data, indent=1)[:-2]  # then one line per table, to keep the file readable
    path.write_text(head + ',\n "results": [\n' + ",\n".join("  " + json.dumps(r) for r in rows) + "\n ]\n}\n")
    return json.loads(path.read_text())


# ---- the scorecard ---------------------------------------------------------------------------


def _push_out_note(data: dict) -> str:
    return "" if data.get("push_out", True) else ", push outs switched off"


def scorecard(data: dict) -> str:
    lines = [f"{data['label']} ({data['code'].get('commit')}): standard {data['standard']}, {data['suite']} suite, "
             f"{data['tables']} tables, arm: {data['arm']}{_push_out_note(data)}", ""]
    lines.append(f"{'':16}{'clears':>13}{'gets through':>14}{'shot success':>14}{'hard shots':>12}{'stuck':>7}{'thinking':>11}")
    for game, s in data["summary"].items():
        clears, through = (f"{s[key]:.1%}" + ("" if s[luck] is None else f" +-{100 * s[luck]:.0f}")
                           for key, luck in (("clears", "give_or_take"), ("progress", "progress_give_or_take")))
        lines.append(f"{POOL_GAMES[game][0]:16}{clears:>13}{through:>14}{s['shot_success']:>14.1%}"
                     f"{s['hard_shots']:>12.0%}{s['stuck']:>7}{s['thinking']:>9.1f} s")
    lines += ["", "clears: average chance of clearing a table from after the break, with its 95% range",
              "gets through: share of the balls it has to pot that go down before the first failure, on average",
              "hard shots: under 80% to do their job; stuck: tables it had no chance of clearing (no shot left, or one that never works)"]
    lines += ["", f"{'push outs':16}{'used':>13}{'clears with':>14}{'without':>14}{'cleared with no push out':>27}"]
    for game in data["summary"]:
        if game not in PUSH_OUT_GAMES:
            lines.append(f"{POOL_GAMES[game][0]:16}{'not allowed':>13}")
            continue
        rows = [r for r in data["results"] if r["game"] == game]
        p = push_outs(rows)
        used = f"{p['tables']} of {len(rows)}"
        with_one, without = ("-" if p[k] is None else f"{p[k]:.1%}" for k in ("clears_with", "clears_without"))
        lines.append(f"{POOL_GAMES[game][0]:16}{used:>13}{with_one:>14}{without:>14}{p['clears_no_push']:>27.1%}")
    lines += ["", "clears with / without: on the tables where the robot did / did not push out. Different tables, so the",
              "gap is not what a push out is worth",
              "cleared with no push out: over all tables, a table with a push out counting as not cleared (the goal: 100%)"]
    crashes = sum(s["crashes"] for s in data["summary"].values())
    if crashes:
        lines.append(f"WARNING: {crashes} tables crashed and count as 0; see \"ending\" in the results file")
    return "\n".join(lines)


def differences(a: dict, b: dict) -> list[str]:
    """Anything besides the planner that makes two runs not comparable."""
    notes = [f"{key} differs: {a[key]} vs {b[key]}" for key in ("standard", "tables", "arm") if a[key] != b[key]]
    if a["simulator"] != b["simulator"]:
        notes.append("the simulator or the scoring changed between these runs: run the older planner again on today's code")
    notes += [f"{crashes} tables crashed in {r['label']} and count as 0" for r in (a, b)
              if (crashes := sum(s["crashes"] for s in r["summary"].values()))]
    notes += [f"{r['label']} was run with uncommitted changes" for r in (a, b) if r["code"].get("uncommitted_changes")]
    return notes


def compare(a: dict, b: dict) -> str:
    """Table by table over the tables both runs played. Only a change clear of luck gets a verdict."""
    lines = [f"{name}: {run['label']} ({run['code'].get('commit')}){_push_out_note(run)}" for name, run in (("A", a), ("B", b))]
    lines += [f"WARNING: {note}" for note in differences(a, b)]
    lines += ["", f"{'':30}{'tables':>7}{'A':>8}{'B':>8}{'change (95% range)':>26}  verdict"]
    rows = [{(r["game"], r["seed"]): r for r in run["results"]} for run in (a, b)]
    for game in POOL_GAMES:
        both = sorted(k for k in rows[0].keys() & rows[1].keys() if k[0] == game)
        for key, name in (("chance", "clears"), ("progress", "gets through")) if both else ():
            before, after = ([run[k][key] for k in both] for run in rows)
            lines.append(f"{POOL_GAMES[game][0] + ' ' + name:30}{len(both):>7}{statistics.fmean(before):>8.1%}"
                         f"{statistics.fmean(after):>8.1%}{_verdict(before, after)}")
        if both and game in PUSH_OUT_GAMES:
            before, after = ([0.0 if pushed_out(run[k]) else run[k]["chance"] for k in both] for run in rows)
            lines.append(f"{POOL_GAMES[game][0] + ' clears, no push out':30}{len(both):>7}{statistics.fmean(before):>8.1%}"
                         f"{statistics.fmean(after):>8.1%}{_verdict(before, after)}")
            used = [sum(pushed_out(run[k]) for k in both) for run in rows]
            lines.append(f"{POOL_GAMES[game][0] + ' push outs used':30}{len(both):>7}{used[0]:>8}{used[1]:>8}")
    return "\n".join(lines)


def _verdict(before: list[float], after: list[float]) -> str:
    change = [y - x for x, y in zip(before, after)]
    mean, half = statistics.fmean(change), _half_range(change)
    if half is None:
        return f"{100 * mean:>+26.1f}  too few tables to tell"
    span = f"{100 * mean:+.1f} ({100 * (mean - half):+.1f} to {100 * (mean + half):+.1f})"
    verdict = ("same on every table" if not any(change) else "better, more than luck" if mean > half else
               "worse, more than luck" if mean < -half else "no clear difference (within luck)")
    return f"{span:>26}  {verdict}"
