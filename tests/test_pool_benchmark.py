"""The standard pool test: tables that never move, every game scored, honest comparisons."""

import hashlib

import pytest

from mr147.benchmark import pool_suite
from mr147.benchmark.cli import main as bench_main
from mr147.benchmark.pool_suite import PoolResult, compare, play_table, progress_of, scorecard, write_results
from mr147.benchmark.pool_tables import FILE, POOL_GAMES, SETS, TABLES_PER_SET, StartTable, start_tables
from mr147.benchmark.runner import load_results
from mr147.pool.clear_chance import ShotChance
from mr147.pool.table import BALL_DIAMETER, distance, is_behind_head_string, is_on_table
from mr147.table_memory import TableState

BALLS = {"nine": range(1, 10), "ten": range(1, 11), "chinese": range(1, 16)}
QUICK = dict(speeds=(1.0, 2.0), heights=(-0.4, 0.0, 0.4), pot_options_to_try=2, stress_test_replays=6,
             confirm_replays=8, banks_to_try=0, kicks_to_try=0, combinations_to_try=0, two_ahead_weight=0.0)


def test_the_tables_never_change():
    """Old scores depend on this file. If this fails, put the file back and add a new one instead."""
    text = FILE.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == "339540840d8e498d41e3fd7d1ca4f990db9d942d457ec444888ddf94fc8d2106"


@pytest.mark.parametrize("game", POOL_GAMES)
def test_every_fixed_table_is_a_fair_start(game):
    seeds = set()
    for which in SETS:
        starts = start_tables(game, which)
        assert len(starts) == TABLES_PER_SET
        assert start_tables(game, which, 20) == starts[:20]  # quick is part of full
        seeds |= {s.seed for s in starts}
        for s in starts:
            spots = s.table.positions
            assert "white" in spots and set(spots) - {"white"} <= {str(n) for n in BALLS[game]}
            assert str(max(BALLS[game]) if game != "chinese" else 8) in spots  # the ball that wins
            assert all(is_on_table(p, slack=0.01) for p in spots.values()), s.name
            assert all(distance(p, q) > 0.98 * BALL_DIAMETER for a, p in spots.items() for b, q in spots.items() if a < b)
            assert not s.scratched or is_behind_head_string(spots["white"])
    assert len(seeds) == 2 * TABLES_PER_SET  # nothing to practise on that is also in the test


LAST_BALLS = {
    "nine": {"8": (0.9, 0.3), "9": (0.3, -0.35)},
    "ten": {"9": (0.9, 0.3), "10": (0.3, -0.35)},
    "chinese": {"3": (1.1, 0.5), "8": (-1.1, 0.5)},
}


@pytest.mark.parametrize("scratched", [False, True])
@pytest.mark.parametrize("game", POOL_GAMES)
def test_a_game_is_played_to_its_end_and_the_same_every_time(game, scratched):
    start = StartTable(game, 1, scratched, TableState({"white": (-0.7, 0.0), **LAST_BALLS[game]}))
    first, again = (play_table(start, changes=QUICK, forgiving=False, replays=10) for _ in range(2))
    assert not first.ending.startswith("error"), first.ending
    assert 0 < first.chance <= 1 and len([s for s in first.shots if s["what"] != "push"]) == 2
    assert (first.chance, first.ending) == (again.chance, again.ending)


def test_progress_is_what_goes_down_before_the_first_failure():
    def shots(*chances, what="pot"):
        return [ShotChance(what, c, c) for c in chances]

    assert progress_of(shots(1.0, 1.0), won=True, balls=4) == 1.0  # an early 9 is a whole table
    assert progress_of(shots(1.0, 1.0), won=False, balls=4) == 0.5  # then stuck
    assert progress_of(shots(0.5, 0.5), won=True, balls=2) == pytest.approx(0.25 * 0.5 + 0.25)
    assert progress_of(shots(1.0, what="push") + shots(0.5), won=True, balls=2) == 0.5
    assert progress_of([], won=False, balls=9) == 0.0


def test_a_crash_counts_as_zero_and_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr("mr147.pool.robot.PoolRobot.run_from", lambda *a, **k: 1 / 0)
    crashed = play_table(start_tables("nine", count=1)[0])
    assert crashed.chance == 0 and crashed.ending.startswith("error: ZeroDivisionError")
    data = _write(tmp_path / "a.json", [crashed])
    assert "1 tables crashed" in scorecard(data) and "1 tables crashed" in compare(data, data)


def _results(chances, game="nine"):
    return [PoolResult(game, 9000 + i, c, c, "won", 1.0, [dict(what="pot", chance=c, expected=c, thinking=1.0)])
            for i, c in enumerate(chances)]


def _write(path, results, **changes):
    about = dict(suite="quick", which="test", arm="today", changes=None, forgiving=None, wall_seconds=1.0, workers=1,
                 label=path.stem)
    return write_results(path, results, **{**about, **changes})


def test_compare_pairs_the_tables_and_only_calls_clear_changes(tmp_path):
    low = [0.1, 0.5, 0.9, 0.4, 0.6, 0.2]
    a = _write(tmp_path / "a.json", _results(low) + _results(low, "ten") + _results(low, "chinese"))
    b = _write(tmp_path / "b.json", _results([c + d for c, d in zip(low, (0.1, 0.09, 0.1, 0.11, 0.1, 0.1))])
               + _results([c + d for c, d in zip(low, (0.3, -0.3, 0.1, -0.1, 0.1, 0.0))], "ten")
               + _results(low, "chinese"))
    nine, ten, chinese = (next(line for line in compare(a, b).splitlines() if line.startswith(f"{game} clears"))
                          for game in ("9-ball", "10-ball", "Chinese 8-ball"))
    assert nine.startswith("9-ball") and "+10.0" in nine and nine.endswith("better, more than luck")
    assert ten.startswith("10-ball") and ten.endswith("within luck)")
    assert chinese.startswith("Chinese 8-ball") and chinese.endswith("same on every table")
    assert any(line.startswith("9-ball clears") and line.endswith("worse, more than luck")
               for line in compare(b, a).splitlines())


@pytest.mark.parametrize("game", ["nine", "ten"])
def test_push_outs_can_be_switched_off(game):
    # The ball on is shut in behind the others, so the robot would push out.
    low, last = ("8", "9") if game == "nine" else ("9", "10")
    start = StartTable(game, 1, False, TableState({"white": (-0.9, 0.0), low: (0.3, 0.0), last: (-0.8, 0.0)}))
    options = dict(changes={**QUICK, "multi_cushion_shots_to_try": 0}, forgiving=False, replays=10)
    assert play_table(start, **options).shots[0]["what"] == "push"
    assert all(s["what"] != "push" for s in play_table(start, push_out=False, **options).shots)


def test_a_run_without_push_outs_says_so(tmp_path):
    off = _write(tmp_path / "off.json", _results([0.5, 0.5]), push_out=False)
    usual = _write(tmp_path / "usual.json", _results([0.5, 0.5]))
    assert "push outs switched off" in scorecard(off) and "switched off" not in scorecard(usual)
    del usual["push_out"]  # saved before the option existed
    first, second = compare(usual, off).splitlines()[:2]
    assert "switched off" not in first and "switched off" in second


def test_push_outs_are_counted_and_scored_apart(tmp_path):
    plain = _write(tmp_path / "plain.json", _results([0.8, 0.6, 0.4, 0.2]) + _results([0.1, 0.1], "chinese"))
    results = _results([0.8, 0.6, 0.4, 0.2]) + _results([0.1, 0.1], "chinese")
    for r in results[:2]:
        r.shots.insert(0, dict(what="push", chance=1.0, expected=1.0, thinking=1.0))
    pushed = _write(tmp_path / "pushed.json", results)
    assert pushed["summary"]["nine"]["push_outs"] == pytest.approx(
        {"tables": 2, "clears_with": 0.7, "clears_without": 0.3, "clears_no_push": 0.15})
    assert plain["summary"]["nine"]["push_outs"]["clears_with"] is None
    del pushed["summary"]["nine"]["push_outs"]  # a file saved before push outs were reported
    nine, chinese = scorecard(pushed).split("push outs", 1)[1].splitlines()[1:3]
    assert nine.split() == ["9-ball", "2", "of", "4", "70.0%", "30.0%", "15.0%"]
    assert chinese.endswith("not allowed")
    text = compare(plain, pushed)
    assert ["9-ball", "push", "outs", "used", "4", "0", "2"] in [line.split() for line in text.splitlines()]
    assert "Chinese 8-ball push" not in text
    row = scorecard(plain).split("push outs", 1)[1].splitlines()[1]
    assert row.split() == ["9-ball", "0", "of", "4", "-", "50.0%", "50.0%"]  # none to average: a dash


def test_compare_warns_when_more_than_the_planner_changed(tmp_path, monkeypatch):
    a = _write(tmp_path / "a.json", _results([0.5, 0.6]))
    monkeypatch.setattr(pool_suite, "simulator_fingerprint", lambda: "another")
    text = compare(a, _write(tmp_path / "b.json", _results([0.5, 0.6]), arm="tough"))
    assert "arm differs: today vs tough" in text and "the simulator or the scoring changed" in text


def test_command_line_reads_pool_files(tmp_path, capsys):
    path = tmp_path / "a.json"
    _write(path, _results([0.5, 0.7]))
    assert load_results(path)["results"][1]["chance"] == 0.7
    bench_main(["show", str(path)])
    assert "60.0%" in capsys.readouterr().out
    bench_main(["compare", str(path), str(path)])
    assert "same on every table" in capsys.readouterr().out
