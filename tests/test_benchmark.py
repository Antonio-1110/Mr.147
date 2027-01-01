"""The planner benchmark itself: fixed tables, honest scoring, fair comparisons."""

import json
from dataclasses import replace

import pytest

from mr147.benchmark import compare as compare_mod
from mr147.benchmark.cli import main as bench_main
from mr147.benchmark.metrics import format_summary, group_metrics, summarise
from mr147.benchmark.runner import (
    FrameResult,
    ShotRecord,
    frames_from,
    jobs_for,
    load_results,
    play_frame,
    write_results,
)
from mr147.benchmark.suite import ERROR_LEVELS, KINDS, SUITES, Position, build_table, planner_settings
from mr147.physics import PhysicsSimulator
from mr147.snooker.balls import Colour


@pytest.fixture(scope="module")
def physics():
    return PhysicsSimulator()


def shot(potted=True, kind="pot", cushions=0, error=10.0, seconds=1.0, chance=0.9):
    return ShotRecord(1, "red", kind, cushions, chance, 0.5, potted, error if potted else None, seconds)


def frame(position="open6-0", level="realistic", score=8, best=75, ending="missed", shots=None):
    kind, seed = position.rsplit("-", 1)
    return FrameResult(position, kind, int(seed), level, score, best, ending == "cleared", ending, 5.0,
                       shots if shots is not None else [shot(), shot(potted=False)])


# ---- the tables ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["open15", "open6", "colours"])
def test_same_position_gives_the_same_table(kind, physics):
    p = Position(kind, 3)
    assert build_table(p, physics).positions == build_table(p, physics).positions
    assert build_table(p, physics).positions != build_table(Position(kind, 4), physics).positions


def test_each_kind_has_the_reds_it_promises(physics):
    reds = {k: len(build_table(Position(k, 0), physics).ball_ids(Colour.RED)) for k in KINDS}
    assert reds["open15"] == 15 and reds["open6"] == 6 and reds["colours"] == 0 and reds["break_off6"] == 6
    assert reds["break_off"] >= 12  # a break-off may pot a few


def test_thinned_break_off_keeps_the_break_off_positions(physics):
    full = build_table(Position("break_off", 1), physics)
    thinned = build_table(Position("break_off6", 1), physics)
    assert all(full.positions[b] == p for b, p in thinned.positions.items())
    assert thinned.positions == build_table(Position("break_off6", 1), physics).positions


def test_suites_cover_every_kind_and_quick_is_smaller():
    for spec in SUITES.values():
        assert {p.kind for p in spec["positions"]} == set(KINDS)
        assert set(spec["levels"]) <= set(ERROR_LEVELS)
    assert len(jobs_for("quick")) < len(jobs_for("full"))


def test_the_planner_is_told_the_level_of_error():
    perfect, rough = ERROR_LEVELS["perfect"], ERROR_LEVELS["rough"]
    assert perfect.cue_arm is None
    assert planner_settings("default", perfect, 0).uncertainty.camera_error_m == 0
    s = planner_settings("default", rough, 5)
    assert s.uncertainty.cue_arm.direction_deg == rough.aim_deg and s.random_seed == 5
    with pytest.raises(ValueError):
        planner_settings("nonsense", rough, 0)


# ---- playing a frame ----------------------------------------------------------------------


def test_perfect_hardware_clears_the_colours_and_records_every_shot(physics):
    f = play_frame(Position("colours", 0), "perfect", "tiny", physics=physics)
    assert f.cleared and f.ending == "cleared" and f.score == f.best_possible == 27
    assert [s.ball_on for s in f.shots] == ["yellow", "green", "brown", "blue", "pink", "black"]
    assert all(s.potted and s.position_error_mm is not None and s.plan_seconds > 0 for s in f.shots)


def test_a_frame_is_repeatable(physics):
    a = play_frame(Position("open6", 2), "realistic", "tiny", max_shots=6, physics=physics)
    b = play_frame(Position("open6", 2), "realistic", "tiny", max_shots=6, physics=physics)
    strip = lambda f: [replace(s, plan_seconds=0) for s in f.shots]  # noqa: E731
    assert (a.score, a.ending, strip(a)) == (b.score, b.ending, strip(b))


def test_max_shots_ends_the_frame(physics):
    f = play_frame(Position("colours", 0), "perfect", "tiny", max_shots=2, physics=physics)
    assert f.ending == "max shots" and len(f.shots) == 2 and f.score == 5


class _FollowIntoTheCorner:
    """Always plays the same hard follow shot: the red, then the cue ball, into the corner pocket."""

    def plan_for(self, *args, **kwargs):
        from mr147.interfaces.cue_arm import Shot
        from mr147.shot_planner.shot_planner import PlannedShot
        from mr147.table_memory import TableState

        return PlannedShot(Shot(45.0, 3.0, height=0.7), "red_01", 0, 0.9, 0.5, 0.5, (0.0, 0.0), (), TableState({}))


def test_cue_ball_in_off_is_a_miss_not_a_crash(physics):
    from mr147.table_memory import TableState

    table = TableState({"white": (1.40, 0.50), "red_01": (1.60, 0.70), "black": (1.46, 0.0)})
    result = physics.simulate(table, _FollowIntoTheCorner().plan_for().shot)
    assert "white" in result.potted_ball_ids, "the test shot should go in off"
    f = play_frame(Position("open6", 0), "perfect", start_table=table, planner=_FollowIntoTheCorner(),
                   physics=physics)
    assert f.ending == "cue ball potted" and f.score == 0
    assert len(f.shots) == 1 and not f.shots[0].potted


def test_a_crash_is_an_ending_not_an_exception(physics):
    f = play_frame(Position("no-such-kind", 0), "perfect", "tiny", physics=physics)
    assert f.ending.startswith("error") and f.score == 0


# ---- metrics ------------------------------------------------------------------------------


def test_metrics_count_pots_fallbacks_and_position_error():
    frames = [
        frame(score=8, shots=[shot(error=10), shot(error=30), shot(potted=False)]),
        frame("colours-0", score=27, best=27, ending="cleared",
              shots=[shot(kind="bank", cushions=2, error=50), shot(kind="kick", cushions=1, potted=False)]),
    ]
    m = group_metrics(frames)
    assert m["frames"] == 2 and m["clearance_rate"] == 0.5
    assert m["mean_break"] == 17.5 and m["max_break"] == 27
    assert m["share_of_max"] == pytest.approx((8 / 75 + 1) / 2, abs=1e-3)
    assert m["pot_rate"] == 0.6
    assert m["position_error_mm"] == 30.0
    assert m["fallback_share"] == 0.4 and m["fallback_pot_rate"] == 0.5
    assert m["shot_kinds"] == {"pot": 3, "bank-2c": 1, "kick-1c": 1}
    assert m["endings"] == {"missed": 1, "cleared": 1}


def test_summary_groups_by_level_and_kind():
    s = summarise([frame(level="perfect"), frame(level="rough"), frame("colours-1", level="rough")])
    assert set(s["by_level"]) == {"perfect", "rough"}
    assert s["by_level"]["rough"]["frames"] == 2
    assert "rough/colours" in s["by_level_and_kind"]
    assert "clearance rate" in format_summary(s)


def test_results_file_round_trip(tmp_path):
    frames = [frame(), frame("colours-0", score=27, best=27, ending="cleared")]
    path = tmp_path / "r.json"
    write_results(path, frames, suite="quick", preset="tiny", max_shots=40, wall_seconds=12.0, workers=1, label="x")
    data = load_results(path)
    assert data["label"] == "x" and data["summary"]["overall"]["frames"] == 2
    assert frames_from(data) == frames
    data["results_version"] = 999
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_results(path)


# ---- comparing ----------------------------------------------------------------------------


def _run_data(tmp_path, name, scores, label, preset="tiny"):
    frames = [frame(f"open6-{i}", score=s, ending="cleared" if s == 75 else "missed") for i, s in enumerate(scores)]
    path = tmp_path / f"{name}.json"
    write_results(path, frames, suite="quick", preset=preset, max_shots=40, wall_seconds=1, workers=1, label=label)
    return load_results(path)


def test_compare_calls_a_consistent_gain_better(tmp_path):
    a = _run_data(tmp_path, "a", [8, 16, 24, 1, 9, 17, 30, 12, 5, 20], "before")
    b = _run_data(tmp_path, "b", [16, 24, 32, 9, 17, 25, 38, 20, 13, 75], "after")
    p = compare_mod.paired(a, b)
    assert p["better"] == 10 and p["worse"] == 0 and p["newly_cleared"] == 1
    assert p["share_of_max_change"]["verdict"].startswith("better")
    report = compare_mod.compare(a, b)
    assert "verdict: better" in report and "mean break" in report


def test_compare_calls_a_mixed_change_luck(tmp_path):
    a = _run_data(tmp_path, "a", [8, 16, 24, 1, 9, 17, 30, 12], "before")
    b = _run_data(tmp_path, "b", [16, 8, 24, 9, 1, 17, 22, 20], "after")
    assert compare_mod.paired(a, b)["share_of_max_change"]["verdict"].startswith("no clear")


def test_compare_warns_when_the_runs_differ_in_setup(tmp_path):
    a = _run_data(tmp_path, "a", [8, 16], "before", preset="tiny")
    b = _run_data(tmp_path, "b", [8, 16], "after", preset="quick")
    assert any("planner_preset" in n for n in compare_mod.setup_differences(a, b))
    assert "WARNING" in compare_mod.compare(a, b)


def test_cli_run_and_compare(tmp_path, capsys):
    out = tmp_path / "run.json"
    bench_main(["run", "--suite", "quick", "--kinds", "colours", "--levels", "perfect", "--planner", "tiny",
                "--workers", "1", "--out", str(out), "--label", "cli"])
    data = load_results(out)
    assert data["summary"]["overall"]["frames"] == 2 and data["label"] == "cli"
    bench_main(["compare", str(out), str(out)])
    assert "verdict: no clear difference" in capsys.readouterr().out


def test_branch_names_make_safe_file_names():
    from mr147.benchmark.branches import safe_name

    assert safe_name("origin/claude/snooker-escapes") == "origin-claude-snooker-escapes"
    assert safe_name("main") == "main" and safe_name("///") == "ref"
