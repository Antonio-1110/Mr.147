"""The break repeatability study (pool.break_repeat)."""

import json
import random

from mr147.pool import break_repeat as br
from mr147.pool.layouts import nine_ball_rack
from mr147.pool.table import distance


def test_fixed_order_gives_the_same_rack_order_every_time():
    racks = [nine_ball_rack(random.Random(s), 0.0005, order=random.Random(br.RACK_ORDER_SEED)) for s in range(3)]
    for b in racks[0].positions:  # every ball within a millimetre of where it was last time
        for r in racks[1:]:
            assert distance(racks[0].positions[b], r.positions[b]) < 0.001
    assert racks[0].positions["2"] != racks[1].positions["2"]  # but the nudges differ


def test_spread_and_zone():
    assert br.spread_cm([(0.0, 0.0)] * 5) == 0.0
    assert abs(br.spread_cm([(0.0, 0.0), (0.1, 0.0), (0.2, 0.0)]) - 10.0) < 1e-9
    assert br.zone((-1.2, -0.5)) == 0 and br.zone((1.2, 0.5)) == 7


def test_identical_outcomes_score_as_fully_repeatable():
    o = br.Outcome(("3",), ("rt",), False, False, {"white": (0.0, 0.0), "2": (0.5, 0.2)}, 0)
    row = br.summarise([o] * 4)
    assert row["drop"] == 1 and row["same_pockets"] == 1 and row["same_zone"] == 1
    assert row["cue_spread_cm"] == 0 and row["ball_spread_cm"] == 0
    assert abs(br.repeat_score(row) - 1.0) < 1e-9


def test_quick_run_writes_rows(tmp_path):
    out = tmp_path / "r.json"
    br.main(["--trials", "2", "--conditions", "perfect", "--out", str(out)])
    rows = json.load(open(out))["rows"]
    assert len(rows) == 2 and all(0 <= r["score"] <= 1 for r in rows)


def test_snooker_quick_run_writes_rows(tmp_path):
    from mr147.snooker import break_repeat as sbr
    out = tmp_path / "s.json"
    sbr.main(["--trials", "2", "--conditions", "perfect", "--out", str(out)])
    rows = json.load(open(out))["rows"]
    assert len(rows) == 2 and all(0 <= r["score"] <= 1 and 0 <= r["useful"] <= 1 for r in rows)


def test_display_break_plays_the_same_break_every_time():
    from mr147.physics import PhysicsSimulator
    from mr147.pool.break_shot import DISPLAY_BREAK, BreakPlanner, BreakSettings
    from mr147.pool.table import POOL_TABLE
    planner = BreakPlanner(PhysicsSimulator(POOL_TABLE), "nine", BreakSettings(style="display"))
    a, b = planner.plan(random.Random(1)), planner.plan(random.Random(2))
    assert a == b and a.cue_ball[1] == DISPLAY_BREAK[0]


def test_display_break_drops_the_same_ball_when_every_ball_touches():
    from mr147.physics import PhysicsSimulator
    from mr147.pool.break_shot import DISPLAY_BREAK
    from mr147.pool.break_study import Candidate
    from mr147.pool.table import HEAD_STRING_X, POOL_TABLE
    physics = PhysicsSimulator(POOL_TABLE)
    y, aim, speed, height = DISPLAY_BREAK
    break_ = Candidate(HEAD_STRING_X - 0.03, y, aim, speed, height)
    outcomes = [br.play_one(physics, break_, br.CONDITIONS["touching"], seed) for seed in range(12)]
    assert sum(("5", "rt") in zip(o.potted, o.pockets) for o in outcomes) >= 10  # 99% in the study
