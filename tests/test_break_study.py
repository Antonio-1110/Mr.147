"""Small checks of the break study before any big run."""

import json

from mr147.pool import break_study
from mr147.pool.table import FOOT_SPOT, HEAD_STRING_X


def test_full_aim_points_at_the_one_ball():
    c = break_study.Candidate(HEAD_STRING_X - 0.03, 0.0, 0.0, 9.0, 0.0)
    assert abs(c.shot().direction_deg) < 1e-9
    assert FOOT_SPOT[1] == 0.0


def test_aim_offset_turns_the_shot_towards_that_side():
    full = break_study.Candidate(HEAD_STRING_X, 0.3, 0.0, 9.0, 0.0).shot().direction_deg
    plus = break_study.Candidate(HEAD_STRING_X, 0.3, 0.5, 9.0, 0.0).shot().direction_deg
    assert plus > full  # + aim = towards +y = larger angle


def test_pocket_labels_match_the_simulator(physics_pool=None):
    from mr147.physics import PhysicsSimulator
    from mr147.pool.table import POOL_TABLE

    p = PhysicsSimulator(POOL_TABLE)
    for name, (x, y) in zip(p.pocket_names, p.pockets):
        label = break_study.POCKET_LABELS[name]
        assert ("head" in label) == (x < -1.0) and ("foot" in label) == (x > 1.0)
        assert ("+y" in label) == (y > 0)


def test_tiny_run_writes_rates_between_0_and_1(tmp_path):
    out = tmp_path / "s.json"
    break_study.main(["--racks", "2", "--out", str(out)])
    rows = json.loads(out.read_text())["rows"]
    assert len(rows) == 4
    for r in rows:
        assert r["trials"] == 2
        for k in ("pot", "pot_and_shot", "scratch", "nine"):
            assert 0.0 <= r[k] <= 1.0
        assert r["pot_and_shot"] <= r["pot"]


def test_snooker_red_index_matches_the_rack():
    import random

    from mr147.snooker import break_study as sb
    from mr147.snooker.layouts import full_rack

    rack = full_rack(random.Random(0), cue_ball=(-1.1, 0.0))
    apex = rack.positions["red_00" if "red_00" in rack.positions else sb.make_red_id(0)]
    corner = rack.positions[sb.make_red_id(sb.RED_INDEX[sb.TARGETS["back corner"]])]
    assert corner[0] > apex[0] and corner[1] > 0.1  # back row, +y end


def test_snooker_tiny_run(tmp_path):
    from mr147.snooker import break_study as sb

    out = tmp_path / "s.json"
    sb.main(["--racks", "2", "--out", str(out)])
    rows = json.loads(out.read_text())["rows"]
    assert len(rows) == 2
    for r in rows:
        assert 0.0 <= r["pot_and_shot"] <= r["pot"] <= 1.0
