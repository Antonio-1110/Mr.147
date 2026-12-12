"""American and Chinese pool tables: same size, different pockets."""

import math

import pytest

from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator
from mr147.pool.table import AMERICAN_TABLE, CHINESE_TABLE, TABLES
from mr147.shot_planner.pot_geometry import direction_deg, pocket_mouth
from mr147.table_memory.table_state import TableState


@pytest.fixture(scope="module", params=sorted(TABLES))
def physics(request):
    return PhysicsSimulator(TABLES[request.param])


def test_chinese_table_is_the_same_size_with_tighter_rounded_pockets():
    assert (CHINESE_TABLE.length, CHINESE_TABLE.width) == (AMERICAN_TABLE.length, AMERICAN_TABLE.width)
    assert CHINESE_TABLE.ball_diameter == AMERICAN_TABLE.ball_diameter
    assert CHINESE_TABLE.corner_pocket_opening < AMERICAN_TABLE.corner_pocket_opening - 0.02
    assert CHINESE_TABLE.middle_pocket_opening < AMERICAN_TABLE.middle_pocket_opening - 0.02
    assert (AMERICAN_TABLE.jaws, CHINESE_TABLE.jaws) == ("angled", "rounded")


def test_cushion_outline_goes_once_round_the_table(physics):
    t = physics.table
    outline = physics.cushion_outline()
    assert len(outline) > 18
    for x, y in outline:  # inside the rail, never far into it
        assert abs(x) <= t.length / 2 + 0.08 and abs(y) <= t.width / 2 + 0.08
    # Joined in the right order, it encloses the cloth plus a little for the pocket mouths
    # (a wrong join would cut across the table and lose area).
    area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(outline, outline[1:] + outline[:1]))) / 2
    assert t.length * t.width < area < t.length * t.width + 0.06
    # The straight cushions are on the cushion lines.
    assert any(abs(y + t.width / 2) < 1e-6 and abs(x) < 0.2 for x, y in outline)
    assert any(abs(x - t.length / 2) < 1e-6 and abs(y) < 0.6 for x, y in outline)


def _pot(physics, middle: bool, off_straight_deg: float) -> bool:
    """Roll the 1 into the bottom middle (or bottom-left corner) pocket, coming in this far off straight."""
    t, a = physics.table, math.radians(off_straight_deg)
    if middle:
        mouth = (0.0, -t.width / 2)
        ball = (0.4 * math.sin(a), -t.width / 2 + 0.4 * math.cos(a))
    else:
        mouth = pocket_mouth((-t.length / 2, -t.width / 2), t)
        ball = (mouth[0] + 0.4 * math.cos(math.radians(45) + a), mouth[1] + 0.4 * math.sin(math.radians(45) + a))
    d = direction_deg(ball, mouth)
    cue = (ball[0] - 0.3 * math.cos(math.radians(d)), ball[1] - 0.3 * math.sin(math.radians(d)))
    result = physics.simulate(TableState({"white": cue, "1": ball}), Shot(direction_deg=d, speed=1.5))
    return "1" in result.potted_ball_ids


@pytest.mark.parametrize("middle", [False, True])
def test_straight_in_pots_drop_on_both_tables(physics, middle):
    assert _pot(physics, middle, 0) and _pot(physics, middle, 15)


def test_chinese_middle_pockets_turn_away_balls_the_american_ones_take():
    assert _pot(PhysicsSimulator(AMERICAN_TABLE), middle=True, off_straight_deg=40)
    assert not _pot(PhysicsSimulator(CHINESE_TABLE), middle=True, off_straight_deg=40)


def test_replay_page_gets_the_cushions_and_pocket_holes():
    from mr147.pool.replay import Timeline

    data = Timeline(PhysicsSimulator(CHINESE_TABLE)).to_json("")
    assert data["table"]["name"] == "chinese"
    assert len(data["table"]["pocket_r"]) == 6 and len(data["table"]["cushions"]) > 18


def test_custom_table_takes_your_own_pocket_sizes():
    from mr147.physics import PhysicsSimulator
    from mr147.pool.table import CHINESE_TABLE, custom_table

    table = custom_table("chinese", corner_mm=88, middle_mm=95)
    assert table.corner_pocket_opening == 0.088 and table.middle_pocket_opening == 0.095
    assert table.jaws == CHINESE_TABLE.jaws and table.length == CHINESE_TABLE.length
    assert custom_table("chinese") is CHINESE_TABLE
    PhysicsSimulator(table)  # the simulator builds it
    with pytest.raises(ValueError):
        custom_table("chinese", corner_mm=0.088)  # metres by mistake
