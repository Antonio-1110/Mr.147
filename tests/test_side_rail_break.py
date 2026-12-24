"""The fixed 9-ball breaks (BreakSettings.style="side_rail" and "nine_ball")."""

import random

from mr147.physics import PhysicsSimulator
from mr147.pool.break_shot import NINE_BALL_BREAKS, SIDE_RAIL_BREAKS, BreakPlanner, BreakSettings
from mr147.pool.layouts import nine_ball_rack
from mr147.pool.table import HEAD_STRING_X, POOL_TABLE


def test_side_rail_break_starts_beside_a_rail_behind_the_head_string():
    physics = PhysicsSimulator(POOL_TABLE)
    settings = BreakSettings(aim_for="drop", style="side_rail", racks=3, confirm_racks=3, confirm_top=2)
    plan = BreakPlanner(physics, "nine", settings).plan(random.Random(0))
    x, y = plan.cue_ball
    assert x < HEAD_STRING_X
    assert abs(y) >= min(b[0] for b in SIDE_RAIL_BREAKS)


def test_nine_ball_break_drops_a_ball_on_most_racks():
    physics = PhysicsSimulator(POOL_TABLE)
    planner = BreakPlanner(physics, "nine", BreakSettings(style="nine_ball"))
    y, offset, speed, height = NINE_BALL_BREAKS[0]
    cue = (planner.settings.cue_x, y)
    shot = planner._shot(cue, offset, speed, height)
    dropped = 0
    for seed in range(24):
        result = physics.simulate(nine_ball_rack(random.Random(seed)).with_ball_at("white", cue), shot)
        dropped += any(b != "white" for b in result.potted_ball_ids) and "white" not in result.potted_ball_ids
    assert dropped >= 12  # 71% in the study with a perfect arm


def test_mirrored_side_rail_break_is_a_mirror_image():
    physics = PhysicsSimulator(POOL_TABLE)
    planner = BreakPlanner(physics, "nine", BreakSettings(style="side_rail"))
    y, offset, speed, height = SIDE_RAIL_BREAKS[0]
    x = planner.settings.cue_x
    up, down = planner._shot((x, y), offset, speed, height), planner._shot((x, -y), -offset, speed, height)
    assert abs(up.direction_deg + down.direction_deg) < 1e-9 or abs(up.direction_deg + down.direction_deg - 360) < 1e-9
