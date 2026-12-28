"""The break that sends the 1 into the middle pocket (BreakSettings.style="middle_pocket")."""

import math
import random

import pytest

from mr147.physics import PhysicsSimulator
from mr147.pool.break_shot import MIDDLE_POCKET_BREAKS, TEMPLATE_GAP, BreakPlanner, BreakSettings
from mr147.pool.break_study import Candidate, play_one
from mr147.pool.layouts import HEAD_BALL_WITH_NINE_ON_SPOT, nine_ball_rack
from mr147.pool.robot import PoolRobot
from mr147.pool.simulated_table import SimulatedPoolTable
from mr147.pool.table import FOOT_SPOT, HEAD_STRING_X, POOL_TABLE, distance
from mr147.shot_planner import ShotPlanner
from mr147.shot_planner.uncertainty import CueArmError

SETTINGS = BreakSettings(aim_for="drop", style="middle_pocket", nine_on_spot=True, rack_gap=TEMPLATE_GAP,
                         racks=3, confirm_racks=3, confirm_top=2)


def test_rack_with_the_9_on_the_foot_spot():
    usual, moved = (nine_ball_rack(random.Random(4), TEMPLATE_GAP, nine_on_spot=on).positions for on in (False, True))
    assert distance(usual["1"], FOOT_SPOT) < 0.0001
    assert distance(moved["9"], FOOT_SPOT) < 0.0001
    assert distance(moved["1"], HEAD_BALL_WITH_NINE_ON_SPOT) < 0.0001


def test_the_1_goes_in_the_middle_pocket_on_most_tight_racks():
    physics = PhysicsSimulator(POOL_TABLE)
    y, hit, speed, height = MIDDLE_POCKET_BREAKS[0]
    arm = CueArmError(0.03, 0.02, 0.01)
    for side in (1, -1):  # from either side of the table
        cand = Candidate(HEAD_STRING_X - 0.03, side * y, side * hit, speed, height, nine_on_spot=True)
        trials = [play_one(physics, cand, seed, TEMPLATE_GAP, arm, 0.002, sight_error=0.0003) for seed in range(30)]
        assert sum(t.one_in_middle for t in trials) >= 20  # 84% in the study
        assert sum(t.legal_pot for t in trials) >= 22  # 89%
        other_side = "lc" if side > 0 else "rc"
        assert all(dict(zip(t.potted, t.pockets))["1"] == other_side for t in trials if t.one_in_middle)


def test_the_planner_aims_at_the_1_where_it_is_racked():
    physics = PhysicsSimulator(POOL_TABLE)
    plan = BreakPlanner(physics, "nine", SETTINGS).plan(random.Random(0))
    assert plan.cue_ball[0] < HEAD_STRING_X and abs(plan.cue_ball[1]) == MIDDLE_POCKET_BREAKS[0][0]
    rack = nine_ball_rack(random.Random(1), TEMPLATE_GAP, nine_on_spot=True)
    assert physics.simulate(rack.with_ball_at("white", plan.cue_ball), plan.shot).first_ball_hit == "1"


def test_other_games_cannot_rack_the_9_on_the_spot():
    with pytest.raises(ValueError):
        BreakPlanner(PhysicsSimulator(POOL_TABLE), "ten", SETTINGS)


def test_aiming_again_keeps_the_same_hit_on_the_1():
    planner = BreakPlanner(PhysicsSimulator(POOL_TABLE), "nine", SETTINGS)
    plan = planner.plan(random.Random(0))
    x, y = plan.cue_ball
    head = planner.head_ball
    assert planner.aim_again(plan, plan.cue_ball, head).shot.direction_deg == pytest.approx(plan.shot.direction_deg)
    moved = planner.aim_again(plan, (x + 0.003, y - 0.002), head)

    def passes_by(p):  # how far to the side of the 1's centre the cue ball is aimed
        a = math.radians(p.shot.direction_deg)
        return (head[0] - p.cue_ball[0]) * math.sin(a) - (head[1] - p.cue_ball[1]) * math.cos(a)

    assert moved.shot.direction_deg != plan.shot.direction_deg
    assert passes_by(moved) == pytest.approx(passes_by(plan), abs=1e-4)


def test_the_robot_re_aims_at_a_badly_placed_cue_ball():
    physics = PhysicsSimulator(POOL_TABLE)
    table = SimulatedPoolTable(nine_ball_rack(random.Random(1), TEMPLATE_GAP, nine_on_spot=True), physics,
                               cue_arm_error=None, camera_error_m=0.0, break_place_error_m=0.004)
    breaks = BreakPlanner(physics, "nine", SETTINGS)
    plan = breaks.plan(random.Random(0))
    robot = PoolRobot(table, table, table, ShotPlanner(physics), "nine", breaks, re_aim_break=True)
    robot._look(first=True)
    table.place_ball("white", plan.cue_ball)
    lies_at = table.true_table.positions["white"]
    assert lies_at != plan.cue_ball
    again = robot._re_aim(plan)
    assert again.cue_ball == lies_at
    assert again.shot.direction_deg != plan.shot.direction_deg
