"""Chinese 8-ball rules and what the planner is told about them."""

import random

from mr147.physics import PhysicsSimulator, ShotResult
from mr147.pool.balls import Group
from mr147.pool.break_shot import BreakPlanner, BreakSettings
from mr147.pool.chinese_eight_ball import MIN_BREAK_Y, ChineseEightBallGame, break_points
from mr147.pool.eight_ball import EightBallGame
from mr147.pool.layouts import eight_ball_rack
from mr147.pool.shot import ShotOutcome
from mr147.pool.shot_goals import eight_ball_goal
from mr147.pool.table import CHINESE_TABLE, HEAD_STRING_X
from mr147.shot_planner import CueArmError, PlannerSettings, ShotPlanner, Uncertainty
from mr147.table_memory.table_state import TableState


def _after_break(**kwargs) -> ChineseEightBallGame:
    game = ChineseEightBallGame()
    game.play(ShotOutcome(first_ball_hit=1, potted=(3,), **kwargs))
    return game


def test_break_needs_four_points():
    assert _after_break(break_points=4).shooter == 0
    illegal = _after_break(break_points=3)  # a ball dropped, still illegal
    assert illegal.shooter == 1 and "illegal break" in illegal.last_foul
    assert _after_break().last_foul is None  # not measured: not judged


def test_a_ball_that_crosses_and_drops_scores_twice():
    back, stays = HEAD_STRING_X - 0.1, HEAD_STRING_X + 0.1
    result = ShotResult(TableState({}), ("4", "white"), "1", 0.0, (), lowest_x={"4": back, "5": back, "6": stays})
    assert break_points(result) == 3


def test_simulator_reports_how_far_back_a_ball_came():
    # The 1 is sent straight at the head cushion and comes back.
    result = PhysicsSimulator(CHINESE_TABLE).simulate(TableState({"white": (0.5, 0.2), "1": (0.0, 0.2)}), _shot(180.0, 3.0))
    assert result.lowest_x["1"] < -1.2 < result.final_table.positions["1"][0]


def _shot(direction, speed):
    from mr147.interfaces.cue_arm import Shot

    return Shot(direction, speed)


def test_first_ball_hit_decides_the_group():
    game = _after_break(break_points=5)
    game.play(ShotOutcome(first_ball_hit=2, potted=(9, 2)))  # 9 drops first, but the 2 was hit first
    assert game.groups[0] is Group.SOLIDS and game.shooter == 0

    other = _after_break(break_points=5)
    other.play(ShotOutcome(first_ball_hit=2, potted=(9,), cushion_after_contact=True))
    assert other.table_is_open and other.shooter == 1

    american = EightBallGame()
    american.play(ShotOutcome(first_ball_hit=1, potted=(3,)))
    american.play(ShotOutcome(first_ball_hit=2, potted=(9,)))
    assert american.groups[0] is Group.STRIPES and american.shooter == 0


def test_the_eight_needs_no_call():
    game = ChineseEightBallGame(on_table={8, 9}, is_break=False, groups={0: Group.SOLIDS, 1: Group.STRIPES})
    game.play(ShotOutcome(first_ball_hit=8, potted=(8,), pockets={8: 2}, called_pocket=4))
    assert game.winner == 0


def test_goal_only_wants_our_own_balls():
    game = ChineseEightBallGame(on_table={1, 2, 8, 9, 10}, is_break=False, groups={0: Group.SOLIDS, 1: Group.STRIPES})
    table = TableState({"white": (0, 0), "1": (0.3, 0), "2": (0.5, 0.2), "8": (0.6, 0), "9": (-0.5, 0), "10": (-0.6, 0.3)})
    goal = eight_ball_goal(game)
    assert goal.targets == {"1", "2"}
    assert set(goal.balls_to_clear(table)) == {"1", "2", "8"}
    assert set(goal.combination_onto(table)) == {"1", "2"}


def test_chinese_break_starts_where_the_rules_allow_and_is_usually_legal():
    planner = BreakPlanner(PhysicsSimulator(CHINESE_TABLE), "chinese", BreakSettings(style="second_ball", racks=10))
    plan = planner.plan(random.Random(1))
    x, y = plan.cue_ball
    assert x < HEAD_STRING_X and MIN_BREAK_Y <= abs(y)
    legal = 0
    for seed in range(10):
        rack = eight_ball_rack(random.Random(seed)).with_ball_at("white", plan.cue_ball)
        legal += break_points(planner.physics.simulate(rack, plan.shot)) >= 4
    assert legal >= 8  # 93% in the study


def test_perfect_arm_plays_the_last_shots_out_so_the_eight_is_not_left_blocked():
    """Rack 305: 5, 4, then the 8 with a stripe beside it. Looking two ahead (5 then 4) was
    fine at 96%, but the shot it picked on the 4 left no pot on the 8."""
    table = TableState({
        "white": (-0.8001, 0.3802), "4": (-1.2418, 0.5778), "5": (1.1776, -0.5831), "8": (1.2405, 0.1678),
        "9": (-1.042, 0.3116), "10": (1.1972, -0.0422), "11": (-0.2404, -0.0319), "12": (-0.7061, -0.0185),
        "13": (-1.215, -0.5904), "14": (-1.2264, -0.017), "15": (-0.2287, 0.5887)})
    game = ChineseEightBallGame(on_table={int(b) for b in table.positions if b != "white"}, is_break=False,
                                groups={0: Group.SOLIDS, 1: Group.STRIPES})
    physics = PhysicsSimulator(CHINESE_TABLE)
    uncertainty = Uncertainty(cue_arm=CueArmError(0.03, 0.02, 0.01), camera_error_m=0.0005)
    planner = ShotPlanner(physics, PlannerSettings(uncertainty=uncertainty, random_seed=305, trust_simulation=True))
    goal = eight_ball_goal(game)
    assert goal.shots_left == 3
    for _ in range(3):
        plan = planner.plan_for(table, goal)
        assert plan is not None
        result = physics.simulate(table, plan.shot)
        table, goal = result.final_table, goal.next_goal(result, result.final_table)
    assert goal is None and "8" not in table.positions


def test_planner_keeps_to_a_finish_it_has_played_out():
    table = TableState({"white": (-0.3, 0.1), "1": (0.4, 0.2), "2": (-0.6, -0.3), "8": (0.7, -0.3), "9": (0.0, 0.45)})
    game = ChineseEightBallGame(on_table={1, 2, 8, 9}, is_break=False, groups={0: Group.SOLIDS, 1: Group.STRIPES})
    physics = PhysicsSimulator(CHINESE_TABLE)
    planner = ShotPlanner(physics, PlannerSettings(
        uncertainty=Uncertainty(cue_arm=CueArmError(0.03, 0.02, 0.01), camera_error_m=0.0005), trust_simulation=True))
    goal = eight_ball_goal(game)
    first = planner.plan_for(table, goal)
    assert planner.leads_to_finish(table, first)
    result = physics.simulate(table, first.shot)
    after = result.final_table
    assert planner.plan_for(after, goal.next_goal(result, after)) is planner._known_plan(after)
    moved = after.with_ball_at("8", (0.6, -0.3))  # not the table it expected: plan afresh
    assert planner._known_plan(moved) is None
