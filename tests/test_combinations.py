"""Combination shots: hit the ball on into another ball and pot that one (9-ball)."""

import pytest

from mr147.physics import PhysicsSimulator
from mr147.pool import NineBallGame
from mr147.pool.shot_goals import nine_ball_goal, outcome_of
from mr147.pool.table import POOL_TABLE
from mr147.shot_planner import PlannerSettings, ShotPlanner
from mr147.shot_planner.pot_geometry import all_combination_options, combination_option
from mr147.table_memory import TableState

QUICK = PlannerSettings(speeds=(1.0, 1.6), heights=(-0.3, 0.0, 0.3), stress_test_replays=8, confirm_replays=8)

# The 9 sits 0.48 m from the top-right corner pocket, the 1 just behind it on the same line,
# and the cue ball further back on that line: a dead-straight 1-9 combination.
DIRECTION = (0.834, 0.552)


def _along(start, metres):
    return (start[0] + metres * DIRECTION[0], start[1] + metres * DIRECTION[1])


NINE = (0.9, 0.4)
ONE = _along(NINE, -0.2)
CUE = _along(NINE, -0.8)
LINED_UP = TableState({"white": CUE, "1": ONE, "9": NINE})


@pytest.fixture(scope="module")
def pool_physics():
    return PhysicsSimulator(POOL_TABLE)


def test_a_straight_combination_is_found(pool_physics):
    top_right = max(range(6), key=lambda i: pool_physics.pockets[i][0] + pool_physics.pockets[i][1])
    option = combination_option(LINED_UP, "1", "9", top_right, pool_physics.pockets[top_right], POOL_TABLE)
    assert option is not None
    assert option.target == "1" and option.potted_ball == "9"
    assert option.cut_angle_deg < 2


def test_no_combination_when_the_second_ball_is_blocked(pool_physics):
    blocked = LINED_UP.with_ball_at("5", _along(NINE, 0.25))  # sits between the 9 and the pocket
    options = all_combination_options(blocked, ["1"], ["9"], pool_physics.pockets, POOL_TABLE)
    top_right = max(range(6), key=lambda i: pool_physics.pockets[i][0] + pool_physics.pockets[i][1])
    assert all(o.pocket != top_right for o in options)


def test_nine_ball_plays_the_winning_combination(pool_physics):
    game = NineBallGame(on_table={1, 9}, is_break=False)
    plan = ShotPlanner(pool_physics, QUICK).plan_for(LINED_UP, nine_ball_goal(game))
    assert plan is not None
    assert plan.target == "1" and plan.combination_onto == "9"
    assert plan.chance_of_potting > 0.7

    result = pool_physics.simulate(LINED_UP, plan.shot)
    game.play(outcome_of(result))
    assert game.winner == 0


def test_combinations_can_be_switched_off(pool_physics):
    game = NineBallGame(on_table={1, 9}, is_break=False)
    plan = ShotPlanner(pool_physics, QUICK).plan_for(LINED_UP, nine_ball_goal(game, combinations=False))
    assert plan is None or plan.combination_onto is None


def test_motion_frames_end_where_the_shot_ends(pool_physics):
    game = NineBallGame(on_table={1, 9}, is_break=False)
    plan = ShotPlanner(pool_physics, QUICK).plan_for(LINED_UP, nine_ball_goal(game))
    result, frames = pool_physics.simulate_motion(LINED_UP, plan.shot, fps=30)
    assert len(frames) > 10
    assert frames[0]["9"] == pytest.approx(NINE)
    assert "9" not in frames[-1]  # potted
    assert frames[-1]["white"] == pytest.approx(result.final_table.positions["white"])


def test_push_out_rolls_the_cue_ball_to_a_spot_with_a_pot(pool_physics):
    # The 1 is hidden behind the 5 and the 6: no pot from here.
    table = TableState({"white": (-0.9, 0.003), "1": (0.5, -0.002), "5": (0.0, 0.001), "6": (0.004, 0.061), "7": (-0.003, -0.06)})
    game = NineBallGame(on_table={1, 5, 6, 7, 9} - {9}, is_break=False, push_out_available=True)
    planner = ShotPlanner(pool_physics, QUICK)
    goal = nine_ball_goal(game)
    plan = planner.plan_push_out(table, goal)
    assert plan is not None and plan.push_out
    result = pool_physics.simulate(table, plan.shot)
    assert not result.cue_ball_hits and not result.potted_ball_ids
    assert planner.plan_for(result.final_table, goal) is not None  # now there is a pot
