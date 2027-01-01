"""Planning for a perfect arm (PlannerSettings.trust_simulation): the simulation comes true exactly."""

import pytest

from mr147.physics import PhysicsSimulator
from mr147.pool import NineBallGame
from mr147.pool.shot_goals import nine_ball_goal
from mr147.pool.table import POOL_TABLE
from mr147.shot_planner import PlannerSettings, ShotPlanner
from mr147.shot_planner.uncertainty import CueArmError, Uncertainty
from mr147.table_memory import TableState

TODAYS_ARM = Uncertainty(cue_arm=CueArmError(0.03, 0.02, 0.01), camera_error_m=0.0005)
# The 1 is hidden behind the 5, 6 and 7: no direct pot from here.
HIDDEN = TableState({"white": (-0.9, 0.003), "1": (0.5, -0.002), "5": (0.0, 0.001), "6": (0.004, 0.061),
                     "7": (-0.003, -0.06)})


@pytest.fixture(scope="module")
def pool_physics():
    return PhysicsSimulator(POOL_TABLE)


def _trusting(**changes) -> PlannerSettings:
    settings = PlannerSettings(uncertainty=TODAYS_ARM, speeds=(1.0, 2.0), heights=(-0.4, 0.0, 0.4),
                               pot_options_to_try=3, banks_to_try=2, kicks_to_try=2, combinations_to_try=2,
                               two_ahead_pots=2, trust_simulation=True, trust_two_ahead_finalists=6,
                               trust_rescue_finalists=3)
    for k, v in changes.items():
        setattr(settings, k, v)
    return settings


def test_trusting_planner_plans_an_open_pot_and_its_shot_comes_true(pool_physics):
    table = TableState({"white": (-0.3, 0.0), "1": (0.4, 0.1), "2": (-0.6, -0.3), "9": (0.2, -0.4)})
    goal = nine_ball_goal(NineBallGame(on_table={1, 2, 9}, is_break=False))
    plan = ShotPlanner(pool_physics, _trusting()).plan_for(table, goal)
    assert plan is not None and plan.chance_of_potting == 1.0
    result = pool_physics.simulate(table, plan.shot)  # the very shot chosen: same result as planned
    assert plan.potted_ball in result.potted_ball_ids
    assert result.final_table.positions["white"] == pytest.approx(plan.cue_ball_stops_at, abs=1e-6)


def test_trusting_push_out_may_roll_into_balls_and_leaves_a_real_shot(pool_physics):
    goal = nine_ball_goal(NineBallGame(on_table={1, 5, 6, 7, 9} - {9}, is_break=False, push_out_available=True))
    planner = ShotPlanner(pool_physics, _trusting())
    push = planner.plan_push_out(HIDDEN, goal)
    assert push is not None and push.push_out
    result = pool_physics.simulate(HIDDEN, push.shot)
    assert not result.potted_ball_ids
    assert planner.plan_for(result.final_table, goal) is not None  # now there is a shot


def test_wide_search_settings_are_wider(pool_physics):
    planner = ShotPlanner(pool_physics, _trusting())
    wide = planner.wide_settings()
    s = planner.settings
    assert wide.pot_options_to_try > s.pot_options_to_try and wide.kicks_to_try > s.kicks_to_try
    assert set(s.speeds) < set(wide.speeds) and len(wide.sides) == 3
