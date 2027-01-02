"""Planning the cue ball two balls ahead (shot_planner step 5)."""

import pytest

from mr147.physics import PhysicsSimulator, ShotResult
from mr147.pool import NineBallGame
from mr147.pool.shot_goals import nine_ball_goal
from mr147.pool.table import POOL_TABLE
from mr147.shot_planner import PlannerSettings, ShotPlanner
from mr147.shot_planner import pot_geometry as geo
from mr147.shot_planner.shot_planner import Shot, _Candidate
from mr147.shot_planner.uncertainty import CueArmError, Uncertainty
from mr147.table_memory import TableState

TODAYS_ARM = Uncertainty(cue_arm=CueArmError(0.03, 0.02, 0.01), camera_error_m=0.0005)


def _potted(ball: str, table_after: TableState) -> ShotResult:
    return ShotResult(final_table=table_after, potted_ball_ids=(ball,), first_ball_hit=ball,
                      first_ball_hit_direction_deg=0.0, cue_ball_path=((0.0, 0.0),), pockets_entered=(0,),
                      cushion_after_first_hit=True, cue_ball_hits=(ball,))


@pytest.fixture(scope="module")
def pool_physics():
    return PhysicsSimulator(POOL_TABLE)


def _quick(**changes) -> PlannerSettings:
    settings = PlannerSettings(uncertainty=TODAYS_ARM, speeds=(1.0, 2.0), heights=(-0.4, 0.0, 0.4),
                               pot_options_to_try=2, stress_test_replays=6, confirm_replays=8, banks_to_try=0,
                               kicks_to_try=0, combinations_to_try=0, two_ahead_finalists=2, two_ahead_pots=2,
                               two_ahead_speeds=(1.0, 2.0), two_ahead_heights=(-0.4, 0.4))
    for k, v in changes.items():
        setattr(settings, k, v)
    return settings


def test_next_goal_is_the_ball_after():
    goal = nine_ball_goal(NineBallGame(on_table={1, 2, 9}, is_break=False))
    after = TableState({"white": (0.0, 0.0), "2": (0.5, 0.2), "9": (-0.5, 0.2)})
    next_goal = goal.next_goal(_potted("1", after), after)
    assert next_goal is not None
    assert next_goal.targets == frozenset({"2"})
    # and from there, the one after that
    after2 = TableState({"white": (0.0, 0.0), "9": (-0.5, 0.2)})
    assert nine_ball_goal(NineBallGame(on_table={2, 9}, is_break=False)).next_goal(
        _potted("2", after2), after2).targets == frozenset({"9"})


def test_no_next_goal_once_the_nine_drops():
    goal = nine_ball_goal(NineBallGame(on_table={8, 9}, is_break=False))
    after = TableState({"white": (0.0, 0.0), "9": (-0.5, 0.2)})
    assert goal.next_goal(_potted("8", after), after) is not None
    goal9 = nine_ball_goal(NineBallGame(on_table={9}, is_break=False))
    after9 = TableState({"white": (0.0, 0.0)})
    assert goal9.next_goal(_potted("9", after9), after9) is None


def test_easy_next_two_balls_score_high_and_a_hidden_one_low(pool_physics):
    planner = ShotPlanner(pool_physics, _quick())
    goal = nine_ball_goal(NineBallGame(on_table={1, 2, 9}, is_break=False))
    # After potting the 1: the 2 is a short straight-ish pot, the 9 sits in the open.
    open_table = TableState({"white": (0.2, 0.0), "2": (0.6, 0.25), "9": (-0.4, -0.1)})
    # Same, but the 9 is walled in by four balls: the 2 is still easy, the 9 can't be potted.
    walled = TableState({"white": (0.2, 0.0), "2": (0.6, 0.25), "9": (-0.4, -0.1),
                         "3": (-0.4 + 0.06, -0.1), "4": (-0.4 - 0.06, -0.1), "5": (-0.4, -0.1 + 0.06),
                         "6": (-0.4, -0.1 - 0.06)})
    values = {}
    for name, after in (("open", open_table), ("walled", walled)):
        result = _potted("1", after)
        values[name] = planner._two_ahead(_Candidate(None, None, result, after, 0.0, 1.0), goal)
    assert values["open"] > 0.5
    assert values["walled"] < values["open"] - 0.3


def test_planner_reports_two_ahead_and_can_switch_it_off(pool_physics):
    goal = nine_ball_goal(NineBallGame(on_table={1, 2, 9}, is_break=False))
    table = TableState({"white": (0.0, 0.0), "1": (0.6, 0.3), "2": (-0.5, -0.2), "9": (0.3, -0.35)})
    on = ShotPlanner(pool_physics, _quick()).plan_for(table, goal)
    assert on is not None and on.two_ahead is not None and 0.0 <= on.two_ahead <= 1.0
    off = ShotPlanner(pool_physics, _quick(two_ahead_weight=0.0)).plan_for(table, goal)
    assert off is not None and off.two_ahead is None


def test_push_out_is_judged_two_balls_ahead(pool_physics):
    # The 1 is hidden behind the 5 and the 6: no pot from here, so push out.
    table = TableState({"white": (-0.9, 0.003), "1": (0.5, -0.002), "5": (0.0, 0.001), "6": (0.004, 0.061),
                        "7": (-0.003, -0.06)})
    goal = nine_ball_goal(NineBallGame(on_table={1, 5, 6, 7}, is_break=False, push_out_available=True))
    planner = ShotPlanner(pool_physics, _quick())
    plan = planner.plan_push_out(table, goal)
    assert plan is not None and plan.push_out
    result = pool_physics.simulate(table, plan.shot)
    assert not result.cue_ball_hits and not result.potted_ball_ids
    # Its score is the pot of the 1 from there times the pot of the 5 after it.
    assert plan.score == pytest.approx(planner.best_next_shot(result.final_table, goal))
    assert 0.3 < plan.score <= 1.0


def test_push_out_gain_is_big_when_hidden_and_small_when_easy(pool_physics):
    planner = ShotPlanner(pool_physics, _quick())
    goal = nine_ball_goal(NineBallGame(on_table={1, 5, 6, 7}, is_break=False, push_out_available=True))
    hidden = TableState({"white": (-0.9, 0.003), "1": (0.5, -0.002), "5": (0.0, 0.001), "6": (0.004, 0.061),
                         "7": (-0.003, -0.06)})
    assert planner.push_out_gain(hidden, goal) > 0.3
    easy_goal = nine_ball_goal(NineBallGame(on_table={1, 9}, is_break=False, push_out_available=True))
    easy = TableState({"white": (0.2, 0.0), "1": (0.6, 0.25), "9": (-0.4, -0.1)})
    assert planner.push_out_gain(easy, easy_goal) < 0.1
    assert ShotPlanner(pool_physics, _quick(two_ahead_weight=0.0)).push_out_gain(hidden, goal) is None


def test_three_ahead_sees_a_walled_in_ball_three_balls_on(pool_physics):
    planner = ShotPlanner(pool_physics, _quick(three_ahead_landings=2))
    goal = nine_ball_goal(NineBallGame(on_table={1, 2, 3, 9}, is_break=False))
    balls = {"white": (0.0, 0.0), "1": (0.6, 0.3), "2": (0.6, -0.25), "3": (-0.5, 0.2), "9": (-0.4, -0.3)}
    wall = {"4": (-0.5 + 0.06, 0.2), "5": (-0.5 - 0.06, 0.2), "6": (-0.5, 0.2 + 0.06), "7": (-0.5, 0.2 - 0.06)}
    values = {}
    for name, table in (("open", TableState(balls)), ("walled", TableState({**balls, **wall}))):
        pot = next(p for p in geo.all_pot_options(table, {"1"}, pool_physics.pockets, POOL_TABLE, planner.windows))
        direction = planner._tune_aim(table, pot, Shot(pot.aim_direction_deg, 1.0))
        result = pool_physics.simulate(table, Shot(direction, 1.0))
        c = _Candidate(pot, Shot(direction, 1.0), result, result.final_table, 0.0, 1.0)
        values[name] = planner._three_ahead(table, c, goal)
    assert 0.3 < values["open"] <= 1.0
    assert values["walled"] < 0.1


def test_three_ahead_plans_the_same_way_every_time(pool_physics):
    goal = nine_ball_goal(NineBallGame(on_table={1, 2, 9}, is_break=False))
    table = TableState({"white": (0.0, 0.0), "1": (0.6, 0.3), "2": (-0.5, -0.2), "9": (0.3, -0.35)})
    plans = [ShotPlanner(pool_physics, _quick(three_ahead_landings=2, full_pot_chance=True)).plan_for(table, goal)
             for _ in range(2)]
    assert plans[0] is not None and plans[0].two_ahead is not None and plans[0].shot == plans[1].shot
