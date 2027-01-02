"""Leaving easy next shots with an imperfect arm: landing areas, push outs, and the clear-chance measure."""

import math
from dataclasses import replace

import pytest

from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator
from mr147.pool import NineBallGame
from mr147.pool.clear_chance import RackChance, ReplayedTable, ShotChance, summary
from mr147.pool.shot_goals import nine_ball_goal
from mr147.pool.table import POOL_TABLE
from mr147.shot_planner import PlannerSettings, ShotPlanner
from mr147.shot_planner.uncertainty import CueArmError, Uncertainty
from mr147.table_memory import TableState

TODAYS_ARM = Uncertainty(cue_arm=CueArmError(0.03, 0.02, 0.01), camera_error_m=0.0005)
TABLE = TableState({"white": (0.0, 0.0), "1": (0.6, 0.3), "2": (-0.5, -0.2), "9": (0.3, -0.35)})


@pytest.fixture(scope="module")
def pool_physics():
    return PhysicsSimulator(POOL_TABLE)


def _quick(**changes) -> PlannerSettings:
    return PlannerSettings(**{**dict(
        uncertainty=TODAYS_ARM, speeds=(1.0, 2.0), heights=(-0.4, 0.0, 0.4), pot_options_to_try=2,
        stress_test_replays=6, confirm_replays=8, banks_to_try=0, kicks_to_try=0, combinations_to_try=0,
        two_ahead_weight=0.0), **changes})


def _goal(on_table):
    return nine_ball_goal(NineBallGame(on_table=set(on_table), is_break=False, push_out_available=True))


def test_landing_replays_pick_the_shots_with_the_best_average(pool_physics):
    planner = ShotPlanner(pool_physics, _quick(landing_replays=4, landing_finalists=3))
    assert planner.plan_for(TABLE, _goal({1, 2, 9})) is not None
    assert len(planner.last_search.finalists) == 3
    assert len(planner.last_search.tried) > 3


def test_landing_prefers_an_area_that_is_good_all_over(pool_physics, monkeypatch):
    planner = ShotPlanner(pool_physics, _quick(landing_replays=4, landing_finalists=1))
    goal = _goal({1, 2, 9})
    planner.plan_for(TABLE, goal)  # sets up the weights
    pots = [planner._try_shot(TABLE, pot, Shot(planner._tune_aim(TABLE, pot, Shot(pot.aim_direction_deg, v)), v), goal)
            for pot in _pots(planner) for v in (1.0, 2.0)]
    pots = [c for c in pots if c is not None]
    assert len(pots) >= 2
    # Whatever looked best in one simulation, the one with the best average is kept.
    good = min(pots, key=lambda c: c.position_quality)

    class Averaged:
        def __init__(self, score):
            self.score = score

    monkeypatch.setattr(planner, "_stress_test", lambda table, c, *a, **k: Averaged(1.0 if c is good else 0.5))
    assert planner._best_landings(TABLE, pots, goal) == [good]


def _pots(planner):
    from mr147.shot_planner import pot_geometry

    return pot_geometry.all_pot_options(TABLE, {"1"}, planner.physics.pockets, planner.physics.table, planner.windows)[:2]


def test_replayed_table_measures_a_shot_and_carries_on_from_a_good_one(pool_physics):
    planner = ShotPlanner(pool_physics, _quick())
    table = ReplayedTable(TABLE, pool_physics, cue_arm_error=TODAYS_ARM.cue_arm, camera_error_m=0.0005, replays=20)
    table.watch_planner(planner)
    plan = planner.plan_for(TABLE, _goal({1, 2, 9}))
    table.play(plan.shot)
    (shot,) = table.shots
    assert shot.what == "pot" and 0.5 < shot.chance <= 1.0
    assert "1" not in table.true_table.positions and "white" in table.true_table.positions


def test_replayed_table_plays_an_unplanned_shot_once(pool_physics):  # the break
    table = ReplayedTable(TABLE, pool_physics, cue_arm_error=None, camera_error_m=0.0, replays=20)
    table.play(Shot(90.0, 0.5))
    assert table.shots == [] and table.shots_played == 1


def test_summary_averages_the_racks():
    racks = [RackChance(0, 0.5, "", [ShotChance("pot", 0.5, 0.6)]), RackChance(1, 1.0, "", [ShotChance("pot", 1.0, 1.0)])]
    assert "75.0%" in summary(racks)
    assert "50% under 80%" in summary(racks)


def test_a_buried_cue_ball_still_gets_a_push_out(pool_physics):
    # Rack 1032's real table: no soft roll that touches nothing leaves a pot of the 1.
    table = TableState({"1": (0.93, -0.46), "9": (-0.58, 0.07), "4": (0.59, -0.57), "2": (0.95, -0.18), "8": (0.87, -0.46),
                        "7": (0.9, -0.26), "5": (-1.01, 0.35), "white": (0.02, -0.51)})
    goal = _goal({1, 2, 4, 5, 7, 8, 9})
    assert ShotPlanner(pool_physics, _quick()).plan_push_out(table, goal) is None
    plan = ShotPlanner(pool_physics, _quick(push_out_wide=True, trust_rescue_finalists=2)).plan_push_out(table, goal)
    assert plan is not None and plan.push_out and 0 < plan.score <= 1


def test_forgiving_settings_can_be_changed():
    settings = PlannerSettings.forgiving(random_seed=7, sides=(0.0,))
    assert (settings.position_weight, settings.random_seed, settings.sides) == (1.0, 7, (0.0,))
    assert settings.landing_replays > 0 and PlannerSettings().landing_replays == 0


def test_fine_tuning_moves_speed_and_spin_off_the_coarse_grid(pool_physics):
    table, goal = TABLE, _goal({1, 2, 9})
    settings = PlannerSettings.forgiving(uncertainty=TODAYS_ARM,
                                         speeds=(0.9, 2.2), heights=(-0.4, 0.4), sides=(0.0,), pot_options_to_try=2,
                                         banks_to_try=0, kicks_to_try=0, combinations_to_try=0, refine_shots=2)
    planner = ShotPlanner(pool_physics, replace(settings, refine_shots=0))
    planner.plan_for(table, goal)
    pots = _pots(planner)[:2]
    coarse = [(0.0, c) for c in planner._shots_that_pot(table, pots, goal)][:4]
    planner.settings = settings
    tuned = planner._refine(table, coarse, goal)
    assert len(tuned) == len(coarse)
    better = [(score, c) for score, c in tuned if score > 0]
    assert better and all(math.hypot(c.shot.height, c.shot.side) <= 0.6 for _, c in better)
    assert any(c.shot.speed not in (0.9, 2.2) or c.shot.height not in (-0.4, 0.4) for _, c in better)
