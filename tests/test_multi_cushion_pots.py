"""Backup pots off two or three cushions: banks and kicks from mirror routes, only when there is no direct pot."""

import math

import pytest

from mr147.physics import PhysicsSimulator
from mr147.shot_planner import PlannerSettings, ShotPlanner
from mr147.shot_planner import pot_geometry as geo
from mr147.snooker.balls import Colour
from mr147.snooker.shot_goal import snooker_goal
from mr147.snooker.table import BALL_DIAMETER, SNOOKER_TABLE
from mr147.table_memory import TableState

D = BALL_DIAMETER
L, W = SNOOKER_TABLE.length, SNOOKER_TABLE.width
# Roughly where the simulator puts the pocket holes (just behind the cushion lines),
# so the geometry can be tested without the simulator.
POCKETS = [(-L / 2 - 0.02, -W / 2 - 0.02), (-L / 2 - 0.02, W / 2 + 0.02), (0.0, -W / 2 - 0.04),
           (0.0, W / 2 + 0.04), (L / 2 + 0.02, -W / 2 - 0.02), (L / 2 + 0.02, W / 2 + 0.02)]

OPEN = TableState({"white": (-0.9, -0.35), "red_01": (-0.2, 0.1)})


def _check_mirror_bounces(start, points, cushions, end):
    stops = (start, *points, end)
    for k, (axis, value) in enumerate(cushions):
        before, at, after = stops[k], stops[k + 1], stops[k + 2]
        assert at[axis] == pytest.approx(value)
        v_in = [at[0] - before[0], at[1] - before[1]]
        v_in[axis] = -v_in[axis]
        v_out = (after[0] - at[0], after[1] - at[1])
        assert math.atan2(v_in[1], v_in[0]) == pytest.approx(math.atan2(v_out[1], v_out[0]), abs=1e-9)


def _cushions_of(option):
    lines = geo.cushion_lines(SNOOKER_TABLE)
    return tuple(next(c for c in lines if abs(p[c[0]] - c[1]) < 1e-9) for p in option.cushion_points)


def test_there_are_two_and_three_cushion_banks_and_kicks_on_an_open_table():
    options = geo.all_multi_cushion_options(OPEN, ["red_01"], POCKETS, SNOOKER_TABLE)
    assert {o.kind for o in options} == {"bank", "kick"}
    assert {len(o.cushion_points) for o in options} == {2, 3}
    assert [o.ease for o in options] == sorted((o.ease for o in options), reverse=True)
    for o in options:
        cushions = _cushions_of(o)
        assert all(a != b for a, b in zip(cushions, cushions[1:]))
        assert o.cushion_point == o.cushion_points[0]


def test_multi_cushion_bank_follows_the_mirror_into_the_pocket_mouth():
    banks = [o for o in geo.all_multi_cushion_options(OPEN, ["red_01"], POCKETS, SNOOKER_TABLE) if o.kind == "bank"]
    assert banks
    for bank in banks:
        cushions = _cushions_of(bank)
        mouth = geo.pocket_mouth(POCKETS[bank.pocket], SNOOKER_TABLE)
        _check_mirror_bounces(OPEN.positions["red_01"], bank.cushion_points, cushions, mouth)
        assert bank.target_heads_to == bank.cushion_points[0]  # the cue ball sends the red at the first cushion point
        # Never off the cushion the pocket sits on: the ball would run along it, not into the pocket.
        assert abs(POCKETS[bank.pocket][cushions[-1][0]] - cushions[-1][1]) >= geo._POCKET_ON_CUSHION


def test_multi_cushion_kick_brings_the_cue_ball_to_the_ghost_ball():
    kicks = [o for o in geo.all_multi_cushion_options(OPEN, ["red_01"], POCKETS, SNOOKER_TABLE) if o.kind == "kick"]
    assert kicks
    for kick in kicks:
        ghost = geo.ghost_ball_position(OPEN.positions["red_01"], POCKETS[kick.pocket], D)
        _check_mirror_bounces(OPEN.positions["white"], kick.cushion_points, _cushions_of(kick), ghost)
        assert kick.aim_direction_deg == pytest.approx(geo.direction_deg(OPEN.positions["white"], kick.cushion_point))


def test_a_ball_on_a_leg_blocks_that_route():
    best = geo.all_multi_cushion_options(OPEN, ["red_01"], POCKETS, SNOOKER_TABLE)[0]
    start = OPEN.positions["red_01" if best.kind == "bank" else "white"]
    a, b = start, best.cushion_points[0]
    blocked = OPEN.with_ball_at("pink", ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    same = [o for o in geo.all_multi_cushion_options(blocked, ["red_01"], POCKETS, SNOOKER_TABLE)
            if o.kind == best.kind and o.pocket == best.pocket and o.cushion_points == best.cushion_points]
    assert same == []


def test_each_extra_cushion_makes_a_route_look_harder():
    one = geo.all_bank_options(OPEN, ["red_01"], POCKETS, SNOOKER_TABLE)
    multi = [o for o in geo.all_multi_cushion_options(OPEN, ["red_01"], POCKETS, SNOOKER_TABLE) if o.kind == "bank"]
    assert one and multi
    assert max(o.ease for o in multi) < max(o.ease for o in one)


def test_path_miss_is_signed():
    assert geo.path_miss_m([(0.0, 0.0), (1.0, 0.0)], (0.5, 0.2)) == pytest.approx(0.2)
    assert geo.path_miss_m([(0.0, 0.0), (1.0, 0.0)], (0.5, -0.2)) == pytest.approx(-0.2)
    assert geo.path_miss_m([(0.0, 0.0)], (0.5, 0.2)) is None


# ---- in the simulator ------------------------------------------------------------------

QUICK = PlannerSettings(speeds=(1.5, 2.5), heights=(-0.3, 0.0, 0.3), stress_test_replays=8, confirm_replays=8)
ONLY_MULTI = PlannerSettings(**{**QUICK.__dict__, "pot_options_to_try": 0, "banks_to_try": 0, "kicks_to_try": 0})

# A red near the middle with lots of room round it.
MIDDLE_RED = TableState({"white": (-0.9, -0.35), "red_01": (-0.2, 0.1), "black": (1.46, 0.0)})


@pytest.fixture(scope="module")
def physics():
    return PhysicsSimulator()


def test_backup_pot_off_two_or_three_cushions_goes_in(physics):
    goal = snooker_goal(MIDDLE_RED, Colour.RED, Colour.BLACK)
    plan = ShotPlanner(physics, ONLY_MULTI).plan_for(MIDDLE_RED, goal)
    assert plan is not None and plan.kind in ("bank", "kick")
    assert len(plan.cushion_points) >= 2
    assert plan.chance_of_potting > 0.3
    assert physics.simulate(MIDDLE_RED, plan.shot).potted_ball_ids == ("red_01",)


def test_multi_cushion_pots_are_only_a_backup(physics):
    goal = snooker_goal(MIDDLE_RED, Colour.RED, Colour.BLACK)
    planner = ShotPlanner(physics, QUICK)
    assert not any(len(o.cushion_points) > 1 for o in planner._cushion_shots(MIDDLE_RED, goal, have_direct_pot=True))
    assert any(len(o.cushion_points) > 1 for o in planner._cushion_shots(MIDDLE_RED, goal, have_direct_pot=False))
    plan = planner.plan_for(MIDDLE_RED, goal)
    assert plan is not None and len(plan.cushion_points) <= 1  # a direct pot (or a one-cushion bank) wins


def test_multi_cushion_pots_can_be_switched_off(physics):
    goal = snooker_goal(MIDDLE_RED, Colour.RED, Colour.BLACK)
    off = PlannerSettings(**{**ONLY_MULTI.__dict__, "multi_cushion_shots_to_try": 0, "wide_search_when_stuck": False})
    assert ShotPlanner(physics, off).plan_for(MIDDLE_RED, goal) is None
