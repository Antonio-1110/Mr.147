"""Escaping a snooker: mirror routes off 1-3 cushions, corrected in the simulator."""

import math

import pytest

from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator
from mr147.shot_planner import PlannerSettings, ShotPlanner
from mr147.shot_planner import escape_routes as esc
from mr147.shot_planner.pot_geometry import cushion_lines
from mr147.snooker.balls import Colour
from mr147.snooker.shot_goal import snooker_goal
from mr147.snooker.table import BALL_DIAMETER, SNOOKER_TABLE
from mr147.table_memory import TableState

D = BALL_DIAMETER
LEFT, RIGHT, BOTTOM, TOP = cushion_lines(SNOOKER_TABLE)

# The blue sits exactly between the cue ball and the only red: no straight line reaches it.
SNOOKERED = TableState({"white": (-0.6, 0.0), "blue": (0.0, 0.0), "red_01": (0.6, 0.0)})

# The red is ringed by the six colours, too close together for the cue ball to get through.
_RING = 1.05 * D
BOXED_IN = TableState({
    "white": (-1.0, -0.4), "red_01": (0.8, 0.2),
    **{colour: (0.8 + _RING * math.cos(math.radians(60 * k)), 0.2 + _RING * math.sin(math.radians(60 * k)))
       for k, colour in enumerate(("yellow", "green", "brown", "blue", "pink", "black"))},
})

# ---- geometry ----------------------------------------------------------------------------


def test_one_cushion_mirror_meets_the_cushion_halfway_when_both_balls_are_level():
    points = esc.mirror_route((-0.6, 0.0), (0.6, 0.0), [TOP])
    assert points == (pytest.approx((0.0, TOP[1])),)


def test_mirror_line_is_one_ball_radius_in_from_the_cushion():
    assert TOP == (1, pytest.approx(SNOOKER_TABLE.width / 2 - D / 2))
    assert RIGHT == (0, pytest.approx(SNOOKER_TABLE.length / 2 - D / 2))


@pytest.mark.parametrize("cushions", [(TOP, RIGHT), (LEFT, BOTTOM), (TOP, RIGHT, BOTTOM), (BOTTOM, RIGHT, TOP)])
def test_every_bounce_leaves_at_the_angle_it_came_in(cushions):
    start, end = (-0.9, -0.3), (0.4, 0.25)
    points = esc.mirror_route(start, end, cushions)
    assert points is not None and len(points) == len(cushions)
    stops = (start, *points, end)
    for k, (axis, value) in enumerate(cushions):
        before, at, after = stops[k], stops[k + 1], stops[k + 2]
        assert at[axis] == pytest.approx(value)
        v_in = (at[0] - before[0], at[1] - before[1])
        v_out = (after[0] - at[0], after[1] - at[1])
        mirrored = list(v_in)
        mirrored[axis] = -mirrored[axis]
        assert math.atan2(mirrored[1], mirrored[0]) == pytest.approx(math.atan2(v_out[1], v_out[0]), abs=1e-9)


def test_a_route_that_would_run_past_the_end_of_a_cushion_is_dropped():
    # Right cushion, then top: the line to the double mirror image would meet the right
    # cushion beyond the top-right corner, so the ball would hit the top cushion first.
    assert esc.mirror_route((-0.9, -0.3), (0.4, 0.25), [RIGHT, TOP]) is None
    assert esc.mirror_route((-0.9, -0.3), (0.4, 0.25), [TOP, RIGHT]) is not None


def test_snookered_layout_has_only_cushion_routes():
    assert esc.is_snookered(SNOOKERED, ["red_01"])
    options = esc.all_escape_options(SNOOKERED, ["red_01"], [], SNOOKER_TABLE)
    assert options, "a red behind the blue can still be reached off the cushions"
    assert all(o.number_of_cushions >= 1 for o in options)
    assert {o.number_of_cushions for o in options} >= {1, 2, 3}
    assert [o.ease for o in options] == sorted((o.ease for o in options), reverse=True)


def test_routes_never_use_the_same_cushion_twice_running_and_stay_on_the_table():
    for option in esc.all_escape_options(SNOOKERED, ["red_01"], [], SNOOKER_TABLE):
        assert all(a != b for a, b in zip(option.cushions, option.cushions[1:]))
        for x, y in option.cushion_points:
            assert SNOOKER_TABLE.is_on_table((x, y), slack=1e-9)


def test_a_ball_on_the_route_blocks_it():
    one_cushion = esc.escape_option(SNOOKERED, "red_01", [TOP])
    assert one_cushion is not None
    point = one_cushion.cushion_points[0]
    halfway = ((-0.6 + point[0]) / 2, (0.0 + point[1]) / 2)
    assert esc.escape_option(SNOOKERED.with_ball_at("pink", halfway), "red_01", [TOP]) is None


def test_a_ball_close_to_the_route_shrinks_the_margin():
    clear = esc.escape_option(SNOOKERED, "red_01", [TOP])
    point = clear.cushion_points[0]
    halfway = ((-0.6 + point[0]) / 2, (0.0 + point[1]) / 2)
    beside = (halfway[0] + 1.3 * D, halfway[1])  # just clear of the cue ball's path
    tight = esc.escape_option(SNOOKERED.with_ball_at("pink", beside), "red_01", [TOP])
    assert tight is not None and 0 < tight.margin_deg < clear.margin_deg


def test_more_cushions_score_lower_for_the_same_margin():
    options = esc.all_escape_options(SNOOKERED, ["red_01"], [], SNOOKER_TABLE)
    for o in options:
        assert o.ease == pytest.approx(o.margin_deg * esc.CUSHION_FACTOR ** o.number_of_cushions)


def test_boxed_in_ball_has_no_route():
    assert esc.all_escape_options(BOXED_IN, ["red_01"], [], SNOOKER_TABLE) == []


def test_miss_distance_is_signed_and_is_the_contact_offset_on_a_hit():
    target = (1.0, 0.0)
    past_below = ((0.0, -0.1), (2.0, -0.1))  # target 0.1 m to the left of the path
    assert esc.cue_ball_miss_m(past_below, target, None, D) == pytest.approx(0.1)
    past_above = ((0.0, 0.1), (2.0, 0.1))
    assert esc.cue_ball_miss_m(past_above, target, None, D) == pytest.approx(-0.1)
    # A hit half a ball off-centre: the path is cut where the cue ball touches the target.
    b = D / 2
    contact = (1.0 - math.sqrt(D * D - b * b), -b)
    hit = ((0.0, -b), contact, (0.5, 0.7))
    assert esc.cue_ball_miss_m(hit, target, target, D) == pytest.approx(b)


# ---- in the simulator ------------------------------------------------------------------

QUICK = PlannerSettings(stress_test_replays=8, escapes_to_try=3, escape_speeds=(2.0, 3.0))


@pytest.fixture(scope="module")
def physics():
    return PhysicsSimulator()


def test_planner_escapes_a_snooker_off_the_cushions(physics):
    goal = snooker_goal(SNOOKERED, Colour.RED, Colour.BLACK)
    plan = ShotPlanner(physics, QUICK).plan_escape(SNOOKERED, goal)
    assert plan is not None and plan.kind == "escape" and plan.pocket == -1
    assert len(plan.cushion_points) >= 1
    assert plan.chance_of_fair_hit >= 0.7
    result = physics.simulate(SNOOKERED, plan.shot)
    assert result.first_ball_hit == "red_01"
    assert "white" in result.final_table.positions
    assert "blue" not in result.potted_ball_ids


def test_simulator_correction_lands_closer_than_the_mirror_aim(physics):
    option = next(o for o in esc.all_escape_options(SNOOKERED, ["red_01"], physics.pockets, SNOOKER_TABLE)
                  if o.number_of_cushions == 2)
    planner = ShotPlanner(physics, QUICK)
    target = SNOOKERED.positions["red_01"]

    def miss(direction):
        result = physics.simulate(SNOOKERED, Shot(direction, 2.5))
        hit_at = SNOOKERED.positions.get(result.first_ball_hit) if result.first_ball_hit else None
        return result, esc.cue_ball_miss_m(result.cue_ball_path, target, hit_at, D)

    _, raw = miss(option.aim_direction_deg)
    tuned_direction = planner._tune_escape_aim(SNOOKERED, option, Shot(option.aim_direction_deg, 2.5))
    result, tuned = miss(tuned_direction)
    assert abs(tuned) <= abs(raw)
    assert result.first_ball_hit == "red_01"


def test_no_escape_when_the_ball_is_boxed_in(physics):
    goal = snooker_goal(BOXED_IN, Colour.RED, Colour.BLACK)
    assert ShotPlanner(physics, QUICK).plan_escape(BOXED_IN, goal) is None


def test_escapes_can_be_switched_off(physics):
    goal = snooker_goal(SNOOKERED, Colour.RED, Colour.BLACK)
    off = PlannerSettings(**{**QUICK.__dict__, "escapes_to_try": 0})
    assert ShotPlanner(physics, off).plan_escape(SNOOKERED, goal) is None
