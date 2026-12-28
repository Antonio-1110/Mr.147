"""The pool player: racks, break, ball in hand, and a run-out on the simulated table."""

import math
import random

import pytest

from mr147.physics import PhysicsSimulator
from mr147.pool import NineBallGame
from mr147.pool.ball_in_hand import place_and_plan
from mr147.pool.break_shot import BreakPlanner, BreakSettings
from mr147.pool.layouts import eight_ball_rack, nine_ball_rack, random_pool_table
from mr147.pool.robot import PoolRobot
from mr147.pool.shot_goals import nine_ball_goal
from mr147.pool.simulated_table import SimulatedPoolTable
from mr147.pool.table import BALL_DIAMETER, HEAD_STRING_X, POOL_TABLE, distance
from mr147.shot_planner import CueArmError, PlannerSettings, ShotPlanner, Uncertainty
from mr147.table_memory import TableState

QUICK = PlannerSettings(
    pot_options_to_try=3, speeds=(1.0, 2.0), heights=(-0.4, 0.0, 0.4), stress_test_replays=4,
    confirm_replays=6, uncertainty=Uncertainty(cue_arm=CueArmError(0, 0, 0), camera_error_m=0.0),
)
QUICK_BREAK = BreakSettings(cue_ys=(-0.25, 0.0), speeds=(9.0,), aim_offsets=(0.0,), racks=3, confirm_top=1, confirm_racks=3)


@pytest.fixture(scope="module")
def physics():
    return PhysicsSimulator(POOL_TABLE)


@pytest.mark.parametrize("rack, balls", [(nine_ball_rack, 9), (eight_ball_rack, 15)])
def test_racks_have_every_ball_and_none_overlap(rack, balls):
    table = rack(random.Random(0))
    assert len(table.positions) == balls + 1
    spots = [p for b, p in table.positions.items() if b != "white"]
    for i, a in enumerate(spots):
        for b in spots[i + 1:]:
            assert distance(a, b) >= BALL_DIAMETER


def test_nine_ball_rack_has_the_1_in_front_and_the_9_in_the_middle():
    table = nine_ball_rack(random.Random(0))
    xs = sorted((p[0], b) for b, p in table.positions.items() if b != "white")
    assert xs[0][1] == "1"
    assert abs(table.positions["9"][1]) < 0.002


def test_break_planner_finds_a_break_that_keeps_the_table(physics):
    plan = BreakPlanner(physics, "nine", QUICK_BREAK).plan(random.Random(0))
    assert plan.cue_ball[0] < HEAD_STRING_X
    assert 0.0 <= plan.score <= plan.keeps_table <= 1.0


def test_ball_in_hand_places_the_cue_ball_for_an_easy_pot(physics):
    table = random_pool_table(random.Random(1), [3, 9])
    planner = ShotPlanner(physics, QUICK)
    spot, plan = place_and_plan(table, nine_ball_goal(NineBallGame(on_table={3, 9}, is_break=False)), planner)
    assert plan.target == "3" and plan.chance_of_potting > 0.5
    assert all(distance(spot, p) >= BALL_DIAMETER for b, p in table.positions.items() if b != "white")


def test_robot_breaks_and_pots_balls_on_a_perfect_table(physics):
    table = SimulatedPoolTable(nine_ball_rack(random.Random(0)), physics, cue_arm_error=None, camera_error_m=0.0)
    robot = PoolRobot(table, table, table, ShotPlanner(physics, QUICK), "nine", BreakPlanner(physics, "nine", QUICK_BREAK))
    report = robot.run_rack(max_shots=4)
    assert report.shots >= 1
    assert report.balls_potted == 9 - len(robot.game.on_table)


class _FixedBreak:
    """A break planner that always plays the same (bad) break, to test what happens after it."""

    def __init__(self, cue_ball, shot):
        from mr147.pool.break_shot import BreakPlan

        self._plan = BreakPlan(cue_ball, shot, 0.0, 0.0, 0.0)

    def plan(self, rng=None):
        return self._plan


def _robot_after_bad_break(physics, cue_ball, shot, keep_going, start=None):
    table = SimulatedPoolTable(start or nine_ball_rack(random.Random(0)), physics, cue_arm_error=None, camera_error_m=0.0)
    robot = PoolRobot(table, table, table, ShotPlanner(physics, QUICK), "nine", _FixedBreak(cue_ball, shot),
                      keep_going_after_break=keep_going)
    return robot, table


def test_scratch_on_the_break_ends_the_run_unless_told_to_keep_going(physics):
    from mr147.interfaces.cue_arm import Shot
    from mr147.shot_planner import pot_geometry

    # Roll the cue ball straight into the head corner pocket: a scratch that hits nothing.
    corner = physics.pockets[0]
    cue_ball = (corner[0] + 0.2, corner[1] + 0.2)
    scratch = Shot(pot_geometry.direction_deg(cue_ball, corner), 1.0)

    robot, _ = _robot_after_bad_break(physics, cue_ball, scratch, keep_going=False)
    report = robot.run_rack(max_shots=3)
    assert report.break_result == "scratch" and report.shots == 1 and report.note.startswith("foul")

    # Balls spread out (as after a real break) so there is a pot from behind the head string.
    spread = random_pool_table(random.Random(3), list(range(1, 10)))
    robot, table = _robot_after_bad_break(physics, cue_ball, scratch, keep_going=True, start=spread)
    placed = []
    place = table.place_ball
    table.place_ball = lambda ball, spot: (placed.append((ball, spot)), place(ball, spot))[1]
    report = robot.run_rack(max_shots=2)
    assert report.break_result == "scratch"
    assert report.shots >= 2  # it carried on
    white_spots = [spot for ball, spot in placed if ball == "white"]
    assert white_spots[-1][0] < HEAD_STRING_X  # cue ball back behind the head string


def test_dry_break_carries_on_when_told_to(physics):
    from mr147.interfaces.cue_arm import Shot
    from mr147.pool.table import FOOT_SPOT
    from mr147.shot_planner import pot_geometry

    cue_ball = (HEAD_STRING_X - 0.03, 0.0)
    soft = Shot(pot_geometry.direction_deg(cue_ball, FOOT_SPOT), 3.0)  # far too soft to drop anything

    robot, _ = _robot_after_bad_break(physics, cue_ball, soft, keep_going=False)
    report = robot.run_rack(max_shots=3)
    assert report.break_result == "dry" and report.shots == 1

    robot, _ = _robot_after_bad_break(physics, cue_ball, soft, keep_going=True)
    report = robot.run_rack(max_shots=2)
    assert report.break_result == "dry" and report.balls_on_break == 0
    assert report.shots >= 2


def test_safe_break_scores_keeping_the_cue_ball_up(physics):
    settings = BreakSettings(cue_ys=(0.0,), speeds=(9.0,), aim_offsets=(0.0,), racks=3, confirm_top=1,
                             confirm_racks=3, aim_for="safe")
    plan = BreakPlanner(physics, "nine", settings).plan(random.Random(0))
    assert 0.0 <= plan.keeps_table <= 1.0 and 0.0 <= plan.score <= 1.1


def test_a_misread_ball_does_not_pass_as_a_cleared_rack():
    from types import SimpleNamespace

    from mr147.pool.play import wrong_ball_first

    fine = SimpleNamespace(first_hits=[("1", "1"), ("1", None), ("1", "1"), ("9", "9")])
    assert wrong_ball_first(fine, ["push", "1->0", "9->2"]) is None
    skipped_the_8 = SimpleNamespace(first_hits=[("1", "1"), ("7", "7"), ("8", "9")])
    assert "8 was still on the table" in wrong_ball_first(skipped_the_8, ["7->0", "9->2"])


def test_the_cue_ball_is_not_put_on_top_of_another_ball():
    from mr147.pool.table import HEAD_SPOT, free_head_spot

    assert free_head_spot([(0.5, 0.0)]) == HEAD_SPOT
    near = [(-0.619, 0.027), (-0.64, -0.06)]  # the 2 lay here once, and hid the cue ball put on it
    spot = free_head_spot(near)
    assert spot[0] == HEAD_SPOT[0] and all(math.dist(spot, b) > 2 * 0.0286 for b in near)


def test_planning_survives_a_lost_money_ball(physics):
    """The 9 was misread and counted as gone: planning the last known ball must not crash."""
    from mr147.pool.shot_goals import nine_ball_goal
    from mr147.shot_planner import PlannerSettings, ShotPlanner

    game = NineBallGame()
    game.on_table, game.is_break = {8}, False
    table = TableState({"white": (0.2, 0.0), "8": (0.8, 0.3)})
    plan = ShotPlanner(physics, PlannerSettings.forgiving(speeds=(1.0, 1.7), pot_options_to_try=2)).plan_for(table, nine_ball_goal(game))
    assert plan is None or plan.target == "8"
