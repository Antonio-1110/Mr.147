"""10-ball: the rack, called shots, and the 10 that only counts as the last ball."""

import random

import pytest

from mr147.physics import PhysicsSimulator, ShotResult
from mr147.pool import ShotOutcome, TenBallGame
from mr147.pool.break_shot import TEN_BALL_BREAKS, BreakPlanner, BreakSettings
from mr147.pool.layouts import ten_ball_rack
from mr147.pool.robot import PoolRobot
from mr147.pool.shot_goals import ten_ball_goal
from mr147.pool.simulated_table import SimulatedPoolTable
from mr147.pool.table import BALL_DIAMETER, FOOT_SPOT, POOL_TABLE, distance
from mr147.shot_planner import CueArmError, PlannerSettings, ShotPlanner, Uncertainty
from mr147.table_memory import TableState


def _shot(*potted: int, first: int, ball: int | None = None, pocket: int = 0, into: int = 0) -> ShotOutcome:
    """`ball` called into `pocket`; every potted ball really drops into `into`."""
    return ShotOutcome(first_ball_hit=first, potted=potted, pockets={b: into for b in potted},
                       cushion_after_contact=True, called_ball=ball, called_pocket=pocket)


def _game(*balls: int) -> TenBallGame:
    return TenBallGame(on_table=set(balls), is_break=False)


# ---- the rack ----


def test_rack_is_a_tight_triangle_with_the_1_in_front_and_the_10_in_the_middle():
    table = ten_ball_rack(random.Random(3))
    balls = {b: p for b, p in table.positions.items() if b != "white"}
    assert set(balls) == {str(n) for n in range(1, 11)}
    assert distance(balls["1"], FOOT_SPOT) < 0.001
    touching = [b for b, p in balls.items() if b != "10" and distance(p, balls["10"]) < BALL_DIAMETER + 0.002]
    assert len(touching) == 6  # only the middle ball of the triangle has six neighbours
    assert min(distance(p, q) for a, p in balls.items() for b, q in balls.items() if a < b) >= BALL_DIAMETER


# ---- the rules ----


def test_the_called_ball_in_the_called_pocket_keeps_the_table():
    game = _game(1, 2, 10)
    game.play(_shot(1, first=1, ball=1))
    assert game.shooter == 0 and game.on_table == {2, 10}


def test_the_wrong_pocket_or_another_ball_ends_the_turn_and_stays_down():
    wrong_pocket = _game(1, 2, 10)
    wrong_pocket.play(_shot(1, first=1, ball=1, pocket=0, into=3))
    assert wrong_pocket.shooter == 1 and wrong_pocket.last_foul is None and wrong_pocket.on_table == {2, 10}
    another_ball = _game(1, 2, 10)
    another_ball.play(_shot(2, first=1, ball=1))
    assert another_ball.shooter == 1 and another_ball.on_table == {1, 10}


def test_an_extra_ball_and_a_called_combination_are_fine():
    extra = _game(1, 2, 3, 10)
    extra.play(_shot(1, 3, first=1, ball=1))
    assert extra.shooter == 0 and extra.on_table == {2, 10}
    combination = _game(1, 2, 10)
    combination.play(_shot(2, first=1, ball=2))
    assert combination.shooter == 0 and combination.on_table == {1, 10}


@pytest.mark.parametrize("potted, called", [((10,), 10), ((1, 10), 1), ((2, 10), 10)])
def test_an_early_10_comes_back_and_never_wins(potted, called):
    game = _game(1, 2, 10)
    game.play(_shot(*potted, first=1, ball=called))
    assert not game.is_over and game.shooter == 0
    assert game.respot == (10,) and 10 in game.on_table


def test_the_10_with_the_last_other_ball_comes_back():
    for called in (9, 10):
        game = _game(9, 10)
        game.play(_shot(9, 10, first=9, ball=called))
        assert not game.is_over and game.on_table == {10} and game.shooter == 0


def test_the_10_last_wins_only_in_the_called_pocket():
    game = _game(10)
    game.play(_shot(10, first=10, ball=10))
    assert game.winner == 0
    game = _game(10)
    game.play(_shot(10, first=10, ball=10, pocket=0, into=2))
    assert not game.is_over and game.shooter == 1 and game.on_table == {10}


def test_on_the_break_nothing_is_called_and_the_10_comes_back():
    game = TenBallGame()
    game.play(ShotOutcome(first_ball_hit=1, potted=(10,)))
    assert not game.is_over and game.shooter == 0 and game.respot == (10,) and game.on_table == set(range(1, 11))
    assert game.push_out_available
    game.push_out(ShotOutcome(first_ball_hit=None, potted=(10, 4)))
    assert game.on_table == set(range(1, 11)) - {4} and game.respot == (10,)


def test_a_foul_brings_the_10_back():
    game = _game(10)
    game.play(_shot(10, 0, first=10, ball=10))
    assert not game.is_over and game.shooter == 1 and game.ball_in_hand and game.on_table == {10}


# ---- what the planner is told ----


def _result(after: dict, **pocket_of: int) -> ShotResult:
    balls = tuple(b.removeprefix("b") for b in pocket_of)
    return ShotResult(final_table=TableState({"white": (0.0, 0.0)} | after), potted_ball_ids=balls, first_ball_hit="1",
                      first_ball_hit_direction_deg=0.0, cue_ball_path=((0.0, 0.0),),
                      pockets_entered=tuple(pocket_of.values()), cushion_after_first_hit=True, cue_ball_hits=("1",))


def test_goal_wants_the_planned_ball_in_the_planned_pocket():
    goal = ten_ball_goal(_game(1, 2, 10))
    assert goal.is_success(_result({}, b1=4), 4)
    assert not goal.is_success(_result({}, b1=4), 5)
    both = _result({}, b1=3, b2=4)  # the 1 was meant for pocket 4, but the 2 went there
    assert goal.as_called(both, "2", 4) and not goal.as_called(both, "1", 4)


def test_goal_puts_an_early_10_back_and_plans_on_from_there():
    goal = ten_ball_goal(_game(1, 2, 10))
    result = _result({"2": (0.5, 0.2)}, b1=4, b10=0)
    assert goal.is_success(result, 4)
    after = goal.respot(result.final_table, result)
    assert after.positions["10"] == FOOT_SPOT
    assert goal.next_targets(result, after) == ["2"]
    assert goal.next_goal(result, after).targets == {"2"}


def test_goal_has_no_combination_onto_the_10():
    goal = ten_ball_goal(_game(1, 2, 10))
    table = TableState({"white": (0, 0), "1": (0.1, 0.1), "2": (0.3, 0.1), "10": (0.5, 0.1)})
    assert goal.combination_onto(table) == ["2"]
    assert ten_ball_goal(_game(1, 2, 10), in_order=True).combination_onto is None


# ---- the robot ----


class _DropsTheTenOnTheBreak:
    """A break that pots the 10 and nothing else; every later shot is really played."""

    def __init__(self, table: SimulatedPoolTable, after: dict):
        self.table, self.after = table, after

    def play(self, shot):
        if self.after is None:
            return self.table.play(shot)
        self.table.true_table, self.after = TableState(self.after), None


def test_robot_puts_the_10_back_after_the_break_and_clears_with_it_last():
    physics = PhysicsSimulator(POOL_TABLE)
    settings = PlannerSettings(
        uncertainty=Uncertainty(cue_arm=CueArmError(0.03, 0.02, 0.01), camera_error_m=0.0005), trust_simulation=True,
        speeds=(1.0, 2.0), heights=(-0.4, 0.0, 0.4), pot_options_to_try=3, trust_two_ahead_finalists=6)
    # Balls 3 to 8 "potted" too, so the run-out is short.
    after_break = {"white": (-0.3, 0.1), "1": (0.3, -0.3), "2": (-0.5, 0.3), "9": (0.8, 0.3)}
    table = SimulatedPoolTable(ten_ball_rack(random.Random(0)), physics, cue_arm_error=None, camera_error_m=0.0)

    class QuickBreak:
        def plan(self, rng):
            from mr147.interfaces.cue_arm import Shot
            from mr147.pool.break_shot import BreakPlan

            return BreakPlan((-0.7, 0.0), Shot(0.0, 8.0), 1.0, 1.0, 1.0)

    robot = PoolRobot(table, _DropsTheTenOnTheBreak(table, after_break), table, ShotPlanner(physics, settings), "ten",
                      QuickBreak())
    report = robot.run_rack()
    assert report.won, report.note
    assert report.balls_potted == 10  # the 10 on the break is not counted, the 10 at the end is
    assert not [b for b in table.true_table.positions if b != "white"]


def test_the_10_ball_break_drops_a_ball_on_most_tight_racks():
    physics = PhysicsSimulator(POOL_TABLE)
    plan = BreakPlanner(physics, "ten", BreakSettings(style="ten_ball", racks=6, confirm_racks=16)).plan(random.Random(0))
    assert abs(plan.cue_ball[1]) in {b[0] for b in TEN_BALL_BREAKS}
    assert plan.keeps_table >= 0.5  # 81% in the study with a perfect arm
