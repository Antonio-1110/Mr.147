"""Snooker clearance: any colour after a red, several reds at once, respots, and the
planner goal that knows the next shot (for looking two balls ahead)."""

from collections import Counter

import pytest

from mr147.snooker.balls import COLOURS_IN_CLEARANCE_ORDER, Colour
from mr147.snooker.rules import BreakPhase, PerfectBreak
from mr147.snooker.table import BALL_DIAMETER, SPOTS, respot_position


def test_a_clearance_allows_any_colour_after_a_red_and_respots_it():
    rules = PerfectBreak.clearance(2)
    rules.record_shot(Counter({Colour.RED: 1}))
    assert set(rules.balls_on()) == set(COLOURS_IN_CLEARANCE_ORDER)
    assert rules.colours_respotted_if_potted() == set(COLOURS_IN_CLEARANCE_ORDER)
    rules.record_shot(Counter({Colour.BLUE: 1}), nominated=Colour.BLUE)
    assert rules.phase == BreakPhase.RED_ON and rules.score == 6


def test_a_clearance_allows_two_reds_in_one_shot():
    rules = PerfectBreak.clearance(3)
    rules.record_shot(Counter({Colour.RED: 2}))
    assert rules.reds_left == 1 and rules.score == 2 and rules.phase == BreakPhase.BLACK_ON


@pytest.mark.parametrize("potted, nominated", [
    (Counter({Colour.BLUE: 1}), Colour.PINK),  # potted a colour other than the one played for
    (Counter({Colour.BLUE: 1, Colour.PINK: 1}), None),  # two colours
    (Counter({Colour.RED: 1}), None),  # a red when a colour is on
])
def test_a_clearance_still_fails_on_the_wrong_colour(potted, nominated):
    rules = PerfectBreak.clearance(3)
    rules.record_shot(Counter({Colour.RED: 1}))
    rules.record_shot(potted, nominated)
    assert rules.phase == BreakPhase.FAILED


def test_the_strict_147_still_wants_the_black():
    rules = PerfectBreak()
    rules.record_shot(Counter({Colour.RED: 1}))
    assert rules.balls_on() == (Colour.BLACK,)
    assert not rules.is_good_shot(Counter({Colour.PINK: 1}))


def test_a_clearance_of_15_reds_takes_36_shots_and_ends_on_the_black():
    rules = PerfectBreak.clearance()
    shots = 0
    while not rules.is_over:
        colour = rules.balls_on()[0]  # yellow after each red: the lowest clearance
        rules.record_shot(Counter({colour: 1}), nominated=colour)
        shots += 1
    assert rules.phase == BreakPhase.FINISHED and shots == 36
    assert rules.score == 15 * 3 + 27


def test_respot_goes_to_own_spot_then_highest_free_spot():
    assert respot_position(Colour.PINK, []) == SPOTS[Colour.PINK]
    pink_spot_taken = [SPOTS[Colour.PINK]]
    assert respot_position(Colour.PINK, pink_spot_taken) == SPOTS[Colour.BLACK]
    assert respot_position(Colour.BLUE, [SPOTS[Colour.BLUE]]) == SPOTS[Colour.BLACK]


def test_respot_with_every_spot_taken_goes_on_the_centre_line_towards_the_top():
    taken = list(SPOTS.values())
    x, y = respot_position(Colour.BLACK, taken)
    assert y == SPOTS[Colour.BLACK][1] and x > SPOTS[Colour.BLACK][0]
    assert all(((x - a) ** 2 + (y - b) ** 2) ** 0.5 >= BALL_DIAMETER for a, b in taken)


def test_break_goal_knows_the_next_shot():
    from mr147.physics import PhysicsSimulator
    from mr147.shot_planner import PlannerSettings, ShotPlanner
    from mr147.snooker.shot_goal import break_goal
    from mr147.table_memory.table_state import TableState

    # One red over the corner pocket, a colour on its spot, the cue ball behind the red.
    table = TableState({"red_01": (1.60, 0.70), "white": (1.20, 0.30), "black": SPOTS[Colour.BLACK],
                        "pink": SPOTS[Colour.PINK]})
    rules = PerfectBreak.clearance(1)
    goal = break_goal(rules, table)
    assert goal.targets == {"red_01"} and goal.next_goal is not None and goal.combination_onto is not None

    physics = PhysicsSimulator()
    settings = PlannerSettings(trust_simulation=True, pot_options_to_try=2, speeds=(1.0, 2.0),
                               heights=(-0.3, 0.3), trust_two_ahead_finalists=4, wide_search_when_stuck=False)
    plan = ShotPlanner(physics, settings).plan_for(table, goal)
    assert plan is not None and plan.target == "red_01"
    result = physics.simulate(table, plan.shot)
    assert goal.is_success(result, plan.pocket)
    after = goal.respot(result.final_table, result)
    next_goal = goal.next_goal(result, after)
    assert next_goal is not None and next_goal.targets == {"black", "pink"}  # any colour after the last red
    assert next_goal.combination_onto is None  # no colour combinations


def test_a_ball_left_outside_the_cushions_counts_as_potted_and_escaped():
    from mr147.physics import PhysicsSimulator
    from mr147.snooker.table import TABLE_LENGTH, TABLE_WIDTH

    physics = PhysicsSimulator()
    # Where frame 400 left the brown: 17 cm past the long cushion, by a corner pocket.
    positions = {"white": (0.0, 0.3), "brown": (-1.68, -1.06), "black": (0.5, 0.0)}
    assert physics._escaped(positions) == ["brown"]
    in_the_jaws = {"pink": (TABLE_LENGTH / 2 + 0.03, TABLE_WIDTH / 2 + 0.03)}
    assert physics._escaped(in_the_jaws) == []
