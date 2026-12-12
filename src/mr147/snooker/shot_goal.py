"""What a snooker shot must do, for the shot planner.

In a 147 a shot succeeds only if the cue ball hits the ball on first, exactly
one ball on goes in, and the cue ball stays on the table.
"""

from collections import Counter
from collections.abc import Iterable

from mr147.physics import ShotResult
from mr147.shot_planner.shot_goal import ShotGoal
from mr147.snooker.balls import CUE_BALL, Colour, colour_of
from mr147.snooker.rules import BreakPhase, PerfectBreak
from mr147.snooker.table import respot_position
from mr147.table_memory.table_state import TableState


def snooker_goal(
    table: TableState,
    ball_on: Colour,
    next_ball_on: Colour | None,
    respotted_colours: Iterable[Colour] = (),
) -> ShotGoal:
    respotted = frozenset(respotted_colours)

    def is_success(result: ShotResult, pocket: int) -> bool:
        if result.first_ball_hit is None or colour_of(result.first_ball_hit) != ball_on:
            return False
        if len(result.potted_ball_ids) != 1 or colour_of(result.potted_ball_ids[0]) != ball_on:
            return False
        return CUE_BALL.value in result.final_table.positions

    def respot(table_after: TableState, result: ShotResult) -> TableState:
        for ball_id in result.potted_ball_ids:
            colour = colour_of(ball_id)
            if colour in respotted:
                spot = respot_position(colour, table_after.positions_except(colour.value))
                table_after = table_after.with_ball_at(colour.value, spot)
        return table_after

    def next_targets(result: ShotResult, table_after: TableState) -> list[str] | None:
        return None if next_ball_on is None else table_after.ball_ids(next_ball_on)

    def balls_to_clear(table_after: TableState) -> list[str]:
        return table_after.ball_ids(Colour.RED)  # the colours sit on their spots: only reds get tied up

    return ShotGoal(frozenset(table.ball_ids(ball_on)), is_success, next_targets, respot, balls_to_clear)


def break_goal(rules: PerfectBreak, table: TableState, combinations: bool = True) -> ShotGoal:
    """What the next shot of this break must do, straight from the rules (any break, any phase).

    Knows the shot after too (next_goal), so the planner can look two balls ahead, and in a
    clearance (PerfectBreak.clearance()) lets it choose which colour to take after a red.
    With `combinations`, a red may be potted off another red.
    """
    balls_on = rules.balls_on()
    targets = frozenset(b for colour in balls_on for b in table.ball_ids(colour))
    respotted = rules.colours_respotted_if_potted()

    def potted_colours(result: ShotResult) -> Counter:
        return Counter(colour_of(b) for b in result.potted_ball_ids)

    def nominated(result: ShotResult) -> Colour | None:
        return None if result.first_ball_hit is None else colour_of(result.first_ball_hit)

    def is_success(result: ShotResult, pocket: int) -> bool:
        first = nominated(result)
        if first is None or first not in balls_on:
            return False
        if CUE_BALL.value not in result.final_table.positions:
            return False
        return rules.is_good_shot(potted_colours(result), first if rules.phase != BreakPhase.RED_ON else None)

    def rules_after(result: ShotResult) -> PerfectBreak:
        return rules.after(potted_colours(result), nominated(result) if rules.phase != BreakPhase.RED_ON else None)

    def respot(table_after: TableState, result: ShotResult) -> TableState:
        for ball_id in result.potted_ball_ids:
            colour = colour_of(ball_id)
            if colour in respotted:
                spot = respot_position(colour, table_after.positions_except(colour.value))
                table_after = table_after.with_ball_at(colour.value, spot)
        return table_after

    def next_targets(result: ShotResult, table_after: TableState) -> list[str] | None:
        after = rules_after(result)
        if after.is_over:
            return None
        return [b for colour in after.balls_on() for b in table_after.ball_ids(colour)]

    def next_goal(result: ShotResult, table_after: TableState) -> ShotGoal | None:
        after = rules_after(result)
        return None if after.is_over else break_goal(after, table_after, combinations)

    def balls_to_clear(table_after: TableState) -> list[str]:
        return table_after.ball_ids(Colour.RED)

    def combination_onto(table_now: TableState) -> list[str]:
        return table_now.ball_ids(Colour.RED)  # a red off a red (any red potted counts)

    use_combinations = combinations and rules.phase == BreakPhase.RED_ON
    return ShotGoal(
        targets, is_success, next_targets, respot, balls_to_clear,
        combination_onto=combination_onto if use_combinations else None, next_goal=next_goal,
    )
