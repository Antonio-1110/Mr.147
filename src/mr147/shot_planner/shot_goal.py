"""ShotGoal: what a shot has to do. This is the only game-specific input to the planner.

Each game builds its own from its rules:

    mr147.snooker.shot_goal.snooker_goal(...)        pot the ball on (the 147 sequence)
    mr147.pool.shot_goals.eight_ball_goal(game)      8-ball
    mr147.pool.shot_goals.nine_ball_goal(game)       9-ball
    mr147.pool.shot_goals.ten_ball_goal(game)        10-ball
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from mr147.physics import ShotResult
from mr147.table_memory.table_state import TableState


def _no_respots(table_after: TableState, result: ShotResult) -> TableState:
    return table_after


@dataclass(frozen=True)
class ShotGoal:
    """
    targets:      ids of the balls we try to pot with this shot
    is_success:   (result, pocket aimed at) -> did the shot do its job?
                  E.g. snooker: exactly the ball on went in. Pool: no foul and we keep the table.
    next_targets: (result, table after) -> ids of the balls we could pot next, to judge
                  where the cue ball stopped. None means there is no next ball.
    respot:       (table after, result) -> the table once the referee has put balls back
    balls_to_clear: (table after) -> ids of the balls still to be cleared later, used to
                  score how open the table is (see table_openness.py). None = don't care.
    combination_onto: (table) -> balls worth potting off a target (a combination shot).
                  None = the game doesn't want combinations planned.
    next_goal:    (result, table after) -> the goal of the shot after this one, so the
                  planner can look two balls ahead (where must the cue ball stop on the
                  next shot?). None from the call = no next shot (the game is won).
                  None as the field = the game can't say; the planner looks one ball ahead.
    shots_left:   how many shots it takes to finish from here, this one included, when each
                  pots one ball. A planner with a perfect arm plays the last few out in full
                  before choosing. None = the game doesn't say.
    called_shots: the ball we mean to pot must drop in the pocket we aim it at (10-ball).
    is_fair_hit:  (result) -> was it a legal shot even though nothing went in? Used when
                  there is no pot and the planner only has to escape a snooker. None =
                  the cue ball hits one of `targets` first, stays on the table, and
                  nothing but targets goes down.
    """

    targets: frozenset[str]
    is_success: Callable[[ShotResult, int], bool]
    next_targets: Callable[[ShotResult, TableState], Iterable[str] | None]
    respot: Callable[[TableState, ShotResult], TableState] = _no_respots
    balls_to_clear: Callable[[TableState], Iterable[str]] | None = None
    combination_onto: Callable[[TableState], Iterable[str]] | None = None
    next_goal: "Callable[[ShotResult, TableState], ShotGoal | None] | None" = None
    shots_left: int | None = None
    called_shots: bool = False

    def as_called(self, result: ShotResult, ball: str, pocket: int) -> bool:
        """False if this game calls its shots and `ball` did not drop in `pocket`."""
        return not self.called_shots or (ball, pocket) in zip(result.potted_ball_ids, result.pockets_entered)
    is_fair_hit: Callable[[ShotResult], bool] | None = None
