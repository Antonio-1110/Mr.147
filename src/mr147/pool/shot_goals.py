"""What a pool shot must do, for the shot planner.

The rules decide. For each simulated shot we replay the outcome on a copy of
the game: the shot is good if it isn't a foul and we either keep the table or
win. So everything the rules know (groups, calling the 8, lowest ball first,
the 9 off a combination) is used automatically.

The planner looks for direct pots of the balls we may hit first and, in 9-ball and
10-ball, combinations (hit the lowest ball into another one, best of all into the 9).
It doesn't plan safeties: the robot is meant to clear the rack in one visit.
"""

import copy

from mr147.physics import ShotResult
from mr147.pool.balls import EIGHT_BALL, TEN_BALL, Group, ball_id, number_of
from mr147.pool.chinese_eight_ball import break_points
from mr147.pool.eight_ball import EightBallGame
from mr147.pool.nine_ball import NineBallGame
from mr147.pool.shot import ShotOutcome
from mr147.pool.table import respot_position
from mr147.pool.ten_ball import TenBallGame
from mr147.shot_planner.shot_goal import ShotGoal
from mr147.table_memory.table_state import TableState

PoolGame = EightBallGame | NineBallGame  # 10-ball is a kind of NineBallGame


def outcome_of(result: ShotResult, called_pocket: int | None = None, called_ball: int | None = None) -> ShotOutcome:
    """Turn a simulator result into what the pool rules need.

    Pocket numbers are the simulator's (PhysicsSimulator.pockets), for the call and the result alike.
    """
    return ShotOutcome(
        first_ball_hit=None if result.first_ball_hit is None else number_of(result.first_ball_hit),
        potted=tuple(number_of(b) for b in result.potted_ball_ids),
        pockets={number_of(b): p for b, p in zip(result.potted_ball_ids, result.pockets_entered)},
        cushion_after_contact=result.cushion_after_first_hit,
        called_pocket=called_pocket,
        break_points=break_points(result),  # only a Chinese 8-ball break looks at it
        called_ball=called_ball,
    )


def _call_for(result: ShotResult, pocket: int | None) -> tuple[int | None, int | None]:
    """10-ball: the (ball, pocket) a simulated shot counts as having called: a ball that dropped into
    `pocket` (None = any pocket), the 10 only if nothing else did.

    The planner itself checks that it is the ball it meant to pot (ShotGoal.called_shots).
    """
    dropped = [(number_of(b), p) for b, p in zip(result.potted_ball_ids, result.pockets_entered)
               if b != "white" and pocket in (None, p)]
    return min(dropped, key=lambda call: call[0] == TEN_BALL, default=(None, None))


def _legal_first_balls(game: PoolGame) -> frozenset[int]:
    if isinstance(game, NineBallGame):
        return frozenset({game.ball_on()} if game.on_table else ())  # none: a misread ball was counted as gone
    return game.legal_first_balls()


def _goal(game: PoolGame, combinations: bool = False, in_order: bool = False) -> ShotGoal:
    shooter = game.shooter
    ball_on = game.ball_on() if isinstance(game, NineBallGame) else None
    ten_ball = isinstance(game, TenBallGame)

    def game_after(result: ShotResult, pocket: int | None) -> PoolGame:
        after = copy.deepcopy(game)
        ball = None
        if ten_ball:
            ball, pocket = _call_for(result, pocket)
        after.play(outcome_of(result, called_pocket=pocket, called_ball=ball))
        return after

    def is_success(result: ShotResult, pocket: int) -> bool:
        if in_order and ball_on is not None:
            # Every ball in order: only the ball on may drop (no 9 off a combination, no extra balls).
            if [number_of(b) for b in result.potted_ball_ids if b != "white"] != [ball_on]:
                return False
        after = game_after(result, pocket)
        if after.last_foul is not None:
            return False
        return after.winner == shooter if after.is_over else after.shooter == shooter

    def next_targets(result: ShotResult, table_after: TableState) -> list[str] | None:
        after = game_after(result, None)
        if after.is_over:
            return None
        return [ball_id(n) for n in _legal_first_balls(after) if ball_id(n) in table_after.positions]

    def balls_to_clear(table_after: TableState) -> list[str]:
        if isinstance(game, EightBallGame) and not game.table_is_open:  # not the other player's balls
            mine = game.groups[shooter].balls | {EIGHT_BALL}
            return [b for b in table_after.positions if number_of(b) in mine]
        return [b for b in table_after.positions if b != "white"]

    targets = frozenset(ball_id(n) for n in _legal_first_balls(game))

    def combination_onto(table: TableState) -> list[str]:
        if isinstance(game, EightBallGame):  # one of ours off another of ours; never the 8
            return [b for b in table.positions if b in targets and number_of(b) != EIGHT_BALL]
        # Any ball potted on a legal shot counts in 9-ball, so any ball is worth a combination.
        # Except the 10 in 10-ball: dropped early it only comes back.
        not_worth_it = {"white", ball_id(TEN_BALL)} if ten_ball else {"white"}
        return [b for b in table.positions if b not in not_worth_it and b not in targets]

    def put_ten_back(table_after: TableState, result: ShotResult) -> TableState:
        for ball in game_after(result, None).respot:
            spot = respot_position(list(table_after.positions.values()))
            table_after = table_after.with_ball_at(ball_id(ball), spot)
        return table_after

    def next_goal(result: ShotResult, table_after: TableState) -> ShotGoal | None:
        after = game_after(result, None)
        if after.is_over or after.shooter != shooter or not after.on_table:
            return None
        return _goal(after, combinations, in_order)

    shots_left = None
    if isinstance(game, EightBallGame) and not game.table_is_open:  # our balls, then the 8
        shots_left = len(game.balls_left_for(shooter)) + 1

    return ShotGoal(
        targets, is_success, next_targets, balls_to_clear=balls_to_clear,
        combination_onto=combination_onto if combinations and not in_order else None, next_goal=next_goal,
        shots_left=shots_left,
        called_shots=ten_ball, **({"respot": put_ten_back} if ten_ball else {}),
    )


def eight_ball_goal(game: EightBallGame, combinations: bool = True) -> ShotGoal:
    """Pot one of your own balls (or the 8 into the pocket we aim at) and keep the table.
    A combination is one of your balls potted off another of yours."""
    return _goal(game, combinations)


def eight_ball_goals_by_group(game: EightBallGame, combinations: bool = True) -> list[ShotGoal]:
    """Open table: one goal for taking solids and one for taking stripes (groups with balls left)."""
    goals = []
    for group in Group:
        if group.balls & game.on_table:
            taken = copy.deepcopy(game)
            taken.groups = {game.shooter: group, 1 - game.shooter: group.other}
            goals.append(_goal(taken, combinations))
    return goals


def nine_ball_goal(game: NineBallGame, combinations: bool = True, in_order: bool = False) -> ShotGoal:
    """Pot the lowest ball, or any ball off it (a combination; the 9 wins), and keep the table.

    in_order: run every ball in order instead: each shot must pot the lowest ball and nothing
    else, so the 9 only drops last (no combinations, no early 9).
    """
    return _goal(game, combinations, in_order)


def ten_ball_goal(game: TenBallGame, combinations: bool = True, in_order: bool = False) -> ShotGoal:
    """Pot the lowest ball, or another ball off it, into the pocket we aim at; the 10 last.

    in_order: as in nine_ball_goal, only the lowest ball may drop.
    """
    return _goal(game, combinations, in_order)
