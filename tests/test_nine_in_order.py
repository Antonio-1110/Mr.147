"""9-ball "every ball in order": only the ball on may drop, so the 9 goes last."""

from mr147.physics import ShotResult
from mr147.pool import NineBallGame
from mr147.pool.shot_goals import nine_ball_goal
from mr147.table_memory import TableState

AFTER = TableState({"white": (0.0, 0.0), "2": (0.5, 0.2)})


def _potted(*balls: str, first: str = "1") -> ShotResult:
    return ShotResult(final_table=AFTER, potted_ball_ids=balls, first_ball_hit=first,
                      first_ball_hit_direction_deg=0.0, cue_ball_path=((0.0, 0.0),), pockets_entered=(0,) * len(balls),
                      cushion_after_first_hit=True, cue_ball_hits=(first,))


def test_in_order_allows_only_the_ball_on():
    game = NineBallGame(on_table={1, 2, 9}, is_break=False)
    goal = nine_ball_goal(game, in_order=True)
    assert goal.is_success(_potted("1"), 0)
    assert not goal.is_success(_potted("1", "2"), 0)  # an extra ball: out of order
    assert not goal.is_success(_potted("9"), 0)  # 9 off the 1: a win normally, not in order


def test_normal_rules_still_win_on_an_early_nine():
    game = NineBallGame(on_table={1, 2, 9}, is_break=False)
    assert nine_ball_goal(game).is_success(_potted("9"), 0)


def test_in_order_plans_no_combinations_and_passes_it_on():
    game = NineBallGame(on_table={1, 2, 9}, is_break=False)
    goal = nine_ball_goal(game, in_order=True)
    assert goal.combination_onto is None
    following = goal.next_goal(_potted("1"), AFTER)
    assert following is not None and following.combination_onto is None
    assert not following.is_success(_potted("2", "9", first="2"), 0)


def test_the_nine_last_wins_in_order():
    game = NineBallGame(on_table={9}, is_break=False)
    assert nine_ball_goal(game, in_order=True).is_success(_potted("9", first="9"), 0)
