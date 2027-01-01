"""Chinese 8-ball (heyball) rules: 8-ball with a few differences.

From the WPA/IHPA "Heyball rules of play" (rev. 2024). What differs from mr147.pool.eight_ball:

  * Break: the cue ball starts behind the head string and within 16 cm of a long
    cushion (never from the middle). The break must score 4 points: one for every ball
    sent back over the head string and one for every ball potted (a ball that crosses
    and then drops scores 2). Fewer is an illegal break, even if a ball dropped.
  * Open table: the group of the ball hit FIRST decides. Potting a ball of that group
    makes it yours; potting only a ball of the other group doesn't count.
  * No calls: the 8 may go in any pocket.

Simplified: an illegal break is a foul (the real rule lets the opponent choose between
playing on and a new rack).
"""

from dataclasses import dataclass, replace

from mr147.physics import ShotResult
from mr147.pool.balls import Group, group_of
from mr147.pool.eight_ball import EightBallGame
from mr147.pool.shot import ShotOutcome
from mr147.pool.table import HEAD_STRING_X, TABLE_WIDTH

BREAK_POINTS_NEEDED = 4
BREAK_AREA_WIDTH = 0.16  # metres from the long cushion
MIN_BREAK_Y = TABLE_WIDTH / 2 - BREAK_AREA_WIDTH  # the cue ball's |y| on the break is at least this


def break_points(result: ShotResult) -> int:
    """Balls sent back over the head string + balls potted (cue ball not counted)."""
    crossed = sum(x <= HEAD_STRING_X for x in result.lowest_x.values())
    return crossed + sum(b != "white" for b in result.potted_ball_ids)


@dataclass
class ChineseEightBallGame(EightBallGame):
    must_call_eight = False

    def _foul(self, outcome: ShotOutcome) -> str | None:
        if self.is_break and outcome.break_points is not None:  # points replace the "4 balls to a cushion" test
            outcome = replace(outcome, balls_to_cushion_on_break=4)
        foul = super()._foul(outcome)
        if (foul is None and self.is_break and outcome.break_points is not None
                and outcome.break_points < BREAK_POINTS_NEEDED):
            return f"illegal break: {outcome.break_points} of {BREAK_POINTS_NEEDED} points"
        return foul

    def _group_won(self, outcome: ShotOutcome) -> Group | None:
        group = group_of(outcome.first_ball_hit) if outcome.first_ball_hit is not None else None
        return group if any(group_of(b) == group for b in outcome.object_balls_potted) else None
