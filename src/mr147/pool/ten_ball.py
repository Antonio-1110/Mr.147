"""10-ball rules (World Pool-Billiard Association rules, September 2025, slightly simplified).

Balls 1 to 10. Fouls, ball in hand, three fouls and the push out are as in 9-ball
(nine_ball.py). What is different:
  * Every shot after the break is called: one ball, one pocket. You keep shooting only
    if that ball drops in that pocket. Extra balls that drop stay down.
  * The 10 only wins as the last ball. Dropped any earlier, the break included, it is
    put back on the foot spot; if the called ball dropped too, you carry on.
  * On the break nothing is called: any ball that drops keeps you at the table.

When the called shot is missed but another ball drops, the opponent may hand the
table back. The robot plays alone, so here the turn simply passes.
"""

from dataclasses import dataclass, field
from typing import ClassVar

from mr147.pool.balls import TEN_BALL
from mr147.pool.nine_ball import NineBallGame
from mr147.pool.shot import ShotOutcome


@dataclass
class TenBallGame(NineBallGame):
    money_ball: ClassVar[int] = TEN_BALL

    on_table: set[int] = field(default_factory=lambda: set(range(1, 11)))

    def _after_legal_shot(self, outcome: ShotOutcome, was_break: bool) -> None:
        potted = outcome.object_balls_potted
        made = bool(potted) if was_break else outcome.made_the_call
        if TEN_BALL in potted:
            if made and not was_break and potted == (TEN_BALL,) and not self.on_table:
                self.winner, self.why_over = self.shooter, f"player {self.shooter} potted the 10"
                return
            self._put_back_the_money_ball()
        if not made:
            self.shooter = 1 - self.shooter
