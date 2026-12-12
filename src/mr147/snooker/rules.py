"""The 147 sequence.

    red, black, red, black, ... (15 times)  -> 15 x (1 + 7) = 120
    yellow, green, brown, blue, pink, black -> 2 + 3 + 4 + 5 + 6 + 7 = 27
                                                                total 147

While reds are left (and for the black right after the last red) a potted
black is put back on its spot. There are no fouls, safeties or opponent here:
the robot pots exactly the ball on every time, or the break is over.

That is the strict 147 (`PerfectBreak()`). A real clearance (`PerfectBreak.clearance()`)
follows the normal rules instead: after a red, ANY colour may be potted (and is
respotted), and one shot may pot several reds (each scores 1). Clearing the table is
then the goal, whatever the score.

This module knows nothing about ball positions; only the order of play.
"""

from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum, auto

from mr147.snooker.balls import COLOURS_IN_CLEARANCE_ORDER, NUMBER_OF_REDS, POINTS, Colour


class BreakPhase(Enum):
    RED_ON = auto()  # must pot a red
    BLACK_ON = auto()  # just potted a red: must pot the black (any colour in a clearance); it is respotted
    CLEARING_COLOURS = auto()  # reds gone: pot the colours in order
    FINISHED = auto()  # 147!
    FAILED = auto()  # potted the wrong thing, or nothing


@dataclass
class PerfectBreak:
    reds_left: int = NUMBER_OF_REDS
    phase: BreakPhase = BreakPhase.RED_ON
    colours_cleared: int = 0  # how many of yellow..black are gone (in CLEARING_COLOURS)
    score: int = 0
    why_failed: str | None = None
    any_colour: bool = False  # after a red, any colour may be potted (not only the black)
    several_reds: bool = False  # one shot may pot more than one red

    @classmethod
    def starting_with(cls, reds_on_table: int, clearance: bool = False) -> "PerfectBreak":
        """Start a break with this many reds on the table (15 for a real 147)."""
        rules = dict(any_colour=clearance, several_reds=clearance)
        if reds_on_table == 0:
            return cls(reds_left=0, phase=BreakPhase.CLEARING_COLOURS, **rules)
        return cls(reds_left=reds_on_table, **rules)

    @classmethod
    def clearance(cls, reds_on_table: int = NUMBER_OF_REDS) -> "PerfectBreak":
        """Normal rules: any colour after a red, several reds in one shot are fine."""
        return cls.starting_with(reds_on_table, clearance=True)

    # ---- questions ---------------------------------------------------------------

    @property
    def is_over(self) -> bool:
        return self.phase in (BreakPhase.FINISHED, BreakPhase.FAILED)

    def ball_on(self) -> Colour | None:
        """The colour the robot must pot with the next shot (None once the break is over)."""
        if self.phase == BreakPhase.RED_ON:
            return Colour.RED
        if self.phase == BreakPhase.BLACK_ON:
            return Colour.BLACK
        if self.phase == BreakPhase.CLEARING_COLOURS:
            return COLOURS_IN_CLEARANCE_ORDER[self.colours_cleared]
        return None

    def balls_on(self) -> tuple[Colour, ...]:
        """Every colour the next shot may pot (one of them; several reds if allowed)."""
        if self.phase == BreakPhase.BLACK_ON and self.any_colour:
            return COLOURS_IN_CLEARANCE_ORDER
        ball_on = self.ball_on()
        return () if ball_on is None else (ball_on,)

    def ball_on_after_this_one(self) -> Colour | None:
        """The ball on once the current one is potted: what to play position for."""
        return self._after_potting_ball_on().ball_on()

    def colours_respotted_if_potted(self) -> set[Colour]:
        """Colours that go back on their spot if the next shot pots them."""
        if self.phase == BreakPhase.BLACK_ON:
            return set(self.balls_on())
        return set()

    def copy(self) -> "PerfectBreak":
        return replace(self)

    def best_possible_score(self) -> int:
        if self.phase == BreakPhase.FAILED:
            return self.score
        reds_and_blacks = self.reds_left * (POINTS[Colour.RED] + POINTS[Colour.BLACK])
        black_now = POINTS[Colour.BLACK] if self.phase == BreakPhase.BLACK_ON else 0
        colours = sum(POINTS[c] for c in COLOURS_IN_CLEARANCE_ORDER[self.colours_cleared :])
        return self.score + reds_and_blacks + black_now + colours

    # ---- updates -----------------------------------------------------------------

    def is_good_shot(self, potted: Counter, nominated: Colour | None = None) -> bool:
        """Does potting these (and nominating this colour, if given) keep the break going?"""
        if self.is_over:
            return False
        potted = +potted  # drop zero counts
        if self.phase == BreakPhase.RED_ON:
            reds = potted.get(Colour.RED, 0)
            only_reds = set(potted) == {Colour.RED}
            return only_reds and (reds == 1 or (self.several_reds and reds >= 1))
        if sum(potted.values()) != 1:
            return False
        (colour,) = potted
        return colour in self.balls_on() and (nominated is None or nominated == colour)

    def record_shot(self, potted: Counter, nominated: Colour | None = None) -> None:
        """Update the break after a shot, given the colours it potted.

        nominated: in a clearance, the colour the robot played for (the ball it hit first).
        """
        if self.is_over:
            raise RuntimeError(f"the break is already over ({self.phase.name})")

        if not self.is_good_shot(potted, nominated):
            what_went = ", ".join(f"{n} {c}" for c, n in potted.items() if n) or "nothing"
            wanted = " or ".join(str(c) for c in self.balls_on())
            self.phase = BreakPhase.FAILED
            self.why_failed = f"needed exactly one {wanted}, potted {what_went}"
            return

        colour = next(iter(+potted))
        nxt = self._after_potting(colour, potted[colour])
        self.reds_left = nxt.reds_left
        self.phase = nxt.phase
        self.colours_cleared = nxt.colours_cleared
        self.score = nxt.score

    def after(self, potted: Counter, nominated: Colour | None = None) -> "PerfectBreak":
        """A copy of the break after a shot that potted these (self is unchanged)."""
        nxt = self.copy()
        nxt.record_shot(potted, nominated)
        return nxt

    def _after_potting_ball_on(self) -> "PerfectBreak":
        """What the break looks like after the ball on is potted (self is unchanged)."""
        ball_on = self.ball_on()
        if ball_on is None:
            return self
        return self._after_potting(ball_on, 1)

    def _after_potting(self, colour: Colour, how_many: int) -> "PerfectBreak":
        score = self.score + POINTS[colour] * how_many

        if self.phase == BreakPhase.RED_ON:
            return replace(self, reds_left=self.reds_left - how_many, phase=BreakPhase.BLACK_ON, score=score)

        if self.phase == BreakPhase.BLACK_ON:
            next_phase = BreakPhase.RED_ON if self.reds_left > 0 else BreakPhase.CLEARING_COLOURS
            return replace(self, phase=next_phase, score=score)

        # CLEARING_COLOURS
        cleared = self.colours_cleared + 1
        all_gone = cleared == len(COLOURS_IN_CLEARANCE_ORDER)
        return replace(
            self,
            reds_left=0,
            phase=BreakPhase.FINISHED if all_gone else BreakPhase.CLEARING_COLOURS,
            colours_cleared=cleared,
            score=score,
        )
