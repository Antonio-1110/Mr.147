"""TableMemory: decide whether to believe vision, and remember what's been potted.

Every frame from vision is checked before we believe it:

  1. Each detection is sane: confident enough, on the table, not overlapping
     another ball, at most one of each colour (pool: one of each number), never
     more reds than can be left.
  2. Balls only ever leave the table. A ball that "appears" is a vision mistake.
  3. The balls that disappeared are exactly what the shot was meant to pot.
     A red that vanished unexpectedly is probably hidden, not potted.
  4. A colour that is respotted is back on its spot.

If any check fails, the frame is rejected with a ViewRequest saying why, and
the robot asks vision for a better look. Memory is only changed by frames that
pass (or when the caller explicitly decides to trust the camera).

A known blind spot: if the black is potted and respotted between two frames,
the camera sees no change. We count it as potted only if the shot was meant to
pot it and it is now sitting on its spot.

The same checks work for snooker and pool: TableMemory(balls=POOL_BALLS) for
pool (see ball_sets.py). Pool balls are named "1".."15" and "white".
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from mr147.interfaces.vision import DetectionFrame, ViewRequest
from mr147.snooker.balls import Colour
from mr147.snooker.table import Position, distance
from mr147.table_memory.ball_sets import SNOOKER_BALLS, BallSet
from mr147.table_memory.table_state import TableState


@dataclass(frozen=True)
class PotRecord:
    colour: Colour | str  # the ball's name (pool: its number)
    shot_number: int  # 0 = already gone before we first looked at the table


@dataclass(frozen=True)
class FrameCheck:
    """The verdict on one frame from vision."""

    accepted: bool
    table: TableState | None = None  # the table we now believe in (if accepted)
    potted: Counter = field(default_factory=Counter)  # colours potted since last frame
    view_request: ViewRequest | None = None  # what to look at again (if rejected)
    came_back: Counter = field(default_factory=Counter)  # wrongly counted as potted before: plainly still there
    never_there: Counter = field(default_factory=Counter)  # potted earlier: another ball had been taken for it


@dataclass
class MemorySettings:
    min_confidence: float = 0.5
    off_table_slack: float = 0.01  # metres of measurement error we allow at the cushions
    duplicate_distance: float | None = None  # two balls this close = seen twice (default 0.85 ball widths)
    # A ball we had counted as potted is seen, and the picture itself (not what memory expected) is
    # at least this sure of its number: then memory was wrong, it had only been out of sight.
    sure_it_is_back: float = 0.9
    # A ball that hasn't moved, but is now read (at least this surely) as one we thought was gone.
    sure_of_new_name: float = 0.6
    not_moved: float = 0.015  # metres
    on_spot_tolerance: float = 0.015  # metres: how close a respotted colour must be


class TableMemory:
    def __init__(self, settings: MemorySettings | None = None, balls: BallSet = SNOOKER_BALLS):
        self.settings = settings or MemorySettings()
        self.balls = balls
        if self.settings.duplicate_distance is None:
            self.settings.duplicate_distance = 0.85 * balls.ball_diameter
        self.table: TableState | None = None  # the latest table we believe in
        self.history: list[TableState] = []
        self.pot_records: list[PotRecord] = []
        self.shots_played = 0
        # Known to be on the table, but not found in the first look (hidden in the rack).
        self.not_found_yet: Counter = Counter()

    # ---- questions ---------------------------------------------------------------

    def colours_on_table(self) -> Counter:
        return self.table.count_by_colour() + self.not_found_yet if self.table else Counter()

    def in_play(self) -> list[str] | None:
        """Names of the balls that can still be on the table (with repeats), for vision.

        Balls only leave the table, except colours that get respotted. None before
        the first look, when anything is possible.
        """
        if self.table is None:
            return list(self.balls.full_set.elements()) if self.balls.start_known else None
        counts = Counter({str(k): v for k, v in self.colours_on_table().items()})
        for name in self.balls.spots:  # respotted colours can come back
            if name != self.balls.many:
                counts[str(name)] = max(counts[str(name)], 1)
        return list(counts.elements())

    def number_potted(self, colour: Colour | str | None = None) -> int:
        """How many balls (of this colour, or in total) have been potted so far."""
        return sum(1 for record in self.pot_records if colour is None or record.colour == colour)

    # ---- updates -----------------------------------------------------------------

    def first_look(self, frame: DetectionFrame, *, trust_camera: bool = False, racked: bool = False) -> FrameCheck:
        """The first frame of the break. Any ball not seen counts as potted earlier.

        racked: the balls are racked for the break, and the game says which ones (9-ball: 1 to 9).
        A ball hidden behind the others is still there, and there is nothing to walk round for.
        """
        if racked and self.balls.start_known:
            self._save(frame, Counter(), shot_number=0)
            self.not_found_yet = self.balls.full_set - self.table.count_by_colour()
            return FrameCheck(accepted=True, table=self.table)
        reasons, look_closer = self._problems_with_detections(frame)
        if reasons and not trust_camera:
            return _reject(reasons, look_closer, self._unclear(frame))

        already_gone = self.balls.full_set - _count_colours(frame)

        self._save(frame, already_gone, shot_number=0)
        return FrameCheck(accepted=True, table=self.table, potted=already_gone)

    def after_shot(
        self,
        frame: DetectionFrame,
        *,
        planned_pots: Iterable[Colour | str] | None,
        respotted_colours: Iterable[Colour | str] = (),
        trust_camera: bool = False,
    ) -> FrameCheck:
        """Check the frame taken after a shot.

        planned_pots:      colours the shot was meant to pot (None = don't check).
        respotted_colours: colours that get put back on their spot if potted.
        trust_camera:      save the frame even if checks fail. Use this when several
                           better views all agree: then the shot really did
                           something other than planned.
        """
        assert self.table is not None, "call first_look() before after_shot()"
        before = self.colours_on_table()
        now = _count_colours(frame)
        potted = before - now  # Counter subtraction keeps only the positive part

        # Balls only ever leave the table.
        appeared = now - before
        came_back = Counter({c: n for c, n in appeared.items() if self._plainly_there(frame, c)})
        appeared -= came_back
        # A ball that lies where another one lay is that same ball: it had the wrong name.
        renamed = self._renamed(frame, appeared, potted) if self.balls.many is None else {}
        came_back += Counter(renamed.keys())
        appeared -= Counter(renamed.keys())
        potted -= Counter(renamed.values())
        reasons, look_closer = self._problems_with_detections(frame, came_back)
        for colour, count in appeared.items():
            reasons.append(f"{count} more {colour} than can be on the table")
            look_closer += [d.position for d in frame.detections if d.colour == colour]

        # Respotted colours: the camera can't see they were potted, only that they're back.
        planned = Counter(planned_pots) if planned_pots is not None else None
        for colour in respotted_colours:
            if potted[colour]:
                reasons.append(f"{colour} was potted but is not back on its spot yet")
                look_closer.append(self.balls.spots[colour])
            elif planned and planned[colour] and self._is_on_its_spot(frame, colour):
                potted[colour] += 1

        if planned is not None and potted != planned:
            reasons.append(f"expected to pot {_describe(planned)}, but {_describe(potted)} went")
            surprises = (potted - planned) + (planned - potted)
            for colour in surprises:
                look_closer += [self.table.positions[i] for i in self.table.ball_ids(colour)]

        if reasons and not trust_camera:
            return _reject(reasons, look_closer, self._unclear(frame, came_back), self.in_play())

        self.shots_played += 1
        if trust_camera:
            came_back += appeared
        self.pot_records = [r for r in self.pot_records if not came_back[r.colour]]
        never_there = Counter(renamed.values())
        self.pot_records += [PotRecord(ball, self.shots_played) for ball in never_there]
        self._save(frame, potted, shot_number=self.shots_played)
        return FrameCheck(accepted=True, table=self.table, potted=potted, came_back=came_back, never_there=never_there)

    def refine(self, frame: DetectionFrame, max_move: float = 0.03) -> TableState:
        """Better positions from a closer look at a table that hasn't moved.

        Only balls seen again under the same name, within `max_move` of where we had
        them, are moved. Nothing is added or removed: what is on the table was
        settled by the last check.
        """
        assert self.table is not None, "call first_look() before refine()"
        if self.balls.many is not None:  # snooker reds share a name: not handled here
            return self.table
        positions = dict(self.table.positions)
        for d in frame.detections:
            name = str(d.colour)
            if name in positions and distance(positions[name], d.position) <= max_move:
                positions[name] = d.position
        self.table = TableState(positions)
        self.history[-1] = self.table
        return self.table

    # ---- helpers -----------------------------------------------------------------

    def _plainly_there(self, frame: DetectionFrame, name: str) -> bool:
        """Does the picture itself leave no doubt that this ball is on the table?"""
        if self.balls.many is not None or not self.balls.is_known(name):
            return False  # snooker: colours come back by the rules, reds can't be told apart
        seen = [d for d in frame.detections if d.colour == name]
        return len(seen) == 1 and dict(seen[0].alternatives).get(name, 0.0) >= self.settings.sure_it_is_back

    def _renamed(self, frame: DetectionFrame, appeared: Counter, vanished: Counter) -> dict[str, str]:
        """Right name -> wrong name, for balls that lie still and are now clearly read as another ball."""
        found = {}
        for d in frame.detections:
            name, score = str(d.colour), dict(d.alternatives)
            if not appeared[name] or score.get(name, 0.0) < self.settings.sure_of_new_name:
                continue
            for old in vanished:
                spot = self.table.positions.get(str(old))
                if spot is not None and distance(spot, d.position) < self.settings.not_moved:
                    found[name] = str(old)
        return found

    def _problems_with_detections(self, frame: DetectionFrame,
                                  came_back: Iterable[Colour | str] = ()) -> tuple[list[str], list[Position]]:
        """Check each detection on its own. Returns (reasons, positions to look at).

        came_back: names whose low confidence only says that memory didn't expect them."""
        s = self.settings
        reasons: list[str] = []
        look_closer: list[Position] = []
        detections = frame.detections

        for d in detections:
            if d.confidence < s.min_confidence and d.colour not in came_back:
                reasons.append(f"not sure about the {d.colour} (confidence {d.confidence:.2f})")
                look_closer.append(d.position)
            if not self.balls.is_known(d.colour):
                reasons.append(f"'{d.colour}' is not a {self.balls.game} ball")
                look_closer.append(d.position)
            if not self.balls.is_on_table(d.position, slack=s.off_table_slack):
                reasons.append(f"{d.colour} seen off the table at ({d.x:.3f}, {d.y:.3f})")
                look_closer.append(d.position)

        for i, a in enumerate(detections):
            for b in detections[i + 1 :]:
                if distance(a.position, b.position) < s.duplicate_distance:
                    reasons.append(f"{a.colour} and {b.colour} overlap: one ball seen twice?")
                    look_closer.append(a.position)

        counts = _count_colours(frame)
        for colour, count in counts.items():
            limit = self.balls.most_allowed(colour)
            if self.balls.is_known(colour) and count > limit:
                reasons.append(f"{count} {colour} balls seen (there can be at most {limit})")
                look_closer += [d.position for d in detections if d.colour == colour]

        if counts[self.balls.cue_ball] == 0:
            reasons.append("cue ball not found")

        many = self.balls.many
        if many is not None:
            can_be_left = self.balls.full_set[many] - self.number_potted(many)
            if counts[many] > can_be_left:
                reasons.append(
                    f"{counts[many]} {many}s seen, but {self.number_potted(many)} "
                    f"are already potted so at most {can_be_left} can be left"
                )
        return reasons, look_closer

    def _unclear(self, frame: DetectionFrame, came_back: Iterable[Colour | str] = ()) -> list[Position]:
        """Where the balls lie whose name isn't sure, least sure first."""
        unsure = [d for d in frame.detections if d.confidence < self.settings.min_confidence and d.colour not in came_back]
        return [d.position for d in sorted(unsure, key=lambda d: d.confidence)]

    def _is_on_its_spot(self, frame: DetectionFrame, colour: Colour | str) -> bool:
        """Is the colour back on a spot? Its own, or (snooker: when its own spot was taken)
        another colour's."""
        if self.balls.spots.get(colour) is None:
            return False
        before = self.table.positions.get(str(colour)) if self.table is not None else None
        tol = self.settings.on_spot_tolerance
        own = self.balls.spots[colour]
        for d in frame.detections:
            if d.colour != colour:
                continue
            moved = before is None or distance(before, d.position) > tol
            # Own spot taken: on another colour's spot (a still picture can't tell "potted and
            # put back on the same spot" from "never moved", just as for its own spot), or
            # moved onto the line through its own spot (as close to the spot as it can go).
            if any(distance(d.position, spot) <= tol for spot in self.balls.spots.values()):
                return True
            if moved and abs(d.position[1] - own[1]) <= tol:
                return True
        return False

    def _save(self, frame: DetectionFrame, potted: Counter, shot_number: int) -> None:
        self.table = TableState.from_detections(frame.detections, many=self.balls.many)
        self.history.append(self.table)
        self.not_found_yet = Counter()
        for colour, count in potted.items():
            self.pot_records += [PotRecord(colour, shot_number)] * count


def _reject(reasons: list[str], look_closer: list[Position], unclear: list[Position],
            in_play: list[str] | None = None) -> FrameCheck:
    request = ViewRequest(tuple(reasons), tuple(look_closer), tuple(unclear),
                          tuple(in_play) if in_play is not None else None)
    return FrameCheck(accepted=False, view_request=request)


def _count_colours(frame: DetectionFrame) -> Counter:
    return Counter(d.colour for d in frame.detections)


def _describe(counts: Counter) -> str:
    """Counter({RED: 1}) -> "1 red"."""
    return ", ".join(f"{n} {colour}" for colour, n in counts.items() if n) or "nothing"
