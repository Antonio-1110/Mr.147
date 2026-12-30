"""Escaping a snooker: routes off one, two or three cushions onto the ball on.

Physics-free, like pot_geometry. When every straight line to the ball on is
blocked, the cue ball can still reach it off the cushions. The first guess for
each route is the mirror method:

  - A cushion is the line a ball's centre is on when it touches it (one ball
    radius in from the cushion face), so the mirror is that line, not the face.
  - One cushion: aim at the ball's mirror image behind that cushion.
  - Two or three cushions: mirror the ball in the last cushion, mirror that image
    in the cushion before it, and so on back to the first. The straight line from
    the cue ball to the final image crosses each cushion line where the cue ball
    should bounce.

Every route whose legs would touch another ball is dropped, and the rest are
ranked by how much aim error they forgive (the margin). The planner then corrects
each aim in the simulator, where cushions don't bounce like a mirror (speed, spin
and the cushion squashing all shorten or lengthen the angle).

The margin: unfolded, a cushion route is one straight line, so an aim error of
d radians at the cue moves the path sideways by d x s at a distance s along it.
The cue ball still hits the ball on while the sideways shift at the ball is
under one ball diameter, and still misses a ball beside the path while the
shift there is under its clearance. The smallest of these, as an angle, is the
margin. Each cushion also adds its own error (the rebound angle is never quite
what the simulator says), so routes with more cushions score lower.
"""

import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass

from mr147.game_table import GameTable
from mr147.shot_planner.pot_geometry import (
    _cushion_point_is_playable,
    _distance_to_segment,
    cushion_lines,
    direction_deg,
    mirror,
)
from mr147.snooker.table import SNOOKER_TABLE, Position, distance
from mr147.table_memory.table_state import TableState

Cushion = tuple[int, float]  # (axis, value) of the ball-centre line, as in pot_geometry.cushion_lines()

MAX_CUSHIONS = 3
CUSHION_FACTOR = 0.7  # each cushion multiplies the score by this (rebound error the margin doesn't see)
MAX_INCIDENCE_DEG = 75.0  # more glancing than this off any cushion is too unpredictable


@dataclass(frozen=True)
class EscapeOption:
    """One way for the cue ball to reach `target` off the cushions (mirror guess)."""

    target: str  # ball id
    cushions: tuple[Cushion, ...]  # in the order the cue ball meets them (empty = straight at it)
    cushion_points: tuple[Position, ...]  # where the cue ball's centre should meet each cushion
    aim_direction_deg: float  # cue ball towards the first cushion point (or the ball)
    margin_deg: float  # aim error either side that still hits the ball and misses the rest
    ease: float  # margin scaled down for each cushion: higher is easier
    path_length: float  # metres the cue ball travels before it touches the ball

    @property
    def number_of_cushions(self) -> int:
        return len(self.cushions)


def mirror_route(start: Position, end: Position, cushions: Iterable[Cushion], game: GameTable = SNOOKER_TABLE
                 ) -> tuple[Position, ...] | None:
    """Where a ball sent from `start` must meet each cushion, in order, to arrive at `end`.

    The mirror method: reflect `end` in the cushions from the last back to the first,
    then follow the straight line to each image in turn. None if the line misses a
    cushion (it would meet another cushion or a corner first).
    """
    cushions = tuple(cushions)
    images = [end]
    for cushion in reversed(cushions):
        images.append(mirror(images[-1], cushion))
    images = images[::-1]  # images[k] is where to aim from the k-th point; images[-1] is `end` itself

    half = (game.length / 2 - game.ball_radius, game.width / 2 - game.ball_radius)
    points = []
    here = start
    for k, (axis, value) in enumerate(cushions):
        aim_at = images[k]
        span = aim_at[axis] - here[axis]
        if abs(span) < 1e-9:
            return None
        t = (value - here[axis]) / span
        if not 0.0 < t < 1.0:
            return None
        point = (here[0] + t * (aim_at[0] - here[0]), here[1] + t * (aim_at[1] - here[1]))
        other = 1 - axis
        if abs(point[other]) >= half[other]:  # past the end of this cushion: meets the next one first
            return None
        points.append(point)
        here = point
    return tuple(points)


def _incidence_deg(start: Position, point: Position, cushion: Cushion) -> float:
    """0 = straight into the cushion, 90 = running along it."""
    axis, _ = cushion
    dx, dy = point[0] - start[0], point[1] - start[1]
    along, into = (dy, dx) if axis == 0 else (dx, dy)
    return math.degrees(math.atan2(abs(along), abs(into)))


def escape_option(
    table: TableState, target: str, cushions: Iterable[Cushion], game: GameTable = SNOOKER_TABLE,
    pockets: list[Position] | None = None,
) -> EscapeOption | None:
    """The cue ball off these cushions (in order) onto `target`. None if blocked or unplayable."""
    cushions = tuple(cushions)
    if any(a == b for a, b in zip(cushions, cushions[1:])):
        return None
    cue_ball = table.positions[game.cue_ball]
    ball = table.positions[target]
    d = game.ball_diameter

    points = mirror_route(cue_ball, ball, cushions, game)
    if points is None:
        return None
    stops = (cue_ball, *points)
    for start, point, cushion in zip(stops, points, cushions):
        if pockets is not None and not _cushion_point_is_playable(point, cushion, pockets):
            return None  # it would drop into (or rattle in) a pocket, not bounce
        if _incidence_deg(start, point, cushion) > MAX_INCIDENCE_DEG:
            return None

    # The legs, the last one ending where the cue ball touches the target.
    last_from = stops[-1]
    to_ball = distance(last_from, ball)
    if to_ball <= d:
        return None
    contact = (ball[0] - d * (ball[0] - last_from[0]) / to_ball, ball[1] - d * (ball[1] - last_from[1]) / to_ball)
    legs = list(zip(stops, (*points, contact)))

    # Clearance of every other ball from the path, and how far along the path it is.
    others = table.positions_except(game.cue_ball, target)
    min_gap = d - 0.001
    window = d / (sum(distance(a, b) for a, b in legs) + d)  # radians: the target itself
    travelled = 0.0
    for k, (a, b) in enumerate(legs):
        blockers = others + ([ball] if k < len(legs) - 1 else [])  # the target too, before the last leg
        for other in blockers:
            gap = _distance_to_segment(other, a, b)
            if gap < min_gap:
                return None
            along = travelled + _distance_along(other, a, b)
            if along > 1e-6:
                window = min(window, (gap - d + 0.001) / along)
        travelled += distance(a, b)
    if window <= 0:
        return None

    margin = math.degrees(window)
    aim = direction_deg(cue_ball, points[0] if points else ball)
    return EscapeOption(target, cushions, points, aim, margin, margin * CUSHION_FACTOR ** len(cushions), travelled)


def _distance_along(point: Position, start: Position, end: Position) -> float:
    """How far along the segment the point nearest `point` is, in metres."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return 0.0
    t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / (length * length)
    return max(0.0, min(1.0, t)) * length


def all_escape_options(
    table: TableState, targets: Iterable[str], pockets: list[Position], game: GameTable = SNOOKER_TABLE,
    max_cushions: int = MAX_CUSHIONS,
) -> list[EscapeOption]:
    """Every route onto any of these balls, straight or off up to `max_cushions` cushions. Easiest first."""
    lines = cushion_lines(game)
    options = []
    for target in targets:
        if target not in table.positions:
            continue
        for n in range(max_cushions + 1):
            for cushions in itertools.product(lines, repeat=n):
                option = escape_option(table, target, cushions, game, pockets)
                if option is not None:
                    options.append(option)
    options.sort(key=lambda option: option.ease, reverse=True)
    return options


def is_snookered(table: TableState, targets: Iterable[str], game: GameTable = SNOOKER_TABLE) -> bool:
    """True if no straight line from the cue ball reaches any of these balls."""
    return not any(escape_option(table, t, (), game) for t in targets if t in table.positions)


def cue_ball_miss_m(cue_ball_path: tuple[Position, ...], target: Position, first_ball_hit_at: Position | None,
                    ball_diameter: float) -> float | None:
    """How far to the side of the target's centre the cue ball came, in metres (signed).

    Used to correct an escape's aim in the simulator. `cue_ball_path` is
    ShotResult.cue_ball_path; `first_ball_hit_at` is where the first ball the cue
    ball touched was standing (None if it touched none). The path is cut at that
    contact, then the stretch that passes nearest the target gives the answer:
    + if the target is to its left, - if to its right. A hit on the target gives
    how far off a full-ball contact it was (under one ball diameter). None if the
    path is too short to tell.
    """
    path = list(cue_ball_path)
    if first_ball_hit_at is not None:
        for i in range(1, len(path)):
            if distance(path[i], first_ball_hit_at) <= ball_diameter + 0.002:
                path = path[: i + 1]
                break
    best = None
    for a, b in zip(path, path[1:]):
        length = distance(a, b)
        if length < 1e-6:
            continue
        gap = _distance_to_segment(target, a, b)
        if best is None or gap < best[0]:
            ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
            side = ux * (target[1] - a[1]) - uy * (target[0] - a[0])
            best = (gap, side)
    return None if best is None else best[1]
