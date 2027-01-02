"""Quick, physics-free shot geometry.

Used to find which pots are worth simulating, and to judge where the cue ball
stops: a good position is one where the next pot is easy.

Works for any game: table and ball size come from a GameTable (snooker by default).

Ghost ball: to send an object ball towards a pocket, the cue ball must touch it
from the opposite side. At contact the cue ball's centre is one ball diameter
behind the object ball, on the line from the pocket through the object ball.
That spot is the "ghost ball", and the cue ball is aimed at it.

Bank and kick shots use the mirror method for a first guess: to bounce a ball
off a cushion into a pocket, aim at the pocket's mirror image behind the
cushion. Off two or three cushions, mirror the pocket in the last cushion, that
image in the one before, and so on back to the first (mirror_route). These are a
backup: the planner only tries them when there is no direct pot. Real cushions don't bounce like a mirror (speed, spin and the cushion
itself change the angle), so the planner then corrects the aim in the simulator.
"""

import math
from dataclasses import dataclass

from collections.abc import Iterable
from typing import TYPE_CHECKING

from mr147.game_table import GameTable
from mr147.snooker.balls import Colour
from mr147.snooker.table import SNOOKER_TABLE, Position, distance
from mr147.table_memory.table_state import TableState

if TYPE_CHECKING:
    from mr147.shot_planner.pocket_window import PocketWindows

# Pots harder than these are not considered.
MAX_CUT_ANGLE_DEG = 80.0
MAX_MIDDLE_POCKET_ANGLE_DEG = 50.0  # angle away from straight-in for a middle pocket
MAX_CORNER_POCKET_ANGLE_DEG = 65.0  # angle away from the corner's diagonal


@dataclass(frozen=True)
class PotOption:
    """One way to pot one ball: which ball, which pocket, and how hard it looks."""

    target: str  # ball id
    pocket: int  # index into PhysicsSimulator.pockets
    aim_direction_deg: float  # cue ball towards the ghost ball
    cut_angle_deg: float  # 0 = dead straight
    ease: float  # 0..1, higher is easier
    # Combination shots: the cue ball hits `target`, which knocks `combination_onto`
    # into the pocket. None for an ordinary pot.
    combination_onto: str | None = None
    target_heads_to: Position | None = None  # where `target` must go (the combination's ghost ball)
    # "pot", "combination", "bank" (object ball off a cushion into the pocket) or
    # "kick" (cue ball off a cushion onto the object ball).
    kind: str = "pot"
    cushion_point: Position | None = None  # bank/kick: where the ball should meet the cushion (mirror guess)
    # Banks and kicks off two or three cushions: every cushion point in order (the first
    # is `cushion_point`). Empty for one cushion.
    cushion_points: tuple[Position, ...] = ()
    # Direct pots planned with pocket windows: how many degrees either side of the
    # aim line the object ball may go and still drop (pocket_window.py).
    window_half_width_deg: float | None = None
    cue_to_ghost: float | None = None  # metres the cue ball travels to the contact point
    to_pocket: float | None = None  # metres from there to the pocket, for the object ball

    @property
    def potted_ball(self) -> str:
        """The ball that should drop."""
        return self.combination_onto or self.target


# ---- small geometry helpers ----------------------------------------------------------


def direction_deg(start: Position, end: Position) -> float:
    """Direction from start to end, in degrees (0 = +x, 90 = +y)."""
    return math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))


def angle_between_deg(a: float, b: float) -> float:
    """Signed smallest difference a - b, in degrees between -180 and 180."""
    return (a - b + 180.0) % 360.0 - 180.0


def ghost_ball_position(object_ball: Position, pocket: Position, ball_diameter: float = SNOOKER_TABLE.ball_diameter) -> Position:
    """Where the cue ball's centre must be at contact to send object_ball at pocket."""
    to_pocket = direction_deg(object_ball, pocket)
    rad = math.radians(to_pocket)
    return (
        object_ball[0] - ball_diameter * math.cos(rad),
        object_ball[1] - ball_diameter * math.sin(rad),
    )


def path_is_clear(
    start: Position, end: Position, obstacles: list[Position], ball_diameter: float = SNOOKER_TABLE.ball_diameter
) -> bool:
    """Can a ball roll in a straight line from start to end without touching any obstacle?"""
    min_gap = ball_diameter - 0.001  # two ball centres closer than this would touch
    return all(_distance_to_segment(o, start, end) >= min_gap for o in obstacles)


def _distance_to_segment(point: Position, start: Position, end: Position) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return distance(point, start)
    # How far along the segment the closest point is (0 = start, 1 = end).
    t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared
    t = max(0.0, min(1.0, t))
    closest = (start[0] + t * dx, start[1] + t * dy)
    return distance(point, closest)


def _can_enter_pocket(object_ball: Position, pocket: Position, game: GameTable) -> bool:
    """Pockets can't be entered from too sharp an angle."""
    approach = direction_deg(object_ball, pocket)
    is_middle_pocket = abs(pocket[0]) < 0.1 * game.length
    if is_middle_pocket:
        straight_in = 90.0 if pocket[1] > 0 else -90.0
        return abs(angle_between_deg(approach, straight_in)) <= MAX_MIDDLE_POCKET_ANGLE_DEG
    corner_diagonal = math.degrees(
        math.atan2(math.copysign(game.width, pocket[1]), math.copysign(game.length, pocket[0]))
    )
    return abs(angle_between_deg(approach, corner_diagonal)) <= MAX_CORNER_POCKET_ANGLE_DEG


def _cue_ball_near_cushion(cue_ball: Position, game: GameTable) -> bool:
    """A cue ball tight on a cushion is hard to strike cleanly."""
    gap_x = game.length / 2 - abs(cue_ball[0]) - game.ball_radius
    gap_y = game.width / 2 - abs(cue_ball[1]) - game.ball_radius
    return min(gap_x, gap_y) < game.ball_radius


# ---- pot options ---------------------------------------------------------------------


def pot_option(
    table: TableState, target: str, pocket_index: int, pocket: Position, game: GameTable = SNOOKER_TABLE,
    windows: "PocketWindows | None" = None,
) -> PotOption | None:
    """How to pot `target` into this pocket from where the cue ball is. None if impossible.

    With `windows`, the object ball is sent through the middle of the pocket's opening
    as seen from where it sits, not at the simulator's pocket centre (behind the jaws).
    """
    cue_ball = table.positions[game.cue_ball]
    object_ball = table.positions[target]
    obstacles = table.positions_except(game.cue_ball, target)
    d = game.ball_diameter

    if not _can_enter_pocket(object_ball, pocket, game):
        return None

    if not path_is_clear(object_ball, pocket, obstacles, d):
        return None

    heads_to = None
    window = None
    if windows is not None:
        window = windows.window(object_ball, pocket_index)
        if window is None:
            return None
        heads_to = window.target(object_ball, distance(object_ball, pocket))
    ghost = ghost_ball_position(object_ball, heads_to or pocket, d)
    aim = direction_deg(cue_ball, ghost)
    cut = abs(angle_between_deg(aim, direction_deg(object_ball, heads_to or pocket)))
    if cut > MAX_CUT_ANGLE_DEG:
        return None

    if not path_is_clear(cue_ball, ghost, obstacles, d):
        return None

    # Thin cuts and long distances are harder. A rough score, not a probability.
    cue_to_ghost = distance(cue_ball, ghost)
    object_to_pocket = distance(object_ball, pocket)
    ease = math.cos(math.radians(cut)) ** 1.5 / (1.0 + 0.5 * cue_to_ghost + 1.0 * object_to_pocket)
    if _cue_ball_near_cushion(cue_ball, game):
        ease *= 0.6
    return PotOption(target, pocket_index, aim, cut, ease, target_heads_to=heads_to,
                     window_half_width_deg=window.half_width_deg if heads_to is not None else None,
                     cue_to_ghost=cue_to_ghost, to_pocket=object_to_pocket)


def all_pot_options(
    table: TableState, targets: Colour | Iterable[str], pockets: list[Position], game: GameTable = SNOOKER_TABLE,
    windows: "PocketWindows | None" = None,
) -> list[PotOption]:
    """Every sensible pot of any of these balls, easiest first.

    `targets` is a list of ball ids, or (snooker) a colour meaning every ball of that colour.
    """
    if isinstance(targets, Colour):
        targets = table.ball_ids(targets)
    options = []
    for target in targets:
        if target not in table.positions:
            continue
        for pocket_index, pocket in enumerate(pockets):
            option = pot_option(table, target, pocket_index, pocket, game, windows)
            if option is not None:
                options.append(option)
    options.sort(key=lambda option: option.ease, reverse=True)
    return options


# Combinations are harder than they look on paper: two contacts, each with its own error.
MAX_COMBINATION_CUT_DEG = 40.0  # first ball onto the second
MAX_COMBINATION_GAP = 0.9  # metres the first ball may travel before it reaches the second
COMBINATION_PENALTY = 0.5


def combination_option(
    table: TableState, first: str, second: str, pocket_index: int, pocket: Position, game: GameTable = SNOOKER_TABLE
) -> PotOption | None:
    """Hit `first`, which sends `second` into this pocket. None if it doesn't look playable."""
    cue_ball = table.positions[game.cue_ball]
    a, b = table.positions[first], table.positions[second]
    d = game.ball_diameter
    if not _can_enter_pocket(b, pocket, game):
        return None
    ghost_b = ghost_ball_position(b, pocket, d)  # where `first` must be when it touches `second`
    if distance(a, ghost_b) > MAX_COMBINATION_GAP or distance(a, ghost_b) < 1e-6:
        return None
    cut_b = abs(angle_between_deg(direction_deg(a, ghost_b), direction_deg(b, pocket)))
    if cut_b > MAX_COMBINATION_CUT_DEG:
        return None
    ghost_a = ghost_ball_position(a, ghost_b, d)  # where the cue ball must be when it touches `first`
    aim = direction_deg(cue_ball, ghost_a)
    cut_a = abs(angle_between_deg(aim, direction_deg(a, ghost_b)))
    if cut_a > MAX_CUT_ANGLE_DEG - 20:
        return None
    others = table.positions_except(game.cue_ball, first, second)
    if not path_is_clear(b, pocket, others + [a], d):
        return None
    if not path_is_clear(a, ghost_b, others, d):
        return None
    if not path_is_clear(cue_ball, ghost_a, others + [b], d):
        return None
    travel = distance(cue_ball, ghost_a) + distance(a, ghost_b)
    ease = (
        COMBINATION_PENALTY
        * math.cos(math.radians(cut_a)) ** 1.5
        * math.cos(math.radians(cut_b)) ** 2
        / (1.0 + 0.5 * travel + 1.0 * distance(b, pocket))
    )
    if _cue_ball_near_cushion(cue_ball, game):
        ease *= 0.6
    return PotOption(first, pocket_index, aim, cut_a, ease, combination_onto=second, target_heads_to=ghost_b,
                     kind="combination")


def all_combination_options(
    table: TableState, firsts: Iterable[str], onto: Iterable[str], pockets: list[Position], game: GameTable = SNOOKER_TABLE
) -> list[PotOption]:
    """Every sensible combination: hit one of `firsts`, pot one of `onto`. Easiest first."""
    onto = [b for b in onto if b in table.positions]
    options = []
    for first in firsts:
        if first not in table.positions:
            continue
        for second in onto:
            if second == first:
                continue
            for pocket_index, pocket in enumerate(pockets):
                option = combination_option(table, first, second, pocket_index, pocket, game)
                if option is not None:
                    options.append(option)
    options.sort(key=lambda option: option.ease, reverse=True)
    return options


# ---- banks and kicks ------------------------------------------------------------------
#
# A cushion is described by the line a ball's centre is on when it touches it:
# (axis, value) means "coordinate `axis` equals `value`" (axis 0 = x, along the length).
# The first guess is the mirror rule (the ball leaves at the angle it came in). In the
# simulator, as on a real table, a rolling ball comes off "long" (wider than the mirror)
# at slow speed and nearer the mirror when hit hard, so the planner tunes the aim there.

BANK_PENALTY = 0.5  # one more contact (the cushion) to get right
KICK_PENALTY = 0.35  # the cue ball's spin changes the rebound, and the cut is judged off the cushion
MAX_BANK_INCIDENCE_DEG = 65.0  # steeper (more glancing) banks are too unpredictable
POCKET_CLEARANCE = 0.12  # metres: the cushion point must be this far from a pocket's mouth
_POCKET_ON_CUSHION = 0.2  # a pocket this close to a cushion's line is on that cushion: no bank into it off that cushion


def cushion_lines(game: GameTable) -> list[tuple[int, float]]:
    """The four cushions, as (axis, value) of the ball-centre line."""
    x, y = game.length / 2 - game.ball_radius, game.width / 2 - game.ball_radius
    return [(0, -x), (0, x), (1, -y), (1, y)]


def pocket_mouth(pocket: Position, game: GameTable) -> Position:
    """The middle of the pocket's opening, between the cushion noses.

    A ball coming in at an angle (as banks often do) must pass through the mouth;
    the simulator's pocket centre sits further back, behind the jaws.
    """
    sx, sy = math.copysign(1.0, pocket[0]), math.copysign(1.0, pocket[1])
    if abs(pocket[0]) < 0.1 * game.length:  # middle pocket
        return (pocket[0], sy * game.width / 2)
    half = game.corner_pocket_opening / (2 * math.sqrt(2))
    return (sx * (game.length / 2 - half), sy * (game.width / 2 - half))


def mirror(point: Position, cushion: tuple[int, float]) -> Position:
    """The point's mirror image behind the cushion."""
    axis, value = cushion
    p = list(point)
    p[axis] = 2 * value - p[axis]
    return (p[0], p[1])


def mirror_route(start: Position, end: Position, cushions: Iterable[tuple[int, float]], game: GameTable = SNOOKER_TABLE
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


def _cushion_crossing(start: Position, end: Position, cushion: tuple[int, float]) -> Position | None:
    """Where the straight line from start to end crosses the cushion's line, if it does in between."""
    axis, value = cushion
    span = end[axis] - start[axis]
    if abs(span) < 1e-9:
        return None
    t = (value - start[axis]) / span
    if not 0.0 < t < 1.0:
        return None
    return (start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1]))


def _cushion_point_is_playable(point: Position, cushion: tuple[int, float], pockets: list[Position]) -> bool:
    """Not in a pocket's mouth (a ball sent there would drop or rattle, not bounce)."""
    return all(
        distance(point, pocket) > POCKET_CLEARANCE + _distance_to_line(pocket, cushion)
        for pocket in pockets
        if _distance_to_line(pocket, cushion) < _POCKET_ON_CUSHION
    )


def _distance_to_line(point: Position, cushion: tuple[int, float]) -> float:
    axis, value = cushion
    return abs(point[axis] - value)


def _incidence_deg(start: Position, cushion_point: Position, cushion: tuple[int, float]) -> float:
    """Angle between the ball's path into the cushion and straight in (0 = straight in)."""
    axis, _ = cushion
    dx, dy = cushion_point[0] - start[0], cushion_point[1] - start[1]
    along, into = (dy, dx) if axis == 0 else (dx, dy)
    return math.degrees(math.atan2(abs(along), abs(into)))


def bank_option(
    table: TableState, target: str, pocket_index: int, pocket: Position, cushion: tuple[int, float],
    game: GameTable = SNOOKER_TABLE, pockets: list[Position] | None = None,
) -> PotOption | None:
    """Bank `target` off this cushion into this pocket. None if it doesn't look playable."""
    if _distance_to_line(pocket, cushion) < _POCKET_ON_CUSHION:
        return None
    cue_ball = table.positions[game.cue_ball]
    object_ball = table.positions[target]
    d = game.ball_diameter
    mouth = pocket_mouth(pocket, game)
    point = _cushion_crossing(object_ball, mirror(mouth, cushion), cushion)
    if point is None or not _cushion_point_is_playable(point, cushion, pockets or [pocket]):
        return None
    incidence = _incidence_deg(object_ball, point, cushion)
    if incidence > MAX_BANK_INCIDENCE_DEG or not _can_enter_pocket(point, pocket, game):
        return None

    ghost = ghost_ball_position(object_ball, point, d)
    aim = direction_deg(cue_ball, ghost)
    cut = abs(angle_between_deg(aim, direction_deg(object_ball, point)))
    if cut > MAX_CUT_ANGLE_DEG - 20:
        return None
    obstacles = table.positions_except(game.cue_ball, target)
    if not (path_is_clear(cue_ball, ghost, obstacles, d)
            and path_is_clear(object_ball, point, obstacles, d)
            and path_is_clear(point, mouth, obstacles, d)):
        return None

    travel = distance(object_ball, point) + distance(point, mouth)
    ease = (
        BANK_PENALTY
        * math.cos(math.radians(cut)) ** 1.5
        * math.cos(math.radians(incidence)) ** 0.5
        / (1.0 + 0.5 * distance(cue_ball, ghost) + 1.0 * travel)
    )
    if _cue_ball_near_cushion(cue_ball, game):
        ease *= 0.6
    return PotOption(target, pocket_index, aim, cut, ease, target_heads_to=point, kind="bank", cushion_point=point)


def kick_option(
    table: TableState, target: str, pocket_index: int, pocket: Position, cushion: tuple[int, float],
    game: GameTable = SNOOKER_TABLE, pockets: list[Position] | None = None,
) -> PotOption | None:
    """Send the cue ball off this cushion onto `target`, potting it in this pocket."""
    cue_ball = table.positions[game.cue_ball]
    object_ball = table.positions[target]
    d = game.ball_diameter
    if not _can_enter_pocket(object_ball, pocket, game):
        return None
    ghost = ghost_ball_position(object_ball, pocket, d)
    point = _cushion_crossing(cue_ball, mirror(ghost, cushion), cushion)
    if point is None or not _cushion_point_is_playable(point, cushion, pockets or [pocket]):
        return None
    if _incidence_deg(cue_ball, point, cushion) > MAX_BANK_INCIDENCE_DEG:
        return None
    cut = abs(angle_between_deg(direction_deg(point, ghost), direction_deg(object_ball, pocket)))
    if cut > MAX_CUT_ANGLE_DEG - 30:
        return None
    obstacles = table.positions_except(game.cue_ball, target)
    if not (path_is_clear(cue_ball, point, obstacles + [object_ball], d)
            and path_is_clear(point, ghost, obstacles, d)
            and path_is_clear(object_ball, pocket, obstacles, d)):
        return None
    travel = distance(cue_ball, point) + distance(point, ghost)
    ease = KICK_PENALTY * math.cos(math.radians(cut)) ** 2 / (1.0 + 0.5 * travel + 1.0 * distance(object_ball, pocket))
    return PotOption(target, pocket_index, direction_deg(cue_ball, point), cut, ease, kind="kick", cushion_point=point)


# Two and three cushions: a backup for when there is no direct pot. Each extra cushion
# adds its own rebound error, so it multiplies the ease by this.
EXTRA_CUSHION_FACTOR = 0.6
MAX_ROUTE_INCIDENCE_DEG = 70.0  # off any cushion of a multi-cushion route


def _route_is_playable(start: Position, points: tuple[Position, ...], cushions, pockets: list[Position]) -> float | None:
    """Every bounce clear of pocket mouths and not too glancing. Returns the product of
    cos(incidence) ** 0.5 over the bounces (a rough 'how predictable'), or None."""
    quality = 1.0
    for before, point, cushion in zip((start, *points), points, cushions):
        if not _cushion_point_is_playable(point, cushion, pockets):
            return None
        incidence = _incidence_deg(before, point, cushion)
        if incidence > MAX_ROUTE_INCIDENCE_DEG:
            return None
        quality *= math.cos(math.radians(incidence)) ** 0.5
    return quality


def multi_bank_option(
    table: TableState, target: str, pocket_index: int, pocket: Position, cushions: tuple[tuple[int, float], ...],
    game: GameTable = SNOOKER_TABLE, pockets: list[Position] | None = None,
) -> PotOption | None:
    """Bank `target` off these cushions, in order, into this pocket (two or three cushions)."""
    cushions = tuple(cushions)
    if len(cushions) < 2 or any(a == b for a, b in zip(cushions, cushions[1:])):
        return None
    if _distance_to_line(pocket, cushions[-1]) < _POCKET_ON_CUSHION:
        return None  # the last cushion runs into this pocket: the ball can't come off it into the pocket
    pockets = pockets or [pocket]
    cue_ball, object_ball = table.positions[game.cue_ball], table.positions[target]
    d = game.ball_diameter
    mouth = pocket_mouth(pocket, game)
    points = mirror_route(object_ball, mouth, cushions, game)
    if points is None:
        return None
    quality = _route_is_playable(object_ball, points, cushions, pockets)
    if quality is None or not _can_enter_pocket(points[-1], pocket, game):
        return None

    ghost = ghost_ball_position(object_ball, points[0], d)
    aim = direction_deg(cue_ball, ghost)
    cut = abs(angle_between_deg(aim, direction_deg(object_ball, points[0])))
    if cut > MAX_CUT_ANGLE_DEG - 20:
        return None
    obstacles = table.positions_except(game.cue_ball, target)
    legs = list(zip((object_ball, *points), (*points, mouth)))
    if not path_is_clear(cue_ball, ghost, obstacles, d):
        return None
    if not all(path_is_clear(a, b, obstacles, d) for a, b in legs):
        return None

    travel = sum(distance(a, b) for a, b in legs)
    ease = (
        BANK_PENALTY * EXTRA_CUSHION_FACTOR ** (len(cushions) - 1)
        * math.cos(math.radians(cut)) ** 1.5 * quality
        / (1.0 + 0.5 * distance(cue_ball, ghost) + 1.0 * travel)
    )
    if _cue_ball_near_cushion(cue_ball, game):
        ease *= 0.6
    return PotOption(target, pocket_index, aim, cut, ease, target_heads_to=points[0], kind="bank",
                     cushion_point=points[0], cushion_points=points)


def multi_kick_option(
    table: TableState, target: str, pocket_index: int, pocket: Position, cushions: tuple[tuple[int, float], ...],
    game: GameTable = SNOOKER_TABLE, pockets: list[Position] | None = None,
) -> PotOption | None:
    """Send the cue ball off these cushions, in order, onto `target`, potting it in this pocket."""
    cushions = tuple(cushions)
    if len(cushions) < 2 or any(a == b for a, b in zip(cushions, cushions[1:])):
        return None
    pockets = pockets or [pocket]
    cue_ball, object_ball = table.positions[game.cue_ball], table.positions[target]
    d = game.ball_diameter
    if not _can_enter_pocket(object_ball, pocket, game):
        return None
    ghost = ghost_ball_position(object_ball, pocket, d)
    points = mirror_route(cue_ball, ghost, cushions, game)
    if points is None:
        return None
    quality = _route_is_playable(cue_ball, points, cushions, pockets)
    if quality is None:
        return None
    cut = abs(angle_between_deg(direction_deg(points[-1], ghost), direction_deg(object_ball, pocket)))
    if cut > MAX_CUT_ANGLE_DEG - 30:
        return None
    obstacles = table.positions_except(game.cue_ball, target)
    legs = list(zip((cue_ball, *points), (*points, ghost)))
    if not all(path_is_clear(a, b, obstacles + ([object_ball] if k < len(legs) - 1 else []), d)
               for k, (a, b) in enumerate(legs)):
        return None
    if not path_is_clear(object_ball, pocket, obstacles, d):
        return None
    travel = sum(distance(a, b) for a, b in legs)
    ease = (KICK_PENALTY * EXTRA_CUSHION_FACTOR ** (len(cushions) - 1) * quality
            * math.cos(math.radians(cut)) ** 2 / (1.0 + 0.5 * travel + 1.0 * distance(object_ball, pocket)))
    return PotOption(target, pocket_index, direction_deg(cue_ball, points[0]), cut, ease, target_heads_to=None,
                     kind="kick", cushion_point=points[0], cushion_points=points)


def all_multi_cushion_options(
    table: TableState, targets: Iterable[str], pockets: list[Position], game: GameTable = SNOOKER_TABLE,
    max_cushions: int = 3,
) -> list[PotOption]:
    """Every sensible bank and kick off two to `max_cushions` cushions, easiest first."""
    import itertools

    lines = cushion_lines(game)
    options = []
    for target in targets:
        if target not in table.positions:
            continue
        for pocket_index, pocket in enumerate(pockets):
            for n in range(2, max_cushions + 1):
                for cushions in itertools.product(lines, repeat=n):
                    for maker in (multi_bank_option, multi_kick_option):
                        option = maker(table, target, pocket_index, pocket, cushions, game, pockets)
                        if option is not None:
                            options.append(option)
    options.sort(key=lambda option: option.ease, reverse=True)
    return options


def _all_cushion_options(option_maker, table, targets, pockets, game) -> list[PotOption]:
    options = []
    for target in targets:
        if target not in table.positions:
            continue
        for pocket_index, pocket in enumerate(pockets):
            for cushion in cushion_lines(game):
                option = option_maker(table, target, pocket_index, pocket, cushion, game, pockets)
                if option is not None:
                    options.append(option)
    options.sort(key=lambda option: option.ease, reverse=True)
    return options


def all_bank_options(
    table: TableState, targets: Iterable[str], pockets: list[Position], game: GameTable = SNOOKER_TABLE
) -> list[PotOption]:
    """Every sensible one-cushion bank of any of these balls, easiest first."""
    return _all_cushion_options(bank_option, table, targets, pockets, game)


def all_kick_options(
    table: TableState, targets: Iterable[str], pockets: list[Position], game: GameTable = SNOOKER_TABLE
) -> list[PotOption]:
    """Every sensible one-cushion kick (cue ball off a cushion first) of any of these balls, easiest first."""
    return _all_cushion_options(kick_option, table, targets, pockets, game)


def path_miss_m(path, point: Position) -> float | None:
    """How far to the side of `point` a ball's path went, in metres (signed).

    `path` is the ball's positions in order (one per bounce or collision). The
    stretch that passes nearest `point` gives the answer: + if `point` is to its
    left, - if to its right. None if the path is too short to tell.
    """
    best = None
    for a, b in zip(path, path[1:]):
        length = distance(a, b)
        if length < 1e-6:
            continue
        gap = _distance_to_segment(point, a, b)
        if best is None or gap < best[0]:
            ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
            best = (gap, ux * (point[1] - a[1]) - uy * (point[0] - a[0]))
    return None if best is None else best[1]


def bank_aim_error_deg(first_ball_path, mouth: Position) -> float | None:
    """How far a bank's object ball came off the cushion from the line to the pocket, in degrees.

    `mouth` is the middle of the pocket's opening (pocket_mouth()).
    `first_ball_path` is ShotResult.first_ball_path. The object ball's direction is
    read once its spin has settled after the cushion (it curves for a moment while its
    spin catches up). None if it didn't go straight to a cushion (hit another ball,
    went in directly, or stopped short).
    """
    after_hit = [e for e in first_ball_path[1:] if e[0] != "motion"]
    if not after_hit or after_hit[0][0] != "cushion":
        return None
    k = next(i for i, e in enumerate(first_ball_path) if i > 0 and e[0] == "cushion")
    _, where, heading = first_ball_path[k]
    for what, position, direction in first_ball_path[k + 1:]:
        if what != "motion" or direction is None:
            break
        where, heading = position, direction
    if heading is None:
        return None
    return angle_between_deg(direction_deg(where, mouth), heading)


def next_pot_ease(
    table: TableState,
    next_targets: Colour | Iterable[str] | None,
    pockets: list[Position],
    game: GameTable = SNOOKER_TABLE,
    windows: "PocketWindows | None" = None,
) -> float:
    """How good the cue ball's position is for potting one of `next_targets` (0..1).

    This is how we judge where the cue ball stops: 0 means no pot at all.
    """
    if next_targets is None:  # the last ball: nothing to play position for
        return 1.0
    options = all_pot_options(table, next_targets, pockets, game, windows)
    return options[0].ease if options else 0.0


def next_pot_chance(
    table: TableState,
    next_targets: Colour | Iterable[str] | None,
    pockets: list[Position],
    game: GameTable,
    windows: "PocketWindows",
    aim_error_deg: float,
    camera_error_m: float,
    speed: float | None = None,
) -> float:
    """The chance of potting one of `next_targets` from where the cue ball is (0..1).

    Like next_pot_ease, but a real chance (pocket_window.pot_chance), so that a
    position that leaves a 95% pot is worth more than one leaving a 70% pot.
    """
    if next_targets is None:
        return 1.0
    best = 0.0
    for option in all_pot_options(table, next_targets, pockets, game, windows):
        best = max(best, pot_option_chance(option, table, game, aim_error_deg, camera_error_m, speed))
    return best


def pot_option_chance(option: PotOption, table: TableState, game: GameTable,
                      aim_error_deg: float, camera_error_m: float, speed: float | None = None) -> float:
    """The chance that this direct pot goes in with this much arm and camera error (0..1).

    speed: the cue speed. With it, the distance to the pocket and the speed count too
    (full_pot_chance); without it, the older and rosier pot_chance.
    0 for a pot planned without pocket windows (no way to tell).
    """
    if option.window_half_width_deg is None or option.cue_to_ghost is None:
        return 0.0
    from mr147.shot_planner.pocket_window import full_pot_chance, pot_chance

    # Only measured for angled pool jaws; other tables keep the wide pocket's numbers.
    measured = game.simulator_style == "pool" and game.jaws == "angled"
    shot = option.cut_angle_deg, option.cue_to_ghost, option.window_half_width_deg
    errors = aim_error_deg, camera_error_m, game.ball_diameter
    if measured and speed is not None:
        chance = full_pot_chance(*shot, option.to_pocket, speed, *errors, game.corner_pocket_opening)
    else:
        chance = pot_chance(*shot, *errors, game.corner_pocket_opening if measured else AMERICAN_CORNER_OPENING)
    if _cue_ball_near_cushion(table.positions[game.cue_ball], game):
        chance *= CUE_ON_CUSHION_FACTOR
    return chance


AMERICAN_CORNER_OPENING = 0.1159  # metres; see pocket_window.CHANCE_FITS
CUE_ON_CUSHION_FACTOR = 0.85  # a cue ball frozen or close to a cushion is hard to hit cleanly
