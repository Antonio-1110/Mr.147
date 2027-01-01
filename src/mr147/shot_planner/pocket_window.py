"""Where to send a ball so it drops: the middle of the pocket's opening, as seen from the ball.

The simulator's pocket centre sits back behind the jaws. A ball sent straight at it
from along a cushion clips the near jaw: in one test, a 3 degree cut from 40 cm
went in only 47% of the time with tiny arm error, because the line to the pocket
centre was right on the edge of what drops (the middle of the gap was 6 degrees
away). So, for each ball and pocket, we work out the range of directions in which
the ball's path clears every cushion nose and jaw tip on its way into the hole,
and aim at the middle of that range. Its width also says how forgiving the pot is.
"""

import math
from dataclasses import dataclass

import numpy as np
from numba import jit

from mr147.physics import PhysicsSimulator
from mr147.snooker.table import Position

SEARCH_HALF_WIDTH_DEG = 30.0  # look this far either side of the line to the pocket centre
STEP_DEG = 0.1
_OFFSETS = np.arange(-SEARCH_HALF_WIDTH_DEG, SEARCH_HALF_WIDTH_DEG + STEP_DEG / 2, STEP_DEG)
NARROW_DEG = 0.5  # a strict window narrower than this (half width) gets the grazing check too
GRAZE_M = 0.009  # how far inside "touching" a path may brush a nose or jaw and still drop


@dataclass(frozen=True)
class Window:
    direction_deg: float  # the middle of the directions that drop
    half_width_deg: float  # how far either side of it still drops (0 = a perfect hit is needed)

    def target(self, ball: Position, how_far: float) -> Position:
        """A point `how_far` along the middle of the window (to aim the ghost ball at)."""
        a = math.radians(self.direction_deg)
        return (ball[0] + how_far * math.cos(a), ball[1] + how_far * math.sin(a))


# Fitted on simulated 9-ball pots (pooltool, aim error 0.03 deg): the chance the planner really
# got, against the formula in pot_chance. The object ball goes 1.6-1.8x as far off line as the
# simple contact geometry predicts (throw, spin, the cue ball's own error), and balls slightly
# outside the window still drop (rattles in off a jaw). How far outside depends on the pocket:
#     corner opening   error scale   extra tolerance
#     115.9 mm         1.79          0.047 rad (2.7 degrees)   296 pots, camera 0.5 mm
#     101.6 mm (4")    1.63          0.022 rad (1.3 degrees)   400 pots, camera 0.25 mm, 2026-12-28
# With the wide pocket's numbers on 4" pockets the planner took next shots for easier than they
# are: pots it called 97-99.5% went in 91.5%. Corrected, it clears 74% of 120 racks, not 70%.
CHANCE_FITS = ((0.1016, 1.63, 0.022), (0.1159, 1.79, 0.047))  # (corner opening, scale, tolerance)


def chance_fit(corner_opening: float) -> tuple[float, float]:
    """(error scale, extra tolerance in radians) for pockets this wide (metres).

    In between the two measured pockets: in proportion. Outside them: the nearest one.
    """
    (narrow, scale_n, extra_n), (wide, scale_w, extra_w) = CHANCE_FITS
    t = min(1.0, max(0.0, (corner_opening - narrow) / (wide - narrow)))
    return scale_n + t * (scale_w - scale_n), extra_n + t * (extra_w - extra_n)


def pot_chance(cut_deg: float, cue_to_ghost: float, half_width_deg: float, aim_error_deg: float,
               camera_error_m: float, ball_diameter: float, corner_opening: float = CHANCE_FITS[1][0]) -> float:
    """About how often a direct pot goes in with this much arm and camera error (0..1).

    An aim error moves the contact point sideways by (distance x angle); that turns the
    object ball by (sideways shift / ball diameter / cos(cut)). Each ball's position
    error moves the contact point too. The ball drops while it stays inside the window.
    """
    scale, extra_tolerance = chance_fit(corner_opening)
    spread = scale * _object_ball_spread(cut_deg, cue_to_ghost, aim_error_deg, camera_error_m, ball_diameter)
    return _share_inside(math.radians(half_width_deg) + extra_tolerance, spread)


# The same, but knowing how far the ball has to roll into the pocket and how hard the cue hits.
# pot_chance leaves both out and takes long or hard pots for far easier than they are (at 0.03 deg,
# 2% speed and 0.25 mm): balls 1.3-2.5 m from a 115.9 mm pocket went in 86% of the time, not the 98%
# it says. Fitted 2027-01-01 on simulated single pots at 0.6-3 m/s: 3250 (101.6 mm) and 1797 (115.9 mm).
# (corner opening, error scale, extra tolerance, spread the arm adds at any distance,
#  tolerance lost per m/s above 1.3, tolerance lost per metre the ball rolls), angles in radians
FULL_CHANCE_FITS = ((0.1016, 2.935, 0.0743, 0.0238, 0.0071, 0.0185),
                    (0.1159, 4.451, 0.1592, 0.0441, 0.0106, 0.0364))
SOFT_SPEED = 1.3  # m/s, cue speed of an ordinary soft pot
FITTED_AIM_ERROR_DEG = 0.03


def full_pot_chance(cut_deg: float, cue_to_ghost: float, half_width_deg: float, to_pocket: float, speed: float,
                    aim_error_deg: float, camera_error_m: float, ball_diameter: float, corner_opening: float) -> float:
    """pot_chance for a ball `to_pocket` metres from the pocket, hit at cue speed `speed` (m/s)."""
    narrow, wide = FULL_CHANCE_FITS
    t = min(1.0, max(0.0, (corner_opening - narrow[0]) / (wide[0] - narrow[0])))
    scale, extra_tolerance, arm_spread, per_speed, per_metre = (n + t * (w - n) for n, w in zip(narrow[1:], wide[1:]))
    spread = math.hypot(
        scale * _object_ball_spread(cut_deg, cue_to_ghost, aim_error_deg, camera_error_m, ball_diameter),
        arm_spread * aim_error_deg / FITTED_AIM_ERROR_DEG)
    tolerance = (math.radians(half_width_deg) + extra_tolerance
                 - per_speed * (speed - SOFT_SPEED) - per_metre * to_pocket)
    return _share_inside(max(tolerance, 0.0), spread)


def _object_ball_spread(cut_deg: float, cue_to_ghost: float, aim_error_deg: float, camera_error_m: float,
                        ball_diameter: float) -> float:
    """How far off line the object ball leaves by contact geometry alone (radians, 1 sd)."""
    shift = math.hypot(cue_to_ghost * math.radians(aim_error_deg), math.sqrt(2) * camera_error_m)
    return shift / (ball_diameter * math.cos(math.radians(min(cut_deg, 85.0))))


def _share_inside(tolerance: float, spread: float) -> float:
    return 1.0 if spread <= 0 else math.erf(tolerance / (math.sqrt(2) * spread))


class PocketWindows:
    """The drop windows of one simulated table's pockets."""

    def __init__(self, physics: PhysicsSimulator):
        self.physics = physics
        self.ball_radius = physics.table.ball_radius
        segments = physics.pooltool_table.cushion_segments
        lines = [(physics.from_pooltool_position(s.p1), physics.from_pooltool_position(s.p2))
                 for s in segments.linear.values()]
        arcs = [(physics.from_pooltool_position(a.center), float(a.radius)) for a in segments.circular.values()]
        self.pockets = physics.pockets
        self.hole_radii = physics.pocket_radii
        # Per pocket, only the cushion pieces near it matter (a ball heading for the
        # pocket has already cleared the rest, or the path check catches it elsewhere).
        self._lines, self._arcs = [], []
        for pocket in self.pockets:
            near = 0.4
            self._lines.append(np.array([[*a, *b] for a, b in lines
                                         if _segment_distance(pocket, a, b) < near]).reshape(-1, 4))
            self._arcs.append(np.array([[*c, r] for c, r in arcs if math.dist(c, pocket) < near]).reshape(-1, 3))

    def window(self, ball: Position, pocket_index: int) -> Window | None:
        """The directions from `ball` that drop into this pocket, or None if none do.

        First the strict window (the ball touches nothing on the way in). When that is
        empty or very narrow, the window for a ball that brushes a cushion nose or jaw
        (GRAZE_M) and still drops, which the simulator allows far more often than the
        strict test says: on 119 test positions the strict test found no way in for 20
        that the simulator potted, and under half a degree for 24 more where it allowed
        3 degrees or more. Balls along a cushion were the worst hit.
        """
        strict = self._window(ball, pocket_index, 0.0)
        if strict is not None and strict.half_width_deg >= NARROW_DEG:
            return strict
        grazing = self._window(ball, pocket_index, GRAZE_M)
        if grazing is None or (strict is not None and strict.half_width_deg >= grazing.half_width_deg):
            return strict
        return grazing

    def _window(self, ball: Position, pocket_index: int, graze_m: float) -> Window | None:
        pocket = self.pockets[pocket_index]
        hole = self.hole_radii[pocket_index]
        centre = math.degrees(math.atan2(pocket[1] - ball[1], pocket[0] - ball[0]))
        offsets = _OFFSETS
        ok = _drops(*ball, *pocket, hole, np.radians(centre + offsets), self.ball_radius - graze_m,
                    self._lines[pocket_index], self._arcs[pocket_index])
        if not ok.any():
            return None
        # The widest run of directions that drop.
        best_start, best_len, start = 0, 0, None
        for i, good in enumerate(list(ok) + [False]):
            if good and start is None:
                start = i
            elif not good and start is not None:
                if i - start > best_len:
                    best_start, best_len = start, i - start
                start = None
        middle = offsets[best_start] + (best_len - 1) * STEP_DEG / 2
        return Window(direction_deg=centre + middle, half_width_deg=(best_len - 1) * STEP_DEG / 2)


def _segment_distance(p: Position, a: Position, b: Position) -> float:
    ax, ay = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / (ax * ax + ay * ay or 1e-12)))
    return math.dist(p, (a[0] + t * ax, a[1] + t * ay))


@jit(nopython=True, cache=True)
def _drops(bx, by, px, py, hole, angles, radius, lines, arcs):
    """For each direction: does the ball's path reach the hole without its centre coming within
    `radius` of a cushion line, or its edge past a jaw tip?"""
    dx, dy = px - bx, py - by
    ok = np.zeros(len(angles), dtype=np.bool_)
    for i in range(len(angles)):
        ux, uy = np.cos(angles[i]), np.sin(angles[i])
        # How far this direction travels before the ball's centre is inside the hole.
        along = dx * ux + dy * uy
        across_sq = (dx * dx + dy * dy) - along * along
        if across_sq >= hole * hole or along <= 0:
            continue
        travel = along - np.sqrt(hole * hole - across_sq)
        ok[i] = _path_clear(bx, by, ux, uy, travel, radius, lines, arcs)
    return ok


@jit(nopython=True, cache=True)
def _path_clear(bx, by, ux, uy, travel, radius, lines, arcs):
    """Does the path (`travel` long) stay `radius` away from every cushion segment and jaw tip?"""
    for k in range(len(arcs)):
        reach = arcs[k, 2] + radius
        if _to_path_sq(arcs[k, 0], arcs[k, 1], bx, by, ux, uy, travel) < reach * reach:
            return False
    ex, ey = bx + travel * ux, by + travel * uy  # where the path ends
    for k in range(len(lines)):
        x1, y1, x2, y2 = lines[k]
        # Ends of either segment against the other segment.
        near_sq = min(_to_segment_sq(bx, by, x1, y1, x2, y2), _to_segment_sq(ex, ey, x1, y1, x2, y2),
                      _to_path_sq(x1, y1, bx, by, ux, uy, travel), _to_path_sq(x2, y2, bx, by, ux, uy, travel))
        if near_sq < radius * radius:
            return False
        # Crossing: the cushion's ends lie on opposite sides of the path, and the path's ends on opposite sides of it.
        vx, vy = x2 - x1, y2 - y1
        side1 = ux * (y1 - by) - uy * (x1 - bx)
        side2 = ux * (y2 - by) - uy * (x2 - bx)
        side_b = vx * (by - y1) - vy * (bx - x1)
        side_e = vx * (ey - y1) - vy * (ex - x1)
        if side1 * side2 < 0 and side_b * side_e < 0:
            return False
    return True


@jit(nopython=True, cache=True)
def _to_segment_sq(px, py, x1, y1, x2, y2):
    vx, vy = x2 - x1, y2 - y1
    length_sq = vx * vx + vy * vy
    t = 0.0 if length_sq == 0 else min(max(((px - x1) * vx + (py - y1) * vy) / length_sq, 0.0), 1.0)
    return (px - (x1 + t * vx)) ** 2 + (py - (y1 + t * vy)) ** 2


@jit(nopython=True, cache=True)
def _to_path_sq(px, py, bx, by, ux, uy, travel):
    t = min(max((px - bx) * ux + (py - by) * uy, 0.0), travel)
    return (bx + t * ux - px) ** 2 + (by + t * uy - py) ** 2
