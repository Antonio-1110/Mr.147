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

from mr147.physics import PhysicsSimulator
from mr147.snooker.table import Position

SEARCH_HALF_WIDTH_DEG = 30.0  # look this far either side of the line to the pocket centre
STEP_DEG = 0.1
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


# Fitted on 296 simulated single pots (pooltool, 9-ball table, aim error 0.03 deg,
# camera 0.5 mm): the chance the planner really got, against this formula. The fit
# says the object ball goes about 1.8x as far off line as the simple contact
# geometry predicts (throw, spin, the cue ball's own error), and balls slightly
# outside the window still drop about 2.7 degrees beyond it (rattles in off a jaw).
CHANCE_ERROR_SCALE = 1.79
CHANCE_EXTRA_TOLERANCE_RAD = 0.047


def pot_chance(cut_deg: float, cue_to_ghost: float, half_width_deg: float, aim_error_deg: float,
               camera_error_m: float, ball_diameter: float) -> float:
    """About how often a direct pot goes in with this much arm and camera error (0..1).

    An aim error moves the contact point sideways by (distance x angle); that turns the
    object ball by (sideways shift / ball diameter / cos(cut)). Each ball's position
    error moves the contact point too. The ball drops while it stays inside the window.
    """
    shift = math.hypot(cue_to_ghost * math.radians(aim_error_deg), math.sqrt(2) * camera_error_m)
    cos_cut = math.cos(math.radians(min(cut_deg, 85.0)))
    spread = CHANCE_ERROR_SCALE * shift / (ball_diameter * cos_cut)  # radians, 1 sd
    tolerance = math.radians(half_width_deg) + CHANCE_EXTRA_TOLERANCE_RAD
    if spread <= 0:
        return 1.0
    return math.erf(tolerance / (math.sqrt(2) * spread))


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
        offsets = np.arange(-SEARCH_HALF_WIDTH_DEG, SEARCH_HALF_WIDTH_DEG + STEP_DEG / 2, STEP_DEG)
        angles = np.radians(centre + offsets)
        ux, uy = np.cos(angles), np.sin(angles)

        # How far each direction travels before its centre is inside the hole.
        bx, by = ball
        px, py = pocket[0] - bx, pocket[1] - by
        along = px * ux + py * uy
        across_sq = (px * px + py * py) - along * along
        inside = across_sq < hole * hole
        travel = np.where(inside, along - np.sqrt(np.maximum(hole * hole - across_sq, 0.0)), np.inf)
        ok = inside & (along > 0)

        r = self.ball_radius - graze_m
        for x1, y1, x2, y2 in self._lines[pocket_index]:
            ok &= _clears_segment(bx, by, ux, uy, travel, x1, y1, x2, y2, r)
        for cx, cy, cr in self._arcs[pocket_index]:
            ok &= _clears_circle(bx, by, ux, uy, travel, cx, cy, cr + r)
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


def _clears_circle(bx, by, ux, uy, travel, cx, cy, radius):
    """True where the ball centre's path (up to `travel`) stays `radius` away from the point."""
    dx, dy = cx - bx, cy - by
    t = np.clip(dx * ux + dy * uy, 0.0, travel)
    ex, ey = bx + t * ux - cx, by + t * uy - cy
    return ex * ex + ey * ey >= radius * radius


def _clears_segment(bx, by, ux, uy, travel, x1, y1, x2, y2, radius):
    """True where the path (a segment from the ball, `travel` long) stays `radius` away from the cushion segment."""
    t_end = np.where(np.isfinite(travel), travel, 0.0)
    ex, ey = bx + t_end * ux, by + t_end * uy  # where each path ends
    # Ends of either segment against the other segment.
    near = np.minimum.reduce([
        _point_to_segment(bx, by, x1, y1, x2, y2) + 0 * ux,
        _point_to_segment(ex, ey, x1, y1, x2, y2),
        _point_to_path(x1, y1, bx, by, ux, uy, t_end),
        _point_to_path(x2, y2, bx, by, ux, uy, t_end),
    ])
    # Crossing: the cushion's ends lie on opposite sides of the path, and the path's ends on opposite sides of it.
    vx, vy = x2 - x1, y2 - y1
    side1 = ux * (y1 - by) - uy * (x1 - bx)
    side2 = ux * (y2 - by) - uy * (x2 - bx)
    side_b = vx * (by - y1) - vy * (bx - x1)
    side_e = vx * (ey - y1) - vy * (ex - x1)
    crosses = (side1 * side2 < 0) & (side_b * side_e < 0)
    return (near >= radius) & ~crosses


def _point_to_segment(px, py, x1, y1, x2, y2):
    vx, vy = x2 - x1, y2 - y1
    t = np.clip(((px - x1) * vx + (py - y1) * vy) / (vx * vx + vy * vy or 1e-12), 0.0, 1.0)
    return np.hypot(px - (x1 + t * vx), py - (y1 + t * vy))


def _point_to_path(px, py, bx, by, ux, uy, t_end):
    t = np.clip((px - bx) * ux + (py - by) * uy, 0.0, t_end)
    return np.hypot(bx + t * ux - px, by + t * uy - py)
