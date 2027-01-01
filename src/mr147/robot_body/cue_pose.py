"""Where the cue has to be for a shot. Nothing here depends on which robot plays it.

World coordinates: the table's x and y (metres, centre of the table), z up from the floor.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from mr147.game_table import GameTable
from mr147.interfaces.cue_arm import Shot
from mr147.table_memory.table_state import TableState

# Heights and widths the planner never needed. Typical full-size snooker values: measure yours.
RAIL_HEIGHT = 0.040  # top of the cushion rail above the cloth
RAIL_WIDTH = 0.16  # cushion face to the outside edge of the table

TIP_RADIUS = 0.0053  # a snooker tip is 9.5-11 mm across
SHAFT_RADIUS = 0.009
BUTT_RADIUS = 0.0125  # the thick half, from BUTT_FROM metres behind the tip
BUTT_FROM = 0.75
CLEARANCE = 0.003
BRIDGE_LENGTH = 0.25  # bridge to the cue ball
# The bridge point is the V of the hand, which the shaft rests in, so it sits on the cue's axis.
MAX_ELEVATION_DEG = 20.0


@dataclass(frozen=True)
class CuePose:
    """The cue line for one shot, at the moment the tip touches the cue ball."""

    shot: Shot  # with the elevation raised if the rail or a ball was in the way
    axis: np.ndarray  # unit vector, butt to tip
    right: np.ndarray  # unit vector to the right of the cue
    up: np.ndarray  # unit vector square to the cue, upwards
    ball_centre: np.ndarray
    tip_at_contact: np.ndarray  # the foremost point of the tip, on the cue's axis
    bridge: np.ndarray

    def tip(self, travel: float) -> np.ndarray:
        """Tip position `travel` metres past contact (negative = before it)."""
        return self.tip_at_contact + travel * self.axis


def cue_axes(direction_deg: float, elevation_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d, e = math.radians(direction_deg), math.radians(elevation_deg)
    axis = np.array([math.cos(e) * math.cos(d), math.cos(e) * math.sin(d), -math.sin(e)])
    right = np.array([math.sin(d), -math.cos(d), 0.0])
    return axis, right, np.cross(right, axis)


def ball_centre(position: tuple[float, float], table: GameTable) -> np.ndarray:
    return np.array([position[0], position[1], table.cloth_height + table.ball_diameter / 2])


def _line(shot: Shot, centre: np.ndarray, radius: float):
    """The cue's axis for this shot: a point on it at contact, and its directions."""
    axis, right, up = cue_axes(shot.direction_deg, shot.elevation_deg)
    # The tip is a small ball of TIP_RADIUS touching the cue ball where `side` and `height` say.
    a, b = shot.side, shot.height
    normal = a * right + b * up - math.sqrt(max(0.0, 1 - a * a - b * b)) * axis
    tip_centre = centre + (radius + TIP_RADIUS) * normal
    return tip_centre + TIP_RADIUS * axis, axis, right, up


def distance_to_cushion(position: tuple[float, float], direction_deg: float, table: GameTable) -> float:
    """How far behind the ball (against the shot direction) the cushion face is."""
    d = math.radians(direction_deg)
    back = (-math.cos(d), -math.sin(d))
    distances = []
    for p, step, half in zip(position, back, (table.length / 2, table.width / 2)):
        if abs(step) > 1e-9:
            distances.append((math.copysign(half, step) - p) / step)
    return max(0.0, min(distances))


def _thickness(behind_tip: float) -> float:
    return BUTT_RADIUS if behind_tip > BUTT_FROM else SHAFT_RADIUS


def _clears_everything(shot: Shot, table_state: TableState, table: GameTable) -> bool:
    radius = table.ball_diameter / 2
    centre = ball_centre(table_state.positions[table.cue_ball], table)
    tip, axis, *_ = _line(shot, centre, radius)

    # The rail: the cue must be above it where it crosses the cushion face.
    flat = math.cos(math.radians(shot.elevation_deg))
    to_cushion = distance_to_cushion(table_state.positions[table.cue_ball], shot.direction_deg, table)
    s = max(0.0, to_cushion - radius) / flat  # metres back from the tip along the cue
    if (tip - s * axis)[2] < table.cloth_height + RAIL_HEIGHT + _thickness(s) + CLEARANCE:
        return False

    # Other balls behind the cue ball.
    for ball_id, position in table_state.positions.items():
        if ball_id == table.cue_ball:
            continue
        other = ball_centre(position, table)
        s = float(np.dot(tip - other, axis))  # how far back along the cue the ball is
        if s <= 0:
            continue
        if np.linalg.norm(tip - s * axis - other) < radius + _thickness(s) + CLEARANCE:
            return False
    return True


def cue_pose(shot: Shot, table_state: TableState, table: GameTable,
             max_elevation_deg: float = MAX_ELEVATION_DEG) -> CuePose | None:
    """The cue line and bridge point for `shot`. None if the cue can't get there at all."""
    if shot.side**2 + shot.height**2 >= 1:
        return None
    elevation = shot.elevation_deg
    while elevation <= max_elevation_deg:
        raised = replace(shot, elevation_deg=elevation)
        if _clears_everything(raised, table_state, table):
            radius = table.ball_diameter / 2
            centre = ball_centre(table_state.positions[table.cue_ball], table)
            tip, axis, right, up = _line(raised, centre, radius)
            return CuePose(raised, axis, right, up, centre, tip, tip - BRIDGE_LENGTH * axis)
        elevation += 0.5
    return None


def shot_from_tip(tip: np.ndarray, velocity: np.ndarray, axis: np.ndarray, ball: np.ndarray, radius: float) -> Shot:
    """The reverse: the shot a moving cue actually plays, given its tip as it reaches the ball.

    tip, velocity and axis are what the cue is really doing; ball is the cue ball's centre.
    """
    axis = axis / np.linalg.norm(axis)
    direction = math.degrees(math.atan2(axis[1], axis[0]))
    elevation = math.degrees(math.asin(-axis[2]))
    _, right, up = cue_axes(direction, elevation)
    offset = tip - ball
    reach = radius + TIP_RADIUS
    # A tip moving sideways as well as forwards sends the ball a little that way.
    moving = math.degrees(math.atan2(velocity[1], velocity[0]))
    return Shot(
        direction_deg=moving,
        speed=float(np.dot(velocity, axis)),
        side=float(np.dot(offset, right)) / reach,
        height=float(np.dot(offset, up)) / reach,
        elevation_deg=elevation,
    )
