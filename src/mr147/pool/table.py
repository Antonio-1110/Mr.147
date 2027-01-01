"""Pool tables: size, ball size, pockets and spots.

Two kinds of 9-foot table, the same size but with different pockets:

    AMERICAN_TABLE  American pool (9-ball, 8-ball): WPA sizes, angled jaws, wide pockets
    CHINESE_TABLE   Chinese 8-ball (heyball): rounded snooker-style jaws, tight pockets

TABLES maps a name to each, for `pool.play --table`.

Same coordinates as snooker (mr147.snooker.table): metres, (0, 0) at the centre,
x along the length, y across. The head end, where you break from, is negative x.

This file is the one place these numbers live. Vision should read them from
here (tests/test_table_numbers.py checks the two agree).
"""

import dataclasses
import math

from mr147.game_table import GameTable

Position = tuple[float, float]

# Playing area, between the cushion faces.
TABLE_LENGTH = 2.54
TABLE_WIDTH = 1.27
CLOTH_HEIGHT = 0.78  # floor to cloth
BALL_DIAMETER = 0.05715
BALL_RADIUS = BALL_DIAMETER / 2

CORNER_POCKET_RADIUS = 0.062
MIDDLE_POCKET_RADIUS = 0.067
MIDDLE_POCKET_SET_BACK = 0.025
POCKETS: list[Position] = [
    (-TABLE_LENGTH / 2, -TABLE_WIDTH / 2),
    (-TABLE_LENGTH / 2, TABLE_WIDTH / 2),
    (TABLE_LENGTH / 2, -TABLE_WIDTH / 2),
    (TABLE_LENGTH / 2, TABLE_WIDTH / 2),
    (0.0, -TABLE_WIDTH / 2 - MIDDLE_POCKET_SET_BACK),
    (0.0, TABLE_WIDTH / 2 + MIDDLE_POCKET_SET_BACK),
]

# Pocket openings (the gap between the cushion jaws). Pool rules allow
# 4.5-4.625 inches for corners and 5-5.125 inches for middles: these are the middle of that.
CORNER_POCKET_OPENING = 0.1159
MIDDLE_POCKET_OPENING = 0.1286

# The head string is the line a quarter of the way in from the head end. After a
# scratch on the break, the cue ball goes anywhere behind it (in the "kitchen").
HEAD_STRING_X = -TABLE_LENGTH / 4
HEAD_SPOT: Position = (HEAD_STRING_X, 0.0)
# The rack goes on the foot spot. A respotted ball goes back here.
FOOT_SPOT: Position = (TABLE_LENGTH / 4, 0.0)

# Everything the shot chooser and simulator need, in one place.
AMERICAN_TABLE = POOL_TABLE = GameTable(
    name="american",
    length=TABLE_LENGTH,
    width=TABLE_WIDTH,
    ball_diameter=BALL_DIAMETER,
    corner_pocket_opening=CORNER_POCKET_OPENING,
    middle_pocket_opening=MIDDLE_POCKET_OPENING,
    simulator_style="pool",
    rack_contact="together",
    cloth_height=CLOTH_HEIGHT,
)

# Chinese 8-ball (heyball). The playing area and balls are the same as American pool:
# tournament tables (Star, Joy) are 2540 x 1270 mm; the WPA heyball rules say 2540 x 1260
# +-9 mm, so 1270 is inside the rules. The pockets are what differ: rounded snooker-style
# jaws that throw out a ball that clips them, and much tighter openings.
# No rule book gives the openings (checked 2026-12: WPA heyball rules, CBSA pages, makers).
# Makers list about 85 mm for the corners (Joy Q8: "85 mm wide open"); Chinese table
# guides give 85-90 mm and say the middles are a little wider than the corners.
# So: 85 mm corners, 90 mm middles. MEASURE THEM on the hall's table and pass the real
# numbers to chinese_table() (or `pool.play --pockets 85,90`).
CHINESE_CORNER_POCKET_OPENING = 0.085
CHINESE_MIDDLE_POCKET_OPENING = 0.090


def chinese_table(corner_opening: float = CHINESE_CORNER_POCKET_OPENING,
                  middle_opening: float = CHINESE_MIDDLE_POCKET_OPENING,
                  length: float = TABLE_LENGTH, width: float = TABLE_WIDTH) -> GameTable:
    """A Chinese 8-ball table, in metres. The defaults are a typical tournament table;
    give a hall's measured numbers to simulate (and render) that table instead."""
    return GameTable(
        name="chinese",
        length=length,
        width=width,
        ball_diameter=BALL_DIAMETER,
        corner_pocket_opening=corner_opening,
        middle_pocket_opening=middle_opening,
        simulator_style="pool",
        jaws="rounded",
        rack_contact="together",
        cloth_height=CLOTH_HEIGHT,
    )


CHINESE_TABLE = chinese_table()


def with_pockets(table: GameTable, corner_opening: float, middle_opening: float) -> GameTable:
    """The same table with other pocket openings (metres), e.g. ones measured in a hall."""
    return dataclasses.replace(table, corner_pocket_opening=corner_opening, middle_pocket_opening=middle_opening)


TABLES = {"american": AMERICAN_TABLE, "chinese": CHINESE_TABLE}


def is_on_table(position: Position, slack: float = 0.0) -> bool:
    """Could a ball centre be at this position? `slack` allows for measurement error.

    A ball hanging in a pocket's jaws sticks out past the cushion line, but it is
    still on the table.
    """
    x, y = position
    if abs(x) <= TABLE_LENGTH / 2 - BALL_RADIUS + slack and abs(y) <= TABLE_WIDTH / 2 - BALL_RADIUS + slack:
        return True
    return any(
        distance(position, pocket) <= radius + BALL_RADIUS + slack
        for pocket, radius in zip(POCKETS, (CORNER_POCKET_RADIUS,) * 4 + (MIDDLE_POCKET_RADIUS,) * 2)
    ) and abs(x) <= TABLE_LENGTH / 2 + slack and abs(y) <= TABLE_WIDTH / 2 + MIDDLE_POCKET_SET_BACK + slack


def is_behind_head_string(position: Position) -> bool:
    """Is this cue ball position allowed after a scratch on the break?"""
    return position[0] < HEAD_STRING_X and is_on_table(position)


def free_head_spot(balls: list[Position]) -> Position:
    """Where to put the cue ball behind the head string: the head spot, or the nearest place along
    the string with room for it (another ball may lie there)."""
    room = 1.5 * POOL_TABLE.ball_diameter
    steps = sorted((k * 0.03 for k in range(-18, 19)), key=abs)
    return next(((HEAD_STRING_X, y) for y in steps
                 if all(math.dist((HEAD_STRING_X, y), b) >= room for b in balls)), HEAD_SPOT)


def respot_position(occupied: list[Position]) -> Position:
    """Where a respotted ball goes: the foot spot, or the nearest free place behind it
    on the centre line, towards the foot cushion."""
    x = FOOT_SPOT[0]
    while any(distance((x, 0.0), p) < BALL_DIAMETER for p in occupied):
        x += 0.001
        if x > TABLE_LENGTH / 2 - BALL_RADIUS:  # no room behind: try in front instead
            x = FOOT_SPOT[0]
            while any(distance((x, 0.0), p) < BALL_DIAMETER for p in occupied):
                x -= 0.001
            break
    return (x, 0.0)


def distance(a: Position, b: Position) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])
