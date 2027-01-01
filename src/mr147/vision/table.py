"""Table and ball facts for snooker and pool, in metres.

Coordinates: table centre is (0, 0), x runs along the length (baulk / head end
is -x), y across the width, z up. The cloth surface is z = 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from mr147.game_table import GameTable
from mr147.pool.table import AMERICAN_TABLE, CHINESE_TABLE


@dataclass(frozen=True)
class TableSpec:
    game: str  # "snooker" or "pool"
    length: float  # playing area between cushion faces
    width: float
    ball_d: float
    cloth_height: float  # cloth surface above the floor
    cushion_h: float  # cushion nose above the cloth
    corner_pocket_r: float
    middle_pocket_r: float
    middle_pocket_offset: float  # how far the middle pocket centre sits behind the cushion line
    classes: tuple[str, ...]  # label names, in label-number order
    cushion_w: float = 0.05
    rail_w: float = 0.13
    rail_h: float = 0.045
    name: str = ""  # table kind: "snooker", "american" or "chinese"
    jaws: str = "angled"  # pocket jaws: "angled" (American pool) or "rounded" (snooker, Chinese 8-ball)
    corner_opening: float | None = None  # gap between the jaw noses, when known (pool tables)
    middle_opening: float | None = None

    @property
    def ball_r(self) -> float:
        return self.ball_d / 2

    @property
    def class_id(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.classes)}

    @property
    def pockets(self) -> list[tuple[float, float, float]]:
        """Pocket centres (x, y) and radius."""
        hl, hw, c, m = self.length / 2, self.width / 2, self.corner_pocket_r, self.middle_pocket_r
        o = self.middle_pocket_offset
        return [(-hl, -hw, c), (-hl, hw, c), (hl, -hw, c), (hl, hw, c), (0.0, -hw - o, m), (0.0, hw + o, m)]

    @property
    def diamonds(self) -> list[tuple[float, float, float]]:
        """The dots set into the rails (x, y, z): pool tables have 18, snooker tables none."""
        if self.game != "pool":
            return []
        x_rail = self.length / 2 + self.cushion_w + self.rail_w / 2
        y_rail = self.width / 2 + self.cushion_w + self.rail_w / 2
        long_side = [(-self.length / 2 + k * self.length / 8, sy * y_rail) for k in (1, 2, 3, 5, 6, 7) for sy in (-1, 1)]
        short_side = [(sx * x_rail, -self.width / 2 + k * self.width / 4) for k in (1, 2, 3) for sx in (-1, 1)]
        return [(x, y, self.rail_h) for x, y in long_side + short_side]


# --------------------------------------------------------------------------- snooker

# Class names in label order. All 15 reds share one class. Pockets are labelled
# too, because their known positions let us work out where the camera is.
CLASSES = ("red", "yellow", "green", "brown", "blue", "pink", "black", "white", "pocket")

SNOOKER = TableSpec("snooker", 3.569, 1.778, 0.0525, 0.86, 0.037, 0.075, 0.068, 0.02, CLASSES,
                    name="snooker", jaws="rounded")

# Kept as plain names because the snooker layout code reads them a lot.
LENGTH, WIDTH, BALL_D = SNOOKER.length, SNOOKER.width, SNOOKER.ball_d
BALL_R = BALL_D / 2
CLOTH_HEIGHT = SNOOKER.cloth_height
POCKETS = SNOOKER.pockets

BAULK_X = -LENGTH / 2 + 0.737  # baulk line, measured from the baulk cushion
D_RADIUS = 0.292

# Base colours (0..1). The generator jitters these a little.
BALL_RGB = {
    "red": (0.62, 0.03, 0.03),
    "yellow": (0.95, 0.78, 0.06),
    "green": (0.02, 0.38, 0.14),
    "brown": (0.36, 0.17, 0.06),
    "blue": (0.04, 0.13, 0.58),
    "pink": (0.95, 0.48, 0.58),
    "black": (0.02, 0.02, 0.02),
    "white": (0.93, 0.93, 0.88),
}

# Colour spots (x, y).
SPOTS = {
    "yellow": (BAULK_X, -D_RADIUS),
    "brown": (BAULK_X, 0.0),
    "green": (BAULK_X, D_RADIUS),
    "blue": (0.0, 0.0),
    "pink": (LENGTH / 4, 0.0),
    "black": (LENGTH / 2 - 0.324, 0.0),
}

# --------------------------------------------------------------------------- pool

# Label 0 is the cue ball, then label n is ball number n.
POOL_CLASSES = ("cue",) + tuple(str(n) for n in range(1, 16)) + ("pocket",)

# 9-foot tables (2.54 x 1.27 m playing area), 57.15 mm balls. The sizes and pocket
# openings come from mr147.pool.table, the one place they live. The pockets drawn here
# grow and shrink with the opening, starting from the American table's (hole radius
# 62 mm corners, 67 mm middles, middle hole centre 25 mm behind the cushion line).
_AMERICAN_HOLES = (0.062, 0.067, 0.025)


def pool_spec(table: GameTable) -> TableSpec:
    """How to draw a pool table (mr147.pool.table's GameTable) in the training images."""
    corner, middle, set_back = _AMERICAN_HOLES
    c = table.corner_pocket_opening / AMERICAN_TABLE.corner_pocket_opening
    m = table.middle_pocket_opening / AMERICAN_TABLE.middle_pocket_opening
    return TableSpec("pool", table.length, table.width, table.ball_diameter, 0.78, 0.040,
                     round(corner * c, 4), round(middle * m, 4), round(set_back * m, 4), POOL_CLASSES,
                     cushion_w=0.05, rail_w=0.14, rail_h=0.045, name=table.name, jaws=table.jaws,
                     corner_opening=table.corner_pocket_opening, middle_opening=table.middle_pocket_opening)


POOL = pool_spec(AMERICAN_TABLE)
CHINESE_POOL = pool_spec(CHINESE_TABLE)
POOL_TABLES = {"american": POOL, "chinese": CHINESE_POOL}  # pool table kinds, for --table

POOL_HEAD_X = -POOL.length / 4  # head string / head spot
POOL_FOOT_X = POOL.length / 4  # foot spot, where the rack goes

# Ball colours for 1-8; 9-15 are white balls with a stripe of the colour of n - 8.
POOL_RGB = {
    1: (0.95, 0.72, 0.04),  # yellow
    2: (0.04, 0.14, 0.62),  # blue
    3: (0.78, 0.05, 0.04),  # red
    4: (0.30, 0.08, 0.46),  # purple
    5: (0.96, 0.40, 0.05),  # orange
    6: (0.02, 0.42, 0.16),  # green
    7: (0.42, 0.06, 0.07),  # maroon
    8: (0.02, 0.02, 0.02),  # black
}

SPECS = {"snooker": SNOOKER, "pool": POOL}


@dataclass
class Ball:
    name: str  # class name, e.g. "red", "pink", "cue", "9"
    x: float
    y: float
    index: int = 0  # 0..14 for snooker reds, 0 otherwise

    @property
    def label(self) -> str:
        return f"red{self.index + 1}" if self.name == "red" else self.name


def off_cloth(centre, half_l: float, half_w: float):
    """Moves points (relative to `centre`) that lie over the playing area onto its edge.

    The pocket's rail-level parts (the cut-out, liner and cap) must stop at the cushion
    line; drawn as full circles they would hover over the cloth like a black lid.
    Corner pockets sit on the playing area's corner, so their points go to the corner.
    """
    px, py = centre
    corner = abs(abs(px) - half_l) < 1e-6 and abs(abs(py) - half_w) < 1e-6

    def snap(x: float, y: float) -> tuple[float, float]:
        wx, wy = px + x, py + y
        if abs(wx) >= half_l or abs(wy) >= half_w:
            return x, y
        if corner:
            return 0.0, 0.0
        if half_l - abs(wx) < half_w - abs(wy):
            return math.copysign(half_l, wx) - px, y
        return x, math.copysign(half_w, wy) - py

    return snap
