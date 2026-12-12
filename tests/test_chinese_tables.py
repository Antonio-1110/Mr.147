"""Chinese 8-ball tables: one place for the sizes, used by the physics and the picture maker.

Small, fast checks (Tony's rule: test generation code small before a real run).
"""

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from mr147.physics import PhysicsSimulator
from mr147.pool.table import AMERICAN_TABLE, CHINESE_TABLE, TABLES, chinese_table, with_pockets
from mr147.vision import table as T


def test_chinese_table_numbers():
    t = chinese_table()
    assert t == CHINESE_TABLE == TABLES["chinese"]
    assert (t.length, t.width, t.ball_diameter) == (2.54, 1.27, 0.05715)
    assert (t.corner_pocket_opening, t.middle_pocket_opening) == (0.085, 0.090)
    assert t.jaws == "rounded"


def test_measured_pockets_change_only_the_pockets():
    hall = with_pockets(CHINESE_TABLE, 0.082, 0.088)
    assert (hall.corner_pocket_opening, hall.middle_pocket_opening) == (0.082, 0.088)
    assert (hall.name, hall.jaws, hall.length, hall.width) == ("chinese", "rounded", 2.54, 1.27)


def _pot_angles(physics, middle: bool) -> int:
    """How many of 0, 5, ... 45 degrees off straight still drop (in the test_table_kinds shot)."""
    from test_table_kinds import _pot

    return sum(_pot(physics, middle, a) for a in range(0, 50, 5))


@pytest.mark.parametrize("corner,middle", [(0.080, 0.085), (0.085, 0.090), (0.090, 0.100)])
def test_straight_pots_drop_at_every_measured_size(corner, middle):
    from test_table_kinds import _pot

    physics = PhysicsSimulator(with_pockets(CHINESE_TABLE, corner, middle))
    for mid in (False, True):
        assert _pot(physics, mid, 0) and _pot(physics, mid, 10)


def test_tighter_pockets_take_fewer_angles():
    tight, loose = (PhysicsSimulator(with_pockets(CHINESE_TABLE, c, m)) for c, m in ((0.080, 0.085), (0.095, 0.105)))
    american = PhysicsSimulator(AMERICAN_TABLE)
    for mid in (False, True):
        assert _pot_angles(tight, mid) < _pot_angles(loose, mid) <= _pot_angles(american, mid)


def test_a_ball_trapped_in_rounded_jaws_does_not_hang_the_simulator():
    """80 mm corners, 45 degrees off straight: the ball bounces between the jaws for ever."""
    import time

    from test_table_kinds import _pot

    physics = PhysicsSimulator(with_pockets(CHINESE_TABLE, 0.080, 0.085))
    started = time.time()
    assert not _pot(physics, False, 45)
    assert time.time() - started < 15


# ---- the picture maker -------------------------------------------------------------


def test_american_pictures_are_unchanged():
    assert (T.POOL.corner_pocket_r, T.POOL.middle_pocket_r, T.POOL.middle_pocket_offset) == (0.062, 0.067, 0.025)
    assert (T.POOL.name, T.POOL.jaws) == ("american", "angled")


def test_chinese_pictures_use_the_physics_numbers():
    spec = T.CHINESE_POOL
    assert (spec.length, spec.width, spec.ball_d) == (CHINESE_TABLE.length, CHINESE_TABLE.width, CHINESE_TABLE.ball_diameter)
    assert (spec.corner_opening, spec.middle_opening) == (0.085, 0.090)
    assert spec.jaws == "rounded" and spec.classes == T.POOL.classes  # same labels: one detector for both
    assert spec.corner_pocket_r < T.POOL.corner_pocket_r - 0.01
    assert spec.middle_pocket_r < T.POOL.middle_pocket_r - 0.01
    # The drawn middle hole is about as wide as the opening where it meets the cushion line.
    chord = 2 * math.sqrt(spec.middle_pocket_r ** 2 - spec.middle_pocket_offset ** 2)
    assert abs(chord - spec.middle_opening) < 0.006
    # Measured pockets reach the pictures too.
    hall = T.pool_spec(with_pockets(CHINESE_TABLE, 0.080, 0.085))
    assert hall.corner_pocket_r < spec.corner_pocket_r and hall.middle_pocket_r < spec.middle_pocket_r


def test_chinese_layouts_keep_balls_out_of_the_pockets():
    from mr147.vision.layouts import random_layout

    rng = np.random.default_rng(3)
    for _ in range(30):
        for b in random_layout(rng, T.CHINESE_POOL):
            assert abs(b.x) <= 1.27 - T.CHINESE_POOL.ball_r and abs(b.y) <= 0.635 - T.CHINESE_POOL.ball_r
            for px, py, pr in T.CHINESE_POOL.pockets:
                assert math.hypot(b.x - px, b.y - py) > pr * 0.9


def test_a_chinese_table_renders_with_all_pockets_labelled(renderer):
    from mr147.vision.generate import label_view
    from mr147.vision.layouts import random_layout
    from mr147.vision.scene import CameraPose, random_look

    rng = np.random.default_rng(2)
    spec = T.CHINESE_POOL
    balls = random_layout(rng, spec)
    renderer.build(balls, random_look(rng, spec), spec)
    # Standing behind the head rail, looking down the table: the far corners and both
    # middles in view (the near corners are under the camera's feet).
    renderer.set_camera(CameraPose((-2.6, 0.0, 1.6), (0.3, 0.0, 0.0), 60.0))
    rgb, ids = renderer.render_frame()
    rows, _, pockets = label_view(renderer, balls, ids, spec)
    pocket_rows = [r for r in rows if r.startswith(f"{spec.class_id['pocket']} ")]
    assert len(pocket_rows) >= 4
    assert rgb.std() > 5  # a picture, not a blank frame


def test_generator_makes_a_small_mixed_set(renderer, tmp_path):
    """--table mixed: some layouts on each kind of table, written down in the meta files."""
    out = tmp_path / "synth"
    subprocess.run([sys.executable, "-m", "mr147.vision.generate", "--game", "pool", "--table", "mixed",
                    "--chinese-share", "0.5", "--pockets", "84,88", "--out", str(out), "--layouts", "6",
                    "--views", "1", "--width", "320", "--height", "180", "--seed", "1"],
                   check=True, capture_output=True, env=os.environ)
    metas = [json.loads(p.read_text()) for p in sorted((out / "meta").glob("*.json"))]
    assert len(metas) == 6
    kinds = {m["table"] for m in metas}
    assert kinds == {"american", "chinese"}
    measured = T.pool_spec(with_pockets(CHINESE_TABLE, 0.084, 0.088))
    for m in metas:
        if m["table"] == "chinese":
            assert m["pocket_r"] == [measured.corner_pocket_r, measured.middle_pocket_r]
    assert len(list((out / "labels").rglob("*.txt"))) == 6
