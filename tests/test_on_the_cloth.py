"""Camera error can place a ball a hair inside a cushion, another ball or a hole. Nothing may roll through."""

import math

import pytest

from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator
from mr147.pool.layouts import nine_ball_rack
from mr147.pool.table import CHINESE_TABLE, POOL_TABLE
from mr147.table_memory.table_state import TableState

R = POOL_TABLE.ball_radius
RAIL = POOL_TABLE.width / 2 - R  # the centre of a ball frozen to the long rail


@pytest.fixture(scope="module")
def physics():
    return PhysicsSimulator(POOL_TABLE)


@pytest.mark.parametrize("gap_mm", [0.05, 0.0, -0.05, -0.5, -1.0])
def test_a_ball_frozen_to_a_cushion_stays_out_of_the_wood(physics, gap_mm):
    ball = (0.3, RAIL - gap_mm / 1000)
    aim = math.degrees(math.atan2(ball[1] - 0.1, ball[0] - 0.1))
    for off in (-1.5, -0.5, 0.0, 0.5, 1.5):
        result = physics.simulate(TableState({"white": (0.1, 0.1), "1": ball}), Shot(aim + off, 1.0))
        assert result.first_ball_hit == "1"
        stop = result.final_table.positions.get("1")
        assert stop is None or stop[1] <= RAIL + 1e-6 or abs(stop[0]) > 1.15  # or in a corner's jaws


@pytest.mark.parametrize("gap_mm", [0.01, 0.0, -0.2, -1.0])
def test_touching_balls_push_each_other(physics, gap_mm):
    d = 2 * R + gap_mm / 1000
    after = physics.simulate(TableState({"white": (-0.5, 0.0), "1": (0.0, 0.0), "2": (d, 0.0)}), Shot(0.3, 1.5))
    assert math.dist(after.final_table.positions["2"], (d, 0.0)) > 0.05
    frozen = physics.simulate(TableState({"white": (-d, 0.0), "1": (0.0, 0.0)}), Shot(10.0, 1.5))
    assert frozen.first_ball_hit == "1"


def test_a_cue_ball_seen_over_the_edge_of_a_hole_can_be_played(physics):
    table = TableState({"white": (1.2705186, -0.6096998), "1": (0.0, 0.0)})  # standard test, 9-ball table 9049
    corner = min(range(6), key=lambda i: math.dist(physics.pockets[i], table.positions["white"]))
    assert math.dist(table.positions["white"], physics.pockets[corner]) < physics.pocket_radii[corner]
    result = physics.simulate(table, Shot(153.0, 1.7))
    assert "white" in result.final_table.positions and result.first_ball_hit == "1"


def test_balls_in_the_clear_and_tight_racks_are_left_alone(physics):
    table = TableState({"white": (0.0, 0.0), "1": (0.3, 0.2), "2": (-1.0, 0.5)})
    assert physics.on_the_cloth(table) is table
    import random

    rack = nine_ball_rack(random.Random(1))
    if physics._has_tight_rack(rack):
        assert physics.on_the_cloth(rack) is rack


def test_every_ball_comes_out_clear_in_a_corner():
    for game in (POOL_TABLE, CHINESE_TABLE):
        physics = PhysicsSimulator(game)
        x, y = game.length / 2 - game.ball_radius, game.width / 2 - game.ball_radius
        table = physics.on_the_cloth(TableState({"white": (0.5, y + 0.0004), "1": (0.5 + 2 * R - 0.0006, y + 0.0004),
                                                 "2": (x + 0.0007, 0.2)}))
        p = table.positions
        assert math.dist(p["white"], p["1"]) >= 2 * game.ball_radius
        assert p["white"][1] <= y and p["1"][1] <= y and p["2"][0] <= x
        assert math.dist(p["white"], (0.5, y)) < 0.002
        assert physics.on_the_cloth(table) is table
