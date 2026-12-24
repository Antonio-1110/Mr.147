"""A tight rack takes the break with all its balls pushing at once (physics/rack_contact.py)."""

import dataclasses
import random

import numpy as np
import pytest

from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator
from mr147.physics.rack_contact import push_apart
from mr147.pool.layouts import eight_ball_rack
from mr147.pool.table import BALL_RADIUS, CHINESE_TABLE
from mr147.table_memory import TableState

MASS = 0.170097


def _push(positions, velocities):
    p, v, w = np.array(positions, float), np.array(velocities, float), np.zeros((len(positions), 3))
    push_apart(p, v, w, BALL_RADIUS, MASS, 0.95, 1.27, 0.635, (0.0, 0.0))
    return p, v, w


def test_two_balls_bounce_with_pooltools_restitution():
    _, v, _ = _push([(0, 0, 0), (2 * BALL_RADIUS + 1e-6, 0, 0)], [(8, 0, 0), (0, 0, 0)])
    assert v[1, 0] - v[0, 0] == pytest.approx(0.95 * 8, rel=0.02)
    assert v[:, 0].sum() == pytest.approx(8)


def test_a_rack_keeps_momentum_and_never_gains_energy():
    rack = eight_ball_rack(random.Random(1)).positions
    spots = [(rack["1"][0], rack["1"][1], 0)] + [(*p, 0) for b, p in rack.items() if b not in ("1", "white")]
    first = min(p[0] for p in spots)
    spots.insert(0, (first - 2 * BALL_RADIUS - 1e-6, 0.005, 0))
    speeds = np.zeros((len(spots), 3))
    speeds[0] = (10, 1, 0)
    _, v, w = _push(spots, speeds)
    assert v.sum(axis=0) == pytest.approx([10, 1, 0], abs=1e-6)
    energy = 0.5 * MASS * (v**2).sum() + 0.5 * 0.4 * MASS * BALL_RADIUS**2 * (w**2).sum()
    assert 0.6 < energy / (0.5 * MASS * 101) < 1.0


def test_only_a_tight_rack_on_a_table_that_asks_for_it():
    together = PhysicsSimulator(CHINESE_TABLE)
    one_by_one = PhysicsSimulator(dataclasses.replace(CHINESE_TABLE, rack_contact="one_by_one"))
    rack = eight_ball_rack(random.Random(2)).with_ball_at("white", (-1.1, 0.48))
    assert together._has_tight_rack(rack)
    shot = Shot(-15.5, 11.0)
    assert together.simulate(rack, shot).final_table != one_by_one.simulate(rack, shot).final_table

    few = TableState({"white": (-0.5, 0.1), "1": (0.3, 0.1), "2": (0.3575, 0.1)})
    assert not together._has_tight_rack(few)
    assert together.simulate(few, Shot(0.5, 3.0)).final_table == one_by_one.simulate(few, Shot(0.5, 3.0)).final_table


def test_break_motion_can_be_replayed():
    physics = PhysicsSimulator(CHINESE_TABLE)
    rack = eight_ball_rack(random.Random(3)).with_ball_at("white", (-1.1, 0.48))
    result, frames = physics.simulate_motion(rack, Shot(-15.5, 11.0), fps=30)
    assert result.first_ball_hit is not None and len(result.lowest_x) == 15
    assert set(frames[-1]) == set(result.final_table.positions)
