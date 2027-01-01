"""The faster simulation loop must give exactly what pooltool's own loop gives."""

import random

import pytest

from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator
from mr147.pool.layouts import random_pool_table
from mr147.pool.table import TABLES
from mr147.snooker.table import SNOOKER_TABLE

ALL_TABLES = {**TABLES, "snooker": SNOOKER_TABLE}


@pytest.mark.parametrize("name", ALL_TABLES)
def test_same_result_as_pooltools_own_loop(name):
    physics, rng = PhysicsSimulator(ALL_TABLES[name]), random.Random(1)
    for _ in range(60):
        table = random_pool_table(rng, rng.sample(range(1, 16), rng.randint(1, 15)))
        shot = Shot(rng.uniform(0, 360), rng.uniform(0.4, 9.0), side=rng.uniform(-0.4, 0.4), height=rng.uniform(-0.6, 0.6))
        slow = physics._read_result(physics._run(table, shot, keep_history=True), table.positions["white"])
        assert physics.simulate(table, shot) == slow
