"""Helpers make planning faster; they must never change what is chosen."""

import random
import threading

import pytest

from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator, SimulatorWithHelpers
from mr147.pool.break_shot import BreakPlanner, BreakSettings
from mr147.pool.nine_ball import NineBallGame
from mr147.pool.shot_goals import nine_ball_goal
from mr147.pool.table import POOL_TABLE
from mr147.shot_planner import CueArmError, PlannerSettings, ShotPlanner, Uncertainty
from mr147.table_memory import TableState


@pytest.fixture(scope="module")
def physics():
    fast = SimulatorWithHelpers(POOL_TABLE, helpers=2)
    yield PhysicsSimulator(POOL_TABLE), fast
    fast.close()


ERROR = Uncertainty(CueArmError(0.03, 0.02, 0.01), 0.0005)
TABLE = TableState({"white": (-0.3, 0.1), "7": (0.5, 0.3), "8": (0.2, -0.4), "9": (-0.8, 0.35)})


def goal():
    game = NineBallGame()
    game.on_table = {7, 8, 9}
    return nine_ball_goal(game)


def test_same_plan_and_same_push_out_with_helpers(physics):
    slow, fast = (ShotPlanner(p, PlannerSettings.forgiving(
        uncertainty=ERROR, speeds=(0.9, 1.7), heights=(-0.3, 0.3), pot_options_to_try=3, banks_to_try=1)) for p in physics)
    a, b = slow.plan_for(TABLE, goal()), fast.plan_for(TABLE, goal())
    assert a is not None and a == b
    assert slow.adjust(TABLE, a, goal()) == fast.adjust(TABLE, b, goal())
    assert slow.plan_push_out(TABLE, goal()) == fast.plan_push_out(TABLE, goal())


def test_same_break_with_helpers(physics):
    settings = BreakSettings(style="nine_ball", racks=4, confirm_racks=4)
    a, b = (BreakPlanner(p, "nine", settings, cue_arm=ERROR.cue_arm).plan(random.Random(1)) for p in physics)
    assert a == b


def test_nearly_everything_is_ready_when_the_planner_asks(physics, monkeypatch):
    fast = physics[1]
    fast._answers.clear()
    missed, asked = [], []
    simulate, plain = SimulatorWithHelpers.simulate, PhysicsSimulator.simulate
    monkeypatch.setattr(SimulatorWithHelpers, "simulate", lambda self, *a: asked.append(1) or simulate(self, *a))
    monkeypatch.setattr(PhysicsSimulator, "simulate", lambda self, *a: missed.append(1) or plain(self, *a))
    ShotPlanner(fast, PlannerSettings.forgiving(uncertainty=ERROR)).plan_for(TABLE, goal())
    assert len(asked) > 500 and len(missed) < 0.1 * len(asked)


def test_a_killed_helper_does_not_stop_the_planning():
    """As when the computer runs out of memory. It used to wait for that helper's answers for ever."""
    fast = SimulatorWithHelpers(POOL_TABLE, helpers=2)
    shots = [(TABLE, Shot(a, 1.5)) for a in range(40)]
    fast.work_ahead(shots[:8])
    threading.Timer(0.05, next(iter(fast._pool._processes.values())).kill).start()
    for _ in range(50):
        fast._answers.clear()
        fast.work_ahead(shots)
        if fast.helpers == 1:
            break
    assert fast.helpers == 1
    assert fast.simulate(*shots[3]) == PhysicsSimulator(POOL_TABLE).simulate(*shots[3])
    fast._answers.clear()
    fast.work_ahead(shots)
    assert len(fast._answers) == 40
    fast.close()
