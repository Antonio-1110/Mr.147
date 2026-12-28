"""Balls must never roll through each other, a cushion end or a pocket."""

import itertools
import math
import random

import numpy as np
import pytest

from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator
from mr147.physics.hit_times import first_real_root, solve_quartics
from mr147.pool.layouts import random_pool_table
from mr147.pool.table import POOL_TABLE
from mr147.snooker.layouts import after_break_off
from mr147.snooker.table import SNOOKER_TABLE
from mr147.table_memory.table_state import TableState

# Real quartics from simulated shots which pooltool's own solver answers with "never".
MISSED = [
    ("ball", [6.0147562500000005, -8.326102809712012, 4.473338091095683, -1.101837220247467, 0.10270837762584953], 0.25483315576308274),
    ("ball", [0.0005590692697336112, 0.0031004159365759414, 28.4359379752106, -4.521413385180592, 0.17657706422245156], 0.06897336393998317),
    ("jaw", [0.4811805000000001, -1.16291289580747, 0.9630495609370657, -0.3146990666535111, 0.025646837409568413], 0.11878898765156623),
    ("pocket", [0.4811805000000003, -1.1482007564264483, 1.044228827341175, -0.42865154145271833, 0.06541729730573324], 0.3939431512772064),
]


@pytest.mark.parametrize("what, quartic, time", MISSED)
def test_finds_the_hits_pooltool_misses(what, quartic, time):
    assert first_real_root(np.array(quartic)) == pytest.approx(time, abs=1e-9)


def test_first_root_of_quartics_with_known_roots():
    rng = random.Random(0)
    for _ in range(3000):
        a, b = sorted(rng.uniform(-2, 5) for _ in range(2))
        if b - a < 1e-4:
            continue
        if rng.random() < 0.5:  # two real roots and a complex pair
            centre = rng.uniform(-2, 5)
            rest, reals = np.array([1.0, -2 * centre, centre**2 + rng.uniform(1e-6, 2)]), [a, b]
        else:  # four real roots
            c, d = b + rng.uniform(0.01, 3), b + rng.uniform(3.01, 6)
            rest, reals = np.poly([c, d]), [a, b, c, d]
        ahead = [r for r in reals if r >= 0]
        found = first_real_root(rng.uniform(0.01, 9) * np.polymul(np.poly([a, b]), rest))
        assert found == (pytest.approx(min(ahead), abs=1e-6) if ahead else math.inf)


def test_no_root_and_not_moving():
    never = [1.0, 0.0, 1.0, 0.0, 1.0]
    assert list(solve_quartics([never, [math.inf] * 5])) == [math.inf, math.inf]
    assert first_real_root(np.array([1.0, 2.0, 3.0, 4.0, 0.0])) == 0  # touching already


# (cue ball, object ball, shot): draw shots straight at a ball which used to roll through it.
ROLLED_THROUGH = [
    ((0.5362364604043264, -0.10507043216804177), (0.2527788290203038, -0.04114797941719073), Shot(167.291821670474, 0.997758302421904, side=-0.036548615470896606, height=-0.5)),
    ((0.5298969802629978, -0.2792316994848609), (0.6925346464173856, -0.4224206302174334), Shot(318.63876756329523, 0.7369078038496866, side=-0.055155538698631656, height=-0.25)),
    ((-0.45398403569092094, -0.2751733271718551), (-0.2519693062245627, -0.40600707282591797), Shot(327.07110651449847, 0.7975828523951035, side=0.1403039698574493, height=-0.25)),
    ((0.4650037083017915, 0.15424127935371917), (0.2998364296056859, 0.3187642598228482), Shot(135.11197031496255, 0.8922789022484461, side=0.09924746547222779, height=-0.5)),
    ((-0.5963993940607428, 0.015475137800867511), (-0.7699292343884031, 0.21835782949834898), Shot(130.54106793965042, 1.0418274164329109, side=0.09833811909581353, height=-0.5)),
    ((-0.5703029203040724, 0.030217107972553003), (-0.8650793916480879, -0.1929436755538598), Shot(217.12757420763873, 1.183549794047004, side=-0.02189232286581405, height=-0.5)),
]


@pytest.mark.parametrize("keep_history", [False, True])  # the fast loop and pooltool's own
@pytest.mark.parametrize("cue_ball, ball, shot", ROLLED_THROUGH)
def test_shots_that_rolled_through_a_ball_now_hit_it(cue_ball, ball, shot, keep_history):
    physics, table = PhysicsSimulator(POOL_TABLE), TableState({"white": cue_ball, "7": ball})
    result = physics._read_result(physics._run(table, shot, keep_history), cue_ball)
    assert result.first_ball_hit == "7"


def test_no_ball_is_ever_inside_another():
    """Watch whole shots frame by frame, without trusting the solver."""
    physics, rng = PhysicsSimulator(POOL_TABLE), random.Random(2)
    for _ in range(60):
        table = random_pool_table(rng, rng.sample(range(1, 16), 6))
        shot = Shot(rng.uniform(0, 360), rng.uniform(0.5, 5.0), height=rng.choice([-0.5, 0, 0.5]))
        for frame in physics.simulate_motion(table, shot, fps=200)[1]:
            for a, b in itertools.combinations(frame.values(), 2):
                assert math.dist(a, b) > POOL_TABLE.ball_diameter - 0.0005


def test_a_potted_ball_stays_down_when_the_simulation_is_cut_short():
    """This break-off pots the cue ball, then two reds nudge each other until MAX_EVENTS."""
    physics, results = PhysicsSimulator(SNOOKER_TABLE), []
    play = physics.simulate
    physics.simulate = lambda table, shot: results.append(play(table, shot)) or results[-1]
    after_break_off(random.Random(407), physics)
    assert any(r.cut_short and "white" in r.potted_ball_ids for r in results)
    assert not any(set(r.potted_ball_ids) & set(r.final_table.positions) for r in results)
