"""Aiming through the middle of the pocket opening, and the chance of a pot."""

import pytest

from mr147.physics import PhysicsSimulator
from mr147.pool import NineBallGame
from mr147.pool.shot_goals import nine_ball_goal
from mr147.pool.table import POOL_TABLE
from mr147.shot_planner import PlannerSettings, ShotPlanner
from mr147.shot_planner import pot_geometry as geo
from mr147.shot_planner.pocket_window import PocketWindows, full_pot_chance, pot_chance
from mr147.shot_planner.uncertainty import CueArmError, Uncertainty
from mr147.table_memory import TableState

BOTTOM_LEFT = 0  # pooltool order: 0 bottom-left corner

# A short, nearly straight pot along the bottom cushion into the corner. The line to
# the simulator's pocket centre (behind the jaws) clips the near jaw.
ALONG_THE_CUSHION = TableState({"white": (-0.335, -0.245), "1": (-0.939, -0.494), "9": (1.09, 0.28)})


@pytest.fixture(scope="module")
def pool_physics():
    return PhysicsSimulator(POOL_TABLE)


@pytest.fixture(scope="module")
def windows(pool_physics):
    return PocketWindows(pool_physics)


def test_ball_on_the_corner_diagonal_aims_at_the_pocket(pool_physics, windows):
    pocket = pool_physics.pockets[BOTTOM_LEFT]
    ball = (pocket[0] + 0.5, pocket[1] + 0.5)  # 45 degrees: straight into the corner
    window = windows.window(ball, BOTTOM_LEFT)
    assert window is not None
    assert window.direction_deg == pytest.approx(geo.direction_deg(ball, pocket), abs=0.5)
    assert window.half_width_deg > 1.0


def test_ball_along_the_cushion_aims_away_from_the_near_jaw(pool_physics, windows):
    ball = ALONG_THE_CUSHION.positions["1"]
    pocket = pool_physics.pockets[BOTTOM_LEFT]
    window = windows.window(ball, BOTTOM_LEFT)
    assert window is not None
    # The pocket centre is at the very edge of what drops; the middle of the gap is degrees away.
    off = geo.angle_between_deg(window.direction_deg, geo.direction_deg(ball, pocket))
    assert abs(off) > 2.0
    assert abs(off) > window.half_width_deg * 0.9


def test_aiming_through_the_mouth_pots_more_often(pool_physics):
    goal = nine_ball_goal(NineBallGame(on_table={1, 9}, is_break=False), combinations=False)
    error = Uncertainty(cue_arm=CueArmError(0.03, 0.02, 0.01), camera_error_m=0.0005)
    chances = {}
    for mouth in (False, True):
        settings = PlannerSettings(uncertainty=error, speeds=(0.8, 1.3), heights=(-0.25, 0.0), stress_test_replays=12,
                                   confirm_replays=40, position_weight=0.0, banks_to_try=0, kicks_to_try=0,
                                   combinations_to_try=0, aim_through_mouth=mouth, random_seed=3)
        plan = ShotPlanner(pool_physics, settings).plan_for(ALONG_THE_CUSHION, goal)
        chances[mouth] = plan.chance_of_potting if plan else 0.0
    assert chances[True] >= 0.85
    assert chances[True] > chances[False] + 0.3  # about 35% before


def test_pot_chance_behaves():
    d = POOL_TABLE.ball_diameter
    assert pot_chance(10, 1.0, 3.0, 0.0, 0.0, d) == 1.0  # a perfect arm and eyes never miss
    near, far = pot_chance(10, 0.5, 2.0, 0.03, 0.0005, d), pot_chance(10, 2.0, 2.0, 0.03, 0.0005, d)
    straight, thin = pot_chance(5, 1.5, 2.0, 0.03, 0.0005, d), pot_chance(70, 1.5, 2.0, 0.03, 0.0005, d)
    tight, wide = pot_chance(10, 1.5, 0.5, 0.03, 0.0005, d), pot_chance(10, 1.5, 4.0, 0.03, 0.0005, d)
    assert near > far and straight > thin and wide > tight
    assert all(0.0 <= c <= 1.0 for c in (near, far, straight, thin, tight, wide))


def test_a_4_inch_pocket_forgives_less_than_an_american_one():
    d = POOL_TABLE.ball_diameter
    normal = pot_chance(40, 1.2, 1.25, 0.03, 0.00025, d)
    assert normal == pot_chance(40, 1.2, 1.25, 0.03, 0.00025, d, POOL_TABLE.corner_pocket_opening)
    four_inch = pot_chance(40, 1.2, 1.25, 0.03, 0.00025, d, 0.1016)
    assert pot_chance(40, 1.2, 1.25, 0.03, 0.00025, d, 0.09) == four_inch < pot_chance(40, 1.2, 1.25, 0.03, 0.00025, d, 0.108) < normal


def test_next_pot_chance_uses_the_tables_own_pockets(pool_physics):
    from mr147.physics import PhysicsSimulator
    from mr147.pool.table import with_pockets

    small = with_pockets(POOL_TABLE, 0.1016, 0.1143)
    physics = PhysicsSimulator(small)
    table = TableState({"white": (0.2, 0.3), "2": (-0.6, -0.2)})
    on_small = geo.next_pot_chance(table, ["2"], physics.pockets, small, PocketWindows(physics), 0.03, 0.0005)
    on_normal = geo.next_pot_chance(table, ["2"], pool_physics.pockets, POOL_TABLE, PocketWindows(pool_physics), 0.03, 0.0005)
    assert 0 < on_small < on_normal


def test_next_pot_chance_prefers_the_easier_leave(pool_physics, windows):
    pockets, game = pool_physics.pockets, POOL_TABLE
    easy = TableState({"white": (-0.6, -0.3), "2": (-0.95, -0.45)})  # short and almost straight into the corner
    hard = TableState({"white": (0.9, 0.4), "2": (-0.95, -0.45)})  # the length of the table
    c_easy = geo.next_pot_chance(easy, ["2"], pockets, game, windows, 0.03, 0.0005)
    c_hard = geo.next_pot_chance(hard, ["2"], pockets, game, windows, 0.03, 0.0005)
    assert c_easy > c_hard
    assert geo.next_pot_chance(easy, None, pockets, game, windows, 0.03, 0.0005) == 1.0


def test_ball_near_a_cushion_still_has_a_way_in():
    """Near the rail, the strict "touch nothing" test said no way in; the simulator pots it."""
    import math

    from mr147.interfaces.cue_arm import Shot
    from mr147.physics import PhysicsSimulator
    from mr147.pool.table import POOL_TABLE
    from mr147.shot_planner.pocket_window import PocketWindows
    from mr147.table_memory.table_state import TableState

    physics = PhysicsSimulator(POOL_TABLE)
    ball = (-0.16, -0.59)
    window = PocketWindows(physics).window(ball, 0)
    assert window is not None
    a = math.radians(window.direction_deg)
    cue = (ball[0] - 0.3 * math.cos(a), ball[1] - 0.3 * math.sin(a))
    result = physics.simulate(TableState({"5": ball, "white": cue}), Shot(window.direction_deg, 1.5))
    assert "5" in result.potted_ball_ids


def test_full_pot_chance_counts_the_roll_to_the_pocket_and_the_speed():
    def chance(cut=10, cue=1.0, half=2.0, roll=0.5, speed=1.3, aim=0.03, camera=0.00025, corner=0.1016):
        return full_pot_chance(cut, cue, half, roll, speed, aim, camera, POOL_TABLE.ball_diameter, corner)

    assert chance(roll=2.0) < chance(roll=0.5) and chance(speed=3.0) < chance(speed=0.9)
    assert chance(cue=2.0) < chance() and chance(cut=65) < chance() and chance(half=0.5) < chance()
    assert chance(aim=0.0, camera=0.0) == 1.0  # a perfect arm and eyes never miss
    assert chance(roll=5.0, speed=9.0, half=0.0) >= 0.0
    # the long pots the older formula was far too sure of
    old = pot_chance(20, 1.0, 1.0, 0.03, 0.00025, POOL_TABLE.ball_diameter)
    assert chance(cut=20, half=1.0, roll=2.0, speed=3.0, corner=0.1159) < old - 0.05
