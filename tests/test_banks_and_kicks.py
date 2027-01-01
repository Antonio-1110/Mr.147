"""Bank shots (object ball off a cushion into the pocket) and kicks (cue ball off a cushion first)."""

import pytest

from mr147.physics import PhysicsSimulator
from mr147.pool import NineBallGame
from mr147.pool.shot_goals import nine_ball_goal, outcome_of
from mr147.pool.table import POOL_TABLE
from mr147.shot_planner import PlannerSettings, ShotPlanner
from mr147.shot_planner import pot_geometry as geo
from mr147.table_memory import TableState

QUICK = PlannerSettings(speeds=(1.3, 2.0), heights=(-0.3, 0.0, 0.3), stress_test_replays=8, confirm_replays=8)

# Pockets (pooltool order): 0 bottom-left, 1 bottom-middle, 2 bottom-right, 3 top-left, 4 top-middle, 5 top-right.
BOTTOM_MIDDLE, TOP_MIDDLE = 1, 4


@pytest.fixture(scope="module")
def pool_physics():
    return PhysicsSimulator(POOL_TABLE)


def test_mirror_puts_the_cushion_point_halfway_for_a_symmetric_bank(pool_physics):
    # The 1 sits straight across from the bottom-middle pocket: a cross-side bank off
    # the top cushion meets it straight in, right opposite.
    table = TableState({"white": (-0.3, -0.25), "1": (0.0, -0.2)})
    top = (1, POOL_TABLE.width / 2 - POOL_TABLE.ball_radius)
    option = geo.bank_option(table, "1", BOTTOM_MIDDLE, pool_physics.pockets[BOTTOM_MIDDLE], top, POOL_TABLE,
                             pool_physics.pockets)
    # Straight in to the middle of a cushion: but that is the top-middle pocket's mouth.
    assert option is None

    table = TableState({"white": (-0.6, -0.5), "1": (-0.5, -0.2)})
    option = geo.bank_option(table, "1", BOTTOM_MIDDLE, pool_physics.pockets[BOTTOM_MIDDLE], top, POOL_TABLE,
                             pool_physics.pockets)
    assert option is not None and option.kind == "bank"
    # Equal angles in and out: the cushion point's x splits the run in proportion to the distances from the cushion.
    ball, pocket = table.positions["1"], pool_physics.pockets[BOTTOM_MIDDLE]
    pocket = geo.pocket_mouth(pocket, POOL_TABLE)
    a, b = top[1] - ball[1], top[1] - pocket[1]
    expected_x = ball[0] + (pocket[0] - ball[0]) * a / (a + b)
    assert option.cushion_point == pytest.approx((expected_x, top[1]))


def test_no_bank_into_a_pocket_on_the_same_cushion(pool_physics):
    table = TableState({"white": (-0.9, -0.3), "1": (-0.5, 0.2)})
    top = (1, POOL_TABLE.width / 2 - POOL_TABLE.ball_radius)
    assert geo.bank_option(table, "1", TOP_MIDDLE, pool_physics.pockets[TOP_MIDDLE], top, POOL_TABLE) is None


def test_a_ball_in_the_way_blocks_the_bank(pool_physics):
    table = TableState({"white": (-0.6, -0.5), "1": (-0.5, -0.2)})
    banks = geo.all_bank_options(table, ["1"], pool_physics.pockets, POOL_TABLE)
    chosen = next(o for o in banks if o.pocket == BOTTOM_MIDDLE)
    middle_of_return = ((chosen.cushion_point[0] + pool_physics.pockets[BOTTOM_MIDDLE][0]) / 2,
                        (chosen.cushion_point[1] + pool_physics.pockets[BOTTOM_MIDDLE][1]) / 2)
    blocked = table.with_ball_at("5", middle_of_return)
    assert not any(o.pocket == BOTTOM_MIDDLE and o.cushion_point == chosen.cushion_point
                   for o in geo.all_bank_options(blocked, ["1"], pool_physics.pockets, POOL_TABLE))


def test_kick_mirror_point(pool_physics):
    # Cue ball and the ghost ball the same distance from the bottom cushion: it meets the cushion halfway.
    table = TableState({"white": (-0.6, -0.2), "1": (0.6, -0.2), "5": (0.0, -0.2)})
    bottom = (1, -(POOL_TABLE.width / 2 - POOL_TABLE.ball_radius))
    right_corner = 5  # top-right: the 1 is cut up the table off a kick from the bottom cushion
    option = geo.kick_option(table, "1", right_corner, pool_physics.pockets[right_corner], bottom, POOL_TABLE)
    assert option is not None and option.kind == "kick"
    ghost = geo.ghost_ball_position(table.positions["1"], pool_physics.pockets[right_corner], POOL_TABLE.ball_diameter)
    a, b = table.positions["white"][1] - bottom[1], ghost[1] - bottom[1]
    expected_x = -0.6 + (ghost[0] + 0.6) * a / (a + b)
    assert option.cushion_point[0] == pytest.approx(expected_x)


def test_bank_error_reads_the_settled_direction():
    path = (("ball", (0.0, 0.0), 90.0), ("cushion", (0.0, 0.6), -80.0), ("motion", (0.05, 0.3), -70.0),
            ("pocket", (0.2, -0.7), -70.0))
    # After the spin settles it heads at -70 deg from (0.05, 0.3).
    pocket = (0.05 + 1.0 * 0.342, 0.3 - 1.0 * 0.940)  # exactly along -70 deg
    assert geo.bank_aim_error_deg(path, pocket) == pytest.approx(0.0, abs=0.05)
    assert geo.bank_aim_error_deg((("ball", (0, 0), 90.0), ("ball", (0, 0.1), 90.0)), pocket) is None


# ---- in the simulator ------------------------------------------------------------------

# The 1 is blocked from every pocket by other balls, but open to a cross-side bank.
NO_DIRECT_POT = TableState({
    "white": (-0.75, -0.30),
    "1": (-0.35, -0.15),
    "9": (0.9, 0.45),
    # blockers between the 1 and the pockets it could go in directly
    "2": (-0.62, -0.30), "3": (-0.25, -0.30), "4": (-0.55, 0.0), "5": (-0.15, 0.0), "6": (-0.35, 0.05),
    "7": (0.0, -0.22),
})


def test_planner_banks_when_there_is_no_direct_pot(pool_physics):
    game = NineBallGame(on_table={1, 2, 3, 4, 5, 6, 7, 9}, is_break=False)
    goal = nine_ball_goal(game, combinations=False)
    direct = geo.all_pot_options(NO_DIRECT_POT, goal.targets, pool_physics.pockets, POOL_TABLE)
    assert direct == []
    plan = ShotPlanner(pool_physics, QUICK).plan_for(NO_DIRECT_POT, goal)
    assert plan is not None
    assert plan.kind in ("bank", "kick")
    assert plan.chance_of_potting > 0.4
    result = pool_physics.simulate(NO_DIRECT_POT, plan.shot)
    game.play(outcome_of(result))
    assert game.last_foul is None and "1" in result.potted_ball_ids


def test_easy_direct_pot_beats_a_bank(pool_physics):
    table = TableState({"white": (-0.2, 0.0), "1": (0.4, 0.3), "9": (-0.9, -0.4)})
    game = NineBallGame(on_table={1, 9}, is_break=False)
    plan = ShotPlanner(pool_physics, QUICK).plan_for(table, nine_ball_goal(game))
    assert plan is not None and plan.kind == "pot"


def test_banks_and_kicks_can_be_switched_off(pool_physics):
    game = NineBallGame(on_table={1, 2, 3, 4, 5, 6, 7, 9}, is_break=False)
    settings = PlannerSettings(**{**QUICK.__dict__, "banks_to_try": 0, "kicks_to_try": 0, "multi_cushion_shots_to_try": 0})
    plan = ShotPlanner(pool_physics, settings).plan_for(NO_DIRECT_POT, nine_ball_goal(game, combinations=False))
    assert plan is None


def test_tuned_bank_goes_in_where_the_mirror_aim_misses(pool_physics):
    # Real cushions don't bounce like a mirror; the planner corrects the aim in the simulator.
    table = TableState({"white": (-0.6, -0.5), "1": (-0.5, -0.2), "9": (0.9, 0.4)})
    game = NineBallGame(on_table={1, 9}, is_break=False)
    goal = nine_ball_goal(game, combinations=False)
    only_banks = PlannerSettings(**{**QUICK.__dict__, "pot_options_to_try": 0, "kicks_to_try": 0})
    plan = ShotPlanner(pool_physics, only_banks).plan_for(table, goal)
    assert plan is not None and plan.kind == "bank" and plan.cushion_point is not None
    assert "1" in pool_physics.simulate(table, plan.shot).potted_ball_ids

    mirror = next(o for o in geo.all_bank_options(table, ["1"], pool_physics.pockets, POOL_TABLE)
                  if o.pocket == plan.pocket)
    untuned = pool_physics.simulate(table, type(plan.shot)(mirror.aim_direction_deg, plan.shot.speed))
    assert "1" not in untuned.potted_ball_ids


def test_plan_says_which_pocket_the_ball_really_goes_to(pool_physics):
    """Rack 305: "bank the 7 into the bottom-right", and it went straight into the bottom-left.

    A shot tried for a bank can turn out to be a plain pot into another pocket. In 9-ball that
    counts, but the plan must say so.
    """
    table = TableState({"white": (0.464, -0.051), "7": (-0.474, -0.401), "8": (-0.084, 0.238), "9": (0.931, -0.415)})
    game = NineBallGame()
    game.is_break, game.on_table = False, {7, 8, 9}
    goal, planner = nine_ball_goal(game), ShotPlanner(pool_physics, QUICK)
    straight = planner.plan_for(table, goal)
    assert (straight.kind, straight.pocket) == ("pot", straight.drops_in)

    bank = next(o for o in geo.all_bank_options(table, ["7"], pool_physics.pockets, POOL_TABLE)
                if o.pocket != straight.pocket)
    found = planner._try_shot(table, bank, straight.shot, goal)  # the straight pot, found while trying for the bank
    plan = planner._stress_test(table, found, goal, None, replays=0, retune=False)
    assert plan.pocket == bank.pocket
    assert plan.drops_in == straight.drops_in
    assert plan.potted_ball_path == (table.positions["7"], pool_physics.pockets[straight.drops_in])
    assert not plan.off_a_cushion


def test_a_real_bank_is_drawn_off_its_cushion(pool_physics):
    table = TableState({"white": (-0.6, -0.5), "1": (-0.5, -0.2)})
    planner = ShotPlanner(pool_physics, QUICK)
    goal = nine_ball_goal(_one_ball_game())
    planner.plan_for(table, goal)  # sets it up for this table
    for bank in geo.all_bank_options(table, ["1"], pool_physics.pockets, POOL_TABLE):
        for found in planner._shots_that_pot(table, [bank], goal):
            plan = planner._stress_test(table, found, goal, None, replays=0, retune=False)
            if plan.off_a_cushion and plan.drops_in == bank.pocket:
                bounce = plan.potted_ball_path[1]
                near_x = POOL_TABLE.length / 2 - abs(bounce[0])
                near_y = POOL_TABLE.width / 2 - abs(bounce[1])
                assert min(near_x, near_y) < 0.04  # a ball's radius from the cushion
                return
    pytest.fail("no bank found")


def _one_ball_game():
    game = NineBallGame()
    game.is_break, game.on_table = False, {1, 9}
    return game
