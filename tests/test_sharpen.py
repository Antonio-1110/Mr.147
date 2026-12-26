"""Placing the balls by the edges in the pictures (vision/sharpen.py), and using it before a shot."""

import math

import cv2
import numpy as np
import pytest

from mr147.physics import PhysicsSimulator
from mr147.pool.nine_ball import NineBallGame
from mr147.pool.shot_goals import nine_ball_goal
from mr147.pool.table import POOL_TABLE
from mr147.shot_planner import CueArmError, PlannerSettings, ShotPlanner, Uncertainty
from mr147.table_memory import TableState
from mr147.vision.locate import PinholeCamera
from mr147.vision.sharpen import Picture, line_up
from mr147.vision.table import POOL

BALLS = [(-0.5, 0.1), (0.3, -0.2), (0.36, -0.13), (0.9, 0.35)]
STANDING = PinholeCamera.looking_at((-1.72, -0.25, 0.8), (0.25, 0, 0), 65, 1280, 720)
LOW = PinholeCamera.looking_at((-1.2, 0.35, 0.4), (0.0, -0.05, 0), 65, 1280, 720)


def draw(cam: PinholeCamera, balls) -> np.ndarray:
    """A plain drawing of the table: wood, cloth, diamonds and balls, with soft edges."""
    big = 6  # cv2 fills half a pixel too far: at this size that is under a tenth of a pixel
    img = np.full((cam.height * big, cam.width * big, 3), 25, np.uint8)

    def fill(outline, colour):
        cv2.fillPoly(img, [np.round((outline * big - 0.5) * 16).astype(np.int32)], colour, cv2.LINE_AA, 4)

    def flat(x, y, z):  # a rectangle on the table, cut into short pieces and to what is in front of the camera
        t = np.linspace(-1, 1, 200)
        edge = np.concatenate([np.stack([t, -np.ones(200)], 1), np.stack([np.ones(200), t], 1),
                               np.stack([-t, np.ones(200)], 1), np.stack([-np.ones(200), -t], 1)])
        world = np.column_stack([edge * [x, y], np.full(len(edge), z)])
        px = cam.project(world)[cam.to_camera(world)[:, 2] > 0.1]
        return np.clip(px, -2000, 4000)

    back = POOL.cushion_w
    fill(flat(POOL.length / 2 + back + POOL.rail_w, POOL.width / 2 + back + POOL.rail_w, POOL.rail_h), (60, 35, 20))
    fill(flat(POOL.length / 2 + back, POOL.width / 2 + back, POOL.cushion_h), (30, 110, 190))
    th = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    for x, y, z in POOL.diamonds:
        ring = np.column_stack([x + 0.007 * np.cos(th), y + 0.007 * np.sin(th), np.full(40, z)])
        if (cam.to_camera(ring)[:, 2] > 0.1).all():
            fill(cam.project(ring), (230, 225, 205))
    colours = [(235, 235, 225), (220, 180, 30), (180, 30, 30), (20, 20, 20)]
    for (x, y), colour in sorted(zip(balls, colours), key=lambda b: -math.dist(b[0], cam.position[:2])):
        fill(cam.sphere_outline((x, y, POOL.ball_r), POOL.ball_r, 90), colour)
    return cv2.resize(img, (cam.width, cam.height), interpolation=cv2.INTER_AREA)


def nudged(cam: PinholeCamera, rng) -> PinholeCamera:
    """As good as the pocket fit leaves it: a few millimetres and a tenth of a degree off."""
    return cam.with_extrinsics(cam.rvec + rng.normal(0, 0.002, 3), cam.t + rng.normal(0, 0.004, 3))


def off_by_mm(found, balls=BALLS) -> list[float]:
    return [1000 * math.dist(b.xy, true) for b, true in zip(found.balls, balls)]


def test_edges_place_every_ball_to_a_fraction_of_a_millimetre():
    rng = np.random.default_rng(0)
    image = draw(STANDING, BALLS)
    guess = [tuple(np.array(b) + rng.normal(0, 0.004, 2)) for b in BALLS]
    camera = nudged(STANDING, rng)
    found = line_up([Picture(image, camera, camera)], guess, POOL)
    assert all(b.pictures == 1 for b in found.balls)
    assert max(off_by_mm(found)) < 1.0
    assert np.linalg.norm(found.cameras[0].position - STANDING.position) < 0.002


def test_a_low_look_with_few_rails_is_held_in_place_by_the_balls():
    rng = np.random.default_rng(1)
    guess = [tuple(np.array(b) + rng.normal(0, 0.004, 2)) for b in BALLS]
    pictures = [Picture(draw(cam, BALLS), start, start) for cam in (STANDING, LOW) for start in [nudged(cam, rng)]]
    found = line_up(pictures, guess, POOL)
    assert max(off_by_mm(found)) < 0.8
    assert found.balls[0].pictures == 2
    alone = line_up(pictures[:1], guess, POOL)
    assert found.balls[0].sd < alone.balls[0].sd


def test_a_ball_nobody_can_see_keeps_its_place():
    camera = nudged(LOW, np.random.default_rng(2))
    hidden = (-1.2, -0.5)  # behind the camera
    found = line_up([Picture(draw(LOW, BALLS), camera, camera)], [*BALLS, hidden], POOL)
    assert found.balls[-1].pictures == 0
    assert found.balls[-1].xy == hidden
    assert found.balls[-1].sd == math.inf


def test_the_aim_is_corrected_for_better_ball_positions():
    planner = ShotPlanner(PhysicsSimulator(POOL_TABLE), PlannerSettings(
        pot_options_to_try=2, speeds=(1.0, 2.0), heights=(-0.4, 0.0, 0.4), stress_test_replays=6, confirm_replays=12,
        uncertainty=Uncertainty(CueArmError(0.03, 0.02, 0.01), 0.0005)))
    game = NineBallGame()
    game.on_table = {1, 9}
    goal = nine_ball_goal(game)
    seen = TableState({"white": (0.0, 0.0), "1": (0.7, 0.25), "9": (-0.6, -0.3)})
    really = TableState({"white": (0.0, 0.002), "1": (0.702, 0.247), "9": (-0.6, -0.3)})
    plan = planner.plan_for(seen, goal)
    better = planner.adjust(really, plan, goal)
    assert (better.target, better.pocket) == (plan.target, plan.pocket)
    assert better.shot.speed == plan.shot.speed and better.shot.height == plan.shot.height
    assert better.shot.direction_deg != plan.shot.direction_deg
    assert goal.is_success(planner.physics.simulate(really, better.shot), plan.pocket)


@pytest.fixture
def eyes(renderer):
    from mr147.pool.eyes import robot_eyes
    from mr147.pool.simulated_table import SimulatedPoolTable

    table = SimulatedPoolTable(TableState({"white": (-0.4, 0.1), "1": (0.3, -0.2), "9": (0.8, 0.3)}),
                               PhysicsSimulator(POOL_TABLE), cue_arm_error=None, camera_error_m=0, random_seed=1)
    return table, robot_eyes(table, seed=3, renderer=renderer)


def test_the_robot_looks_once_then_while_getting_down(eyes):
    table, eyes = eyes
    eyes.observe(["1", "9"])
    assert len(eyes.log.turns[-1]) == 1  # no walk round to the other end
    down = eyes.look_while_getting_down((-0.4, 0.1), math.degrees(math.atan2(-0.3, 0.7)))
    assert len(eyes.vision.looks) == 4
    assert eyes.log.turns[-1][-1].why == "getting down"
    truth = table.true_table.positions
    off = {str(d.colour): 1000 * math.dist(d.position, truth[str(d.colour)]) for d in down.detections}
    assert set(off) == {"white", "1", "9"}
    assert off["white"] < 2.0 and off["1"] < 3.0  # tiny test pictures: 640 x 360


def test_the_older_way_is_still_there(renderer):
    from mr147.pool.eyes import robot_eyes
    from mr147.pool.simulated_table import SimulatedPoolTable

    table = SimulatedPoolTable(TableState({"white": (-0.4, 0.1), "1": (0.3, -0.2)}), PhysicsSimulator(POOL_TABLE),
                               cue_arm_error=None, camera_error_m=0, random_seed=1)
    old = robot_eyes(table, seed=3, renderer=renderer, sharp=False)
    old.observe(["1"])
    assert len(old.log.turns[-1]) == 2
    assert not hasattr(old, "look_while_getting_down")


def test_the_robot_looks_from_the_nearest_spot_that_shows_the_whole_table():
    from mr147.pool.eyes import overview_spots, walking_distance

    spots = overview_spots(POOL, 0.82, 65.0, 16 / 9)
    assert len(spots) >= 8
    assert {(s.pos[0] > 0, s.pos[1] > 0) for s in spots} == {(a, b) for a in (True, False) for b in (True, False)}
    assert walking_distance((0, 1.2), (0, -1.2), POOL) > 4.5  # round the table, not through it
    assert walking_distance((0.2, 1.2), (0.5, 1.2), POOL) == pytest.approx(0.3)
