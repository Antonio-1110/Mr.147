"""The pool robot's head-camera eyes, and the replay page of a rack."""

import json
import math
import random

import pytest

from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator
from mr147.pool.layouts import nine_ball_rack
from mr147.pool.replay import Timeline, pocket_name
from mr147.pool.robot import PoolRobot
from mr147.pool.simulated_table import SimulatedPoolTable
from mr147.pool.table import POOL_TABLE
from mr147.shot_planner import PlannerSettings, ShotPlanner
from mr147.table_memory import TableState

QUICK = PlannerSettings(pot_options_to_try=3, speeds=(1.0, 2.0), heights=(-0.4, 0.0, 0.4),
                        stress_test_replays=6, confirm_replays=6)


@pytest.fixture(scope="module")
def physics():
    return PhysicsSimulator(POOL_TABLE)


def test_pocket_names_read_like_a_person_would_say_them(physics):
    names = sorted(pocket_name(p) for p in physics.pockets)
    assert names == sorted(["bottom-left corner", "bottom side", "bottom-right corner",
                            "top-left corner", "top side", "top-right corner"])


def test_replay_page_holds_every_shot(physics, tmp_path):
    table = SimulatedPoolTable(nine_ball_rack(random.Random(1)), physics, cue_arm_error=None, camera_error_m=0)
    timeline = Timeline(physics, "test rack")
    arm = timeline.watch_table(table)
    vision = timeline.watch_eyes(table)  # the simple camera: no pictures, still positions
    vision.observe()
    arm.place_ball("white", (-0.7, 0.1))
    arm.play(Shot(0.0, 8.0))
    vision.observe()

    page = timeline.write(tmp_path / "rack.html", "Stopped after 0 balls")
    text = page.read_text(encoding="utf-8")
    assert "<title>" in text and "__DATA__" not in text
    data = json.loads(text.split("const DATA = ")[1].split(";\nconst MODERN")[0])
    kinds = [e["kind"] for e in data["events"]]
    assert kinds == ["look", "place", "shot", "look"]
    shot = data["events"][2]
    assert len(shot["frames"]) > 10
    assert shot["frames"][0][shot["balls"].index("white")] == [-700, 100]  # millimetres
    assert data["events"][0]["median_mm"] == 0.0  # the simple camera here has no error


def test_nine_ball_vision_only_names_balls_in_the_game(physics):
    from mr147.table_memory import NINE_BALL_BALLS, TableMemory

    memory = TableMemory(balls=NINE_BALL_BALLS)
    assert sorted(memory.in_play()) == [str(n) for n in range(1, 10)]


def test_head_camera_robot_plays_a_shot(physics, renderer):
    """The whole loop on a small table: render -> find balls -> plan -> shoot -> look again."""
    from mr147.pool.eyes import robot_eyes

    start = TableState({"white": (-0.5, 0.1), "1": (0.3, 0.3), "2": (0.6, -0.3), "9": (-0.2, -0.35)})
    table = SimulatedPoolTable(start, physics, cue_arm_error=None, camera_error_m=0)
    eyes = robot_eyes(table, "rendered", seed=3, renderer=renderer, width=renderer.w, height=renderer.h)

    frame = eyes.observe()
    seen = {str(d.colour): d.position for d in frame.detections}
    assert set(seen) == {"white", "1", "2", "9"}
    for name, xy in seen.items():
        assert math.dist(xy, start.positions[name]) < 0.02  # small 640 px test pictures
    assert len(eyes.log.turns[0]) == 1  # one look; no walk round to the other end

    robot = PoolRobot(eyes, table, table, ShotPlanner(physics, QUICK))
    robot.game.is_break = False
    robot.game.on_table = {1, 2, 9}
    robot._look(first=True)
    note = robot._play_one_shot()
    assert robot.shots == 1
    # What the robot believes went down is what really went down. (Here the 1 stops in
    # the jaws, hidden from afar: the robot walks over to check the pocket.)
    really_down = [b for b in ("1", "2", "9") if b not in table.true_table.positions]
    assert robot.balls_potted == len(really_down)
    assert (note is None) == bool(really_down)


def test_replay_page_holds_the_choices_behind_a_shot(physics, tmp_path):
    """What the page needs to explain a shot: its rivals, its tries, the robot's map and how the stroke went."""
    start = TableState({"white": (-0.5, 0.1), "1": (0.3, 0.3), "2": (0.6, -0.3), "9": (-0.2, -0.35)})
    table = SimulatedPoolTable(start, physics, camera_error_m=0.001, random_seed=2)
    timeline = Timeline(physics, "test rack")
    planner, vision, arm = timeline.watch_planner(ShotPlanner(physics, QUICK)), timeline.watch_eyes(table), timeline.watch_table(table)
    robot = PoolRobot(vision, arm, arm, planner)
    robot.game.is_break = False
    robot.game.on_table = {1, 2, 9}
    robot._look(first=True)
    robot._play_one_shot()

    text = timeline.write(tmp_path / "rack.html", "done").read_text(encoding="utf-8")
    for slot in ("__CSS__", "__VIEW3D__", "__MAP__", "__PAGE__", "__DATA__"):
        assert slot not in text
    events = json.loads(text.split("const DATA = ")[1].split(";\nconst MODERN")[0])["events"]
    plan = next(e for e in events if e["kind"] == "plan")
    assert plan["target"] == "1" and plan["ways"] >= len(plan["options"]) >= 1
    assert plan["options"][0]["played"] and plan["options"][0]["tries"]
    assert plan["ideas"]
    assert set(plan["map"]) == set(plan["truth"]) == set(start.positions)
    assert plan["map"] != plan["truth"]  # the camera is 1 mm out here, and the page shows it
    shot = next(e for e in events if e["kind"] == "shot")
    assert set(shot["off"]) == {"aim_deg", "speed_pct"}
    assert set(shot["into"]) == set(shot["potted"])
