import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from mr147.interfaces.cue_arm import Shot
from mr147.pool.table import POOL_TABLE
from mr147.robot_body.body import RobotBody
from mr147.robot_body.cue_arm import CannotPlayShot, RobotCueArm
from mr147.robot_body.cue_pose import RAIL_HEIGHT, ball_centre, cue_pose, shot_from_tip
from mr147.snooker.table import SNOOKER_TABLE
from mr147.table_memory.table_state import TableState


@pytest.fixture(scope="module")
def body():
    return RobotBody(SNOOKER_TABLE)


def only_cue_ball(x, y):
    return TableState({"white": (x, y)})


class Records:
    def __init__(self):
        self.shots = []

    def play(self, shot):
        self.shots.append(shot)


@pytest.mark.parametrize("shot", [
    Shot(0, 1.5), Shot(137, 0.8, side=0.3, height=-0.4), Shot(-90, 3.0, side=-0.2, height=0.5, elevation_deg=8),
])
def test_cue_pose_gives_back_the_shot_it_was_made_from(shot):
    pose = cue_pose(shot, only_cue_ball(0.2, 0.1), SNOOKER_TABLE)
    back = shot_from_tip(pose.tip_at_contact, pose.shot.speed * pose.axis, pose.axis, pose.ball_centre,
                         SNOOKER_TABLE.ball_diameter / 2)
    assert math.remainder(back.direction_deg - shot.direction_deg, 360) == pytest.approx(0, abs=1e-6)
    assert (back.side, back.height) == pytest.approx((shot.side, shot.height))
    assert back.elevation_deg == pytest.approx(pose.shot.elevation_deg)
    assert back.speed == pytest.approx(shot.speed)


def test_cue_is_raised_near_a_cushion():
    near = cue_pose(Shot(0, 1.5), only_cue_ball(-1.70, 0.0), SNOOKER_TABLE)
    far = cue_pose(Shot(0, 1.5), only_cue_ball(0.5, 0.0), SNOOKER_TABLE)
    assert near.shot.elevation_deg > far.shot.elevation_deg
    assert near.bridge[2] > SNOOKER_TABLE.cloth_height + RAIL_HEIGHT - 0.02


def test_a_ball_just_behind_the_cue_ball_raises_the_cue():
    clear = cue_pose(Shot(0, 1.5), only_cue_ball(0.0, 0.0), SNOOKER_TABLE)
    blocked = cue_pose(Shot(0, 1.5), TableState({"white": (0.0, 0.0), "red_01": (-0.2, 0.0)}), SNOOKER_TABLE)
    assert blocked is None or blocked.shot.elevation_deg > clear.shot.elevation_deg


@pytest.mark.parametrize("shot", [Shot(95, 0.8), Shot(95, 2.0, height=-0.3)])
def test_the_robot_plays_the_shot_it_was_asked_for(body, shot):
    table = only_cue_ball(-1.45, -0.35)
    table_side = Records()
    arm = RobotCueArm(body, lambda: table, table_side)
    arm.play(shot)

    (played,) = table_side.shots
    asked = arm.last_reach.pose.shot
    assert math.remainder(played.direction_deg - asked.direction_deg, 360) == pytest.approx(0, abs=0.08)
    assert played.speed == pytest.approx(asked.speed, rel=0.03)
    assert played.side == pytest.approx(asked.side, abs=0.02)
    assert played.height == pytest.approx(asked.height, abs=0.02)
    assert arm.last_stroke.peak_speed_use <= 1 and arm.last_stroke.peak_torque_use <= 1
    assert arm.last_stroke.cue_off_bridge_m < 0.001
    assert arm.last_stroke.bridge_moved_m < 0.001


def test_the_stance_keeps_off_the_table_and_looks_at_the_ball(body):
    table = only_cue_ball(-1.45, -0.35)
    reach = RobotCueArm(body, lambda: table, Records()).can_play(Shot(95, 1.0))
    assert reach.ok, reach.reason
    x, y, _ = reach.stance.base
    assert body._outside_table(x, y)
    body.place(reach.stance.base)
    assert body.collision(reach.stance.angles) is None
    assert reach.stance.sees_cue_ball
    assert body.can_see(reach.stance.angles, ball_centre(table.positions["white"], SNOOKER_TABLE))


def test_the_bridge_and_tip_are_on_the_cue_line(body):
    table = only_cue_ball(-1.45, -0.35)
    reach = RobotCueArm(body, lambda: table, Records()).can_play(Shot(95, 1.0))
    body.place(reach.stance.base)
    body.set_angles(reach.stance.angles)
    pose = reach.pose
    for name in ("bridge", "grip", "cue_tip"):
        position, _ = body.point(name)
        assert np.linalg.norm(np.cross(position - pose.tip_at_contact, pose.axis)) < 0.001, name


def test_a_ball_in_the_middle_of_the_table_is_out_of_reach_without_an_extension(body):
    table_side = Records()
    arm = RobotCueArm(body, lambda: only_cue_ball(0.0, 0.0), table_side)
    assert not arm.can_play(Shot(0, 1.0)).ok
    with pytest.raises(CannotPlayShot):
        arm.play(Shot(0, 1.0))
    assert table_side.shots == []


def test_a_ball_the_robot_would_hit_is_noticed(body):
    reach = RobotCueArm(body, lambda: only_cue_ball(-1.45, -0.35), Records()).can_play(Shot(95, 1.0))
    body.place(reach.stance.base)
    body.set_angles(reach.stance.angles)
    # Put a ball where the bridge hand is.
    (x, y, _), _ = body.point("bridge")
    body.set_balls(TableState({"white": (-1.45, -0.35), "red_01": (x, y)}))
    assert "red_01" in body.collision(reach.stance.angles)
    body.set_balls(None)


def test_the_whole_played_path_is_clear(body):
    table = only_cue_ball(-1.45, -0.35)
    reach = RobotCueArm(body, lambda: table, Records()).can_play(Shot(95, 1.0))
    body.place(reach.stance.base)
    body.set_balls(table)
    for travel, angles in zip(reach.stance.travels, reach.stance.path):
        assert travel > 0 or body.collision(angles) is None, travel


def test_a_wrong_idea_of_where_the_ball_is_shows_up_in_the_shot(body):
    believed, true = only_cue_ball(-1.45, -0.35), only_cue_ball(-1.447, -0.35)
    table_side = Records()
    RobotCueArm(body, lambda: believed, table_side, true_table=lambda: true).play(Shot(95, 1.0))
    assert abs(table_side.shots[0].side) > 0.05


def test_side_spin_that_needs_a_raised_cue_is_refused(body):
    reach = RobotCueArm(body, lambda: only_cue_ball(-1.45, -0.35), Records()).can_play(Shot(95, 1.0, side=0.3))
    assert not reach.ok and "side spin" in reach.reason


def test_a_stroke_too_fast_for_the_joints_is_refused(body):
    reach = RobotCueArm(body, lambda: only_cue_ball(-1.45, -0.35), Records()).can_play(Shot(95, 8.0))
    assert not reach.ok and "faster" in reach.reason


def test_the_body_holds_the_cue_for_every_shot(tmp_path):
    """Near, far with an extension, and a break too fast for its motors, which it only acts out."""
    import json

    from mr147.physics import PhysicsSimulator
    from mr147.pool.replay import Timeline
    from mr147.pool.simulated_table import SimulatedPoolTable
    from mr147.pool.table import POOL_TABLE

    physics = PhysicsSimulator(POOL_TABLE)
    table = SimulatedPoolTable(TableState({"white": (-0.9, 0.0), "9": (0.9, 0.3)}), physics,
                               cue_arm_error=None, camera_error_m=0)
    timeline = Timeline(physics)
    arm = timeline.with_body(timeline.watch_table(table), lambda: table.true_table)
    arm.play(Shot(0, 1.0))
    easy = table.last_shot_played
    table.place_ball("white", (0.3, 0.0))
    arm.play(Shot(0, 1.0))  # the middle of the table, along its length: needs an extension
    far = table.last_shot_played
    table.place_ball("white", (-0.67, 0.0))
    arm.play(Shot(0, 9.0))

    assert (arm.reached, arm.acted, arm.shots) == (2, 1, 3)
    for shot in (easy, far):  # what the tip did, not what was asked
        assert shot != Shot(0, 1.0) and shot.speed == pytest.approx(1.0, abs=0.02)
        assert shot.direction_deg == pytest.approx(0, abs=0.05)
    assert table.last_shot_played == Shot(0, 9.0)
    data = timeline.to_json("")
    assert [e["kind"] for e in data["events"]] == ["body", "shot"] * 3
    near, far, fast = data["events"][::2]
    assert near["extension"] == 0 < far["extension"]
    assert "faster" in fast["acted"] and "acted" not in near
    assert all(e["reached"] and len(e["angles"][0]) == len(arm.body.joints) for e in (near, far, fast))
    assert fast["axis"] == [1, 0, 0]  # the page aims its camera by this when there is no plan, as on the break
    json.dumps(data)


def test_an_extension_moves_the_hands_back_but_not_the_tip():
    table, shot = only_cue_ball(-1.45, -0.35), Shot(95, 1.0)
    grips = []
    for extension in (0.0, 0.35):
        body = RobotBody(SNOOKER_TABLE, extension=extension)
        reach = RobotCueArm(body, lambda: table, Records()).can_play(shot)
        assert reach.ok, reach.reason
        body.place(reach.stance.base)
        body.set_angles(reach.stance.angles)
        tip, grip = body.point("cue_tip")[0], body.point("grip")[0]
        assert np.linalg.norm(tip - reach.pose.tip(-0.005)) < 0.001
        grips.append(np.linalg.norm(tip - grip))
    assert grips[1] - grips[0] == pytest.approx(0.35, abs=1e-6)


def test_the_cue_is_upright_for_walking():
    from mr147.pool.table import POOL_TABLE
    from mr147.robot_body.rack_arm import carrying_pose

    body = RobotBody(POOL_TABLE)
    body.set_angles(carrying_pose(body))
    assert body.point("cue_tip")[1][2, 0] > 0.999


@pytest.mark.parametrize("shot", [Shot(0, 2.0, 0.0, -0.5), Shot(0, 9.0)])
def test_the_hands_and_cue_are_up_except_while_it_plays(shot):
    """So that a ball rolling back never goes through them. The fast one is a break it only acts out."""
    from mr147.robot_body.lift import _touches_a_ball, lowest_over_the_cloth
    from mr147.robot_body.rack_arm import BodyWhenItReaches

    table, swings = TableState({"white": (-0.67, 0.1), "9": (0.9, 0.3)}), []
    body = RobotBody(POOL_TABLE)
    BodyWhenItReaches(body, lambda: table, Records(), swings.append).play(shot)
    swing, = swings
    angles, times = np.array(swing["angles"]), np.arange(len(swing["angles"])) / swing["fps"]
    body.place(swing["base"])
    above = POOL_TABLE.ball_diameter
    assert lowest_over_the_cloth(body, angles[0]) > above
    assert all(lowest_over_the_cloth(body, row) > above for row in angles[times > swing["contact"] + 0.75])
    assert lowest_over_the_cloth(body, angles[np.searchsorted(times, swing["contact"])]) < above

    after = angles[times > swing["contact"] + 0.15]
    assert np.all(np.abs(np.diff(after, axis=0)) * swing["fps"] < body.speed_limit)
    body.set_balls(table)
    assert not _touches_a_ball(body, angles[times < swing["contact"] - 0.1])


def test_the_follow_through_is_short_with_a_ball_just_ahead():
    """The cue ball stops there, or comes back, and the tip would run into it."""
    from mr147.robot_body.body import FOLLOW_THROUGH
    from mr147.robot_body.cue_arm import follow_through_for

    def follow(x, y):
        table = TableState({"white": (0.0, 0.0), "1": (x, y)})
        return follow_through_for(cue_pose(Shot(0, 1.0), table, POOL_TABLE), table, POOL_TABLE)

    assert follow(0.8, 0.0) == follow(-0.12, 0.0) == follow(0.12, 0.2) == FOLLOW_THROUGH
    assert 0.03 < follow(0.12, 0.0) < 0.05


def test_the_robot_can_lean_as_far_over_the_table_as_its_eyes_expect():
    from mr147.vision.camera_vision import VisionSettings

    s, body = VisionSettings(), RobotBody(POOL_TABLE)
    angles = np.zeros(body.model.nq)
    angles[body.joints.index("waist_pitch_joint")] = math.radians(40)
    body.place((0.0, 0.0, 0.0))
    body.set_angles(angles)
    eye, _ = body.point("camera")
    past_the_edge = eye[0] - body.description.base_radius  # with its base against the table
    assert past_the_edge >= s.lean_in
    assert abs(eye[2] - POOL_TABLE.cloth_height - s.leaning_eye_height) < 0.05


def test_it_can_bend_over_the_table_without_touching_anything():
    from mr147.robot_body.cue_pose import RAIL_WIDTH
    from mr147.robot_body.rack_arm import leaning_pose

    body = RobotBody(POOL_TABLE)
    angles = leaning_pose(body)
    assert body.collision(angles) is None
    eye, _ = body.point("camera")
    assert eye[0] > -(POOL_TABLE.length / 2 + RAIL_WIDTH) + 0.2  # its head is over the table
