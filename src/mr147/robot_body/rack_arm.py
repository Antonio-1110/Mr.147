"""Let the robot body play a whole rack: it swings the shots it can reach, and says so when it can't.

The body only reaches about a third of the shots on a pool table. When it can't make a shot,
the plain simulated arm plays it instead (a cue with no robot behind it), so the rack goes on,
and `on_swing` is told which of the two it was. The replay page shows the difference.
"""

import math
from collections.abc import Callable
from xml.etree import ElementTree as ET

import numpy as np

from mr147.interfaces.cue_arm import CueArm, Shot
from mr147.robot_body.body import RobotBody
from mr147.robot_body.cue_arm import CannotPlayShot, RobotCueArm
from mr147.robot_body.cue_pose import RAIL_WIDTH, ball_centre, cue_pose
from mr147.robot_body.stroke import TIME_STEP
from mr147.table_memory.table_state import TableState

SWING_FPS = 60


class _Keep:
    shot: Shot | None = None

    def play(self, shot: Shot) -> None:
        self.shot = shot


class BodyWhenItReaches:
    """A CueArm: the body where it can, the plain arm (`strike`) where it can't.

    true_table: where the balls are. The body stands and reaches by these; the aim still comes
                from the planner, so from what the camera saw.
    strike:     rolls the balls (the simulated table, which also adds its usual arm error).
    on_swing:   gets a dict about each shot, just before the balls roll (see _describe).
    """

    def __init__(self, body: RobotBody, true_table: Callable[[], TableState], strike: CueArm,
                 on_swing: Callable[[dict], None] | None = None):
        self.body, self.true_table, self.strike, self.on_swing = body, true_table, strike, on_swing
        self.reached = self.shots = 0

    def play(self, shot: Shot) -> None:
        kept = _Keep()
        arm = RobotCueArm(self.body, self.true_table, kept)
        reason = ""
        try:
            arm.play(shot)
        except CannotPlayShot as why:
            reason = str(why)
        self.shots += 1
        self.reached += kept.shot is not None
        if self.on_swing:
            self.on_swing(self._describe(shot, arm if kept.shot is not None else None, reason))
        self.strike.play(kept.shot or shot)

    def _describe(self, shot: Shot, arm: RobotCueArm | None, reason: str) -> dict:
        if arm is None:  # just the cue line: metres, z up from the floor
            state = self.true_table()
            pose = cue_pose(shot, state, self.body.table)
            if pose is not None:
                tip, axis = pose.tip_at_contact, pose.axis
            else:
                a = math.radians(shot.direction_deg)
                axis = np.array([math.cos(a), math.sin(a), 0.0])
                tip = ball_centre(state.positions["white"], self.body.table) - self.body.table.ball_radius * axis
            return {"reached": False, "reason": reason, "tip": _round(tip), "axis": _round(axis, 5)}
        stroke, stance = arm.last_stroke, arm.last_reach.stance
        every = round(1 / (SWING_FPS * TIME_STEP))
        return {"reached": True, "base": _round(stance.base), "fps": 1 / (every * TIME_STEP),
                "angles": [_round(row) for row in stroke.angles[::every]],
                "contact": round(stroke.contact_time, 4)}


def drawing_of(body: RobotBody) -> dict:
    """The robot as plain data, for drawing it elsewhere: links, joints and simple shapes from its URDF."""
    root = ET.parse(body.description.urdf).getroot()

    def numbers(element, name, default="0 0 0"):
        return [float(v) for v in (element.get(name, default) if element is not None else default).split()]

    links = {}
    for link in root.findall("link"):
        shapes = []
        for visual in link.findall("visual"):
            origin, shape = visual.find("origin"), visual.find("geometry")[0]
            size = numbers(shape, "size") if shape.tag == "box" else [float(shape.get("radius")), float(shape.get("length"))]
            shapes.append({"kind": shape.tag, "size": size, "xyz": numbers(origin, "xyz"), "rpy": numbers(origin, "rpy")})
        links[link.get("name")] = {"name": link.get("name"), "parent": None, "shapes": shapes}
    for joint in root.findall("joint"):
        name, origin = joint.get("name"), joint.find("origin")
        links[joint.find("child").get("link")].update(
            parent=joint.find("parent").get("link"), xyz=numbers(origin, "xyz"), rpy=numbers(origin, "rpy"),
            axis=numbers(joint.find("axis"), "xyz") if joint.find("axis") is not None else None,
            joint=body.joints.index(name) if name in body.joints else None)
    return {"links": list(links.values()), "carry": _round(carrying_pose(body)), "lean": _round(leaning_pose(body)), "rail_width": RAIL_WIDTH,
            "cloth_height": body.table.cloth_height, "neck": [body.joints.index(n) for n in body.description.neck]}


def carrying_pose(body: RobotBody) -> np.ndarray:
    """Standing up with the cue held upright at its side, for walking round the table."""
    body.place((0.0, 0.0, 0.0))
    up = np.array([0.0, 0.0, 1.0])
    for x, y, z in ((0.3, -0.3, 1.0), (0.35, -0.25, 1.05), (0.3, -0.35, 0.9), (0.4, -0.3, 1.1)):
        start = np.zeros(body.model.nq)
        start[body.joints.index("right_elbow_joint")] = -1.4
        start[body.joints.index("right_forearm_roll_joint")] = -1.5
        angles = body.solve(start, body.description.grip_arm, grip=(np.array([x, y, z + 1.2]), up), iterations=300)
        if angles is not None:
            return angles
    raise ValueError("this robot can't hold the cue upright")


def leaning_pose(body: RobotBody, bend_deg: float = 40.0) -> np.ndarray:
    """Standing at the rail, bent over the table for a closer look, the cue still upright at its side."""
    table = body.table
    x = -(table.length / 2 + RAIL_WIDTH + body.description.base_radius + 0.02)
    body.place((x, 0.0, 0.0))
    start = np.zeros(body.model.nq)
    for joint, angle in {"waist_pitch_joint": math.radians(bend_deg), "right_elbow_joint": -1.4, "right_forearm_roll_joint": -1.5,
                         "left_shoulder_pitch_joint": 0.5, "left_shoulder_roll_joint": 0.15, "left_elbow_joint": -0.6}.items():
        start[body.joints.index(joint)] = angle
    for ahead, aside, high in ((0.2, -0.4, 2.0), (0.1, -0.5, 2.0), (0.2, -0.5, 1.8), (0.1, -0.5, 2.2)):
        angles = body.solve(start, body.description.grip_arm, iterations=200,
                            grip=(np.array([x + ahead, aside, high]), np.array([0.0, 0.0, 1.0])))
        if angles is not None and body.collision(angles) is None:
            return angles
    raise ValueError("this robot can't bend over the table with the cue in its hand")


def _round(values, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in values]
