"""Let the robot body play a whole rack.

It swings each shot with its motors, pushing an extension onto the cue when the cue ball is far
from every edge. Two kinds of shot it can only act out: a break faster than its motors can turn,
and side spin with the cue raised over a rail (that curves the cue ball, and the planner doesn't
allow for it). It makes those movements too, but the plain simulated arm decides how the balls
roll. `on_swing` is told which it was, and the replay page says so.
"""

import math
from collections.abc import Callable
from xml.etree import ElementTree as ET

import numpy as np

from mr147.interfaces.cue_arm import CueArm, Shot
from mr147.robot_body.body import RobotBody, Stance
from mr147.robot_body.cue_arm import CannotPlayShot, RobotCueArm
from mr147.robot_body.cue_pose import RAIL_WIDTH, ball_centre, cue_pose
from mr147.robot_body.lift import lift_clear
from mr147.robot_body.stroke import END_HOLD, TIME_STEP, aim_error_deg, joint_path, stroke_profile, stroke_travel
from mr147.table_memory.table_state import TableState

SWING_FPS = 60
EXTENSIONS = (0.35, 0.7, 1.05, 1.4, 1.75)  # metres
STRAIGHT_DEG = 0.05  # a swing further off its line than this is not worth playing


class _Keep:
    shot: Shot | None = None

    def play(self, shot: Shot) -> None:
        self.shot = shot


class BodyWhenItReaches:
    """A CueArm: the body's own stroke where its motors can make it, the plain arm (`strike`) where not.

    true_table: where the balls are. The body stands and reaches by these; the aim still comes
                from the planner, so from what the camera saw.
    strike:     rolls the balls (the simulated table, which also adds its usual arm error).
    on_swing:   gets a dict about each shot, just before the balls roll.
    """

    def __init__(self, body: RobotBody, true_table: Callable[[], TableState], strike: CueArm,
                 on_swing: Callable[[dict], None] | None = None):
        self.body, self.true_table, self.strike, self.on_swing = body, true_table, strike, on_swing
        self.bodies = [body] + [RobotBody(body.table, body.description, e) for e in EXTENSIONS]
        self.standing = ready_pose(body)
        self.reached = self.acted = self.shots = 0  # its own strokes, those it only acted out, all

    def play(self, shot: Shot) -> None:
        self.shots += 1
        played, swing = self._own_stroke(shot)
        if played is None:
            swing = self._acted_out(shot, reason=swing) or self._cue_alone(shot, reason=swing)
        self.reached += played is not None
        self.acted += bool(swing.get("acted"))
        if self.on_swing:
            a = math.radians((played or shot).direction_deg)
            self.on_swing({"axis": _round((math.cos(a), math.sin(a), 0.0), 5)} | swing)
        self.strike.play(played or shot)

    def _own_stroke(self, shot: Shot) -> tuple[Shot | None, dict | str]:
        """What the cue tip did, and the swing. Or None, and why it can't."""
        reasons = []
        for body in self.bodies:
            kept = _Keep()
            arm = RobotCueArm(body, self.true_table, kept)
            try:
                arm.play(shot)
            except CannotPlayShot as why:
                reasons.append(str(why))
                if "side spin" in reasons[-1] or "faster" in reasons[-1] or "in the cue's way" in reasons[-1]:
                    break  # a longer cue won't change that
                continue
            stroke = arm.last_stroke
            if abs(aim_error_deg(arm.last_reach.pose.shot, stroke.played)) > STRAIGHT_DEG:
                reasons.append("its arm can't swing straight from there")
                continue
            return kept.shot, self._swing(body, arm.last_reach.stance, shot.speed, stroke.angles, stroke.contact_time)
        return None, reasons[-1]

    def _acted_out(self, shot: Shot, reason: str) -> dict | None:
        """The same movement without the motors: the joints simply follow the path."""
        if "both get onto" in reason:
            return None  # the hands don't fit, whoever moves them
        for body in self.bodies:
            reach = RobotCueArm(body, self.true_table, _Keep()).can_play(shot, in_principle=True)
            if reach.ok:
                times, angles = joint_path(reach.stance, shot.speed)
                travels = stroke_travel(shot.speed, times, reach.stance.follow_through)
                contact = next(t for t, travel in zip(times, travels) if t > 0.9 and travel >= 0)
                return self._swing(body, reach.stance, shot.speed, angles, float(contact)) | {"acted": reason}
        return None

    def _swing(self, body: RobotBody, stance: Stance, speed: float, angles: np.ndarray, contact: float) -> dict:
        """The stroke, between lowering the hands to the cloth and lifting them out of the balls' way."""
        every = round(1 / (SWING_FPS * TIME_STEP))
        stroke_ends = sum(p[0] for p in stroke_profile(speed, stance.follow_through)) - END_HOLD
        rows = list(angles[::every])
        body.set_balls(None)  # the cue ball may be anywhere by now: only mind the table and itself
        up = lift_clear(body, stance, angles[min(len(angles) - 1, round(stroke_ends / TIME_STEP))], self.standing, every * TIME_STEP)
        if up is not None:
            rows = [*angles[: round(stroke_ends / TIME_STEP) : every], *up]
        body.set_balls(self.true_table())
        down = lift_clear(body, stance, angles[0], self.standing, every * TIME_STEP)
        if down is not None:
            rows = [*down[:0:-1], *rows]
            contact += (len(down) - 1) * every * TIME_STEP
        return {"reached": True, "base": _round(stance.base), "fps": 1 / (every * TIME_STEP),
                "angles": [_round(row) for row in rows],
                "contact": round(contact, 4), "extension": body.extension}

    def _cue_alone(self, shot: Shot, reason: str) -> dict:
        """Just the cue line, with nobody holding it: metres, z up from the floor."""
        state = self.true_table()
        pose = cue_pose(shot, state, self.body.table)
        if pose is not None:
            tip, axis = pose.tip_at_contact, pose.axis
        else:
            a = math.radians(shot.direction_deg)
            axis = np.array([math.cos(a), math.sin(a), 0.0])
            tip = ball_centre(state.positions["white"], self.body.table) - self.body.table.ball_radius * axis
        return {"reached": False, "reason": reason, "tip": _round(tip), "axis": _round(axis, 5)}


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
    return {"links": list(links.values()), "carry": _round(carrying_pose(body)), "ready": _round(ready_pose(body)), "lean": _round(leaning_pose(body)),
            "rail_width": RAIL_WIDTH,
            "cloth_height": body.table.cloth_height, "cue_butt": body.description.cue_butt, "neck": [body.joints.index(n) for n in body.description.neck]}


def carrying_pose(body: RobotBody) -> np.ndarray:
    """Standing up with the cue held upright at its side and the other arm hanging, for walking round the table."""
    angles = ready_pose(body).copy()
    angles[[body.joints.index(joint) for joint in body.description.bridge_arm]] = 0
    return angles


def ready_pose(body: RobotBody) -> np.ndarray:
    """The same with the other hand up at its chest: between walking and bending down, so it clears balls and rails."""
    body.place((0.0, 0.0, 0.0))
    up = np.array([0.0, 0.0, 1.0])
    start = np.zeros(body.model.nq)
    for joint, angle in {"right_elbow_joint": -1.4, "right_forearm_roll_joint": -1.5, "left_shoulder_pitch_joint": -0.8,
                         "left_shoulder_roll_joint": 0.3, "left_elbow_joint": -2.0}.items():
        start[body.joints.index(joint)] = angle
    for x, y, z in ((0.35, -0.35, 1.15), (0.3, -0.3, 1.0), (0.35, -0.25, 1.05), (0.3, -0.35, 0.9), (0.4, -0.3, 1.1)):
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
