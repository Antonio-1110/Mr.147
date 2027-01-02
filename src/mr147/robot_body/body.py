"""The robot: its URDF, where to stand, and the joint angles that put its hands on the cue line."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from mr147.game_table import GameTable
from mr147.robot_body.cue_pose import RAIL_HEIGHT, RAIL_WIDTH, CuePose, ball_centre
from mr147.table_memory.table_state import TableState

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "forearm_roll", "wrist_pitch", "wrist_roll")


@dataclass(frozen=True)
class BodyDescription:
    """Everything that is particular to one robot. Change this and the URDF to change robots."""

    urdf: Path = Path(__file__).with_name("two_arm.urdf")
    base_link: str = "base"
    grip_arm: tuple[str, ...] = tuple(f"right_{j}_joint" for j in ARM)
    bridge_arm: tuple[str, ...] = tuple(f"left_{j}_joint" for j in ARM)
    waist: tuple[str, ...] = ("waist_yaw_joint", "waist_pitch_joint")
    neck: tuple[str, str] = ("neck_pan_joint", "neck_tilt_joint")  # turn, then nod
    hands: tuple[str, str] = ("right_hand", "left_hand")  # links that hold the cue: grip, bridge
    cue_link: str = "cue"
    cue_butt: float = -0.27  # where the cue ends, along its own link
    # Pairs of links that meet at a joint that folds, so touching there is normal.
    elbows: tuple[tuple[str, str], ...] = (("right_upper_arm", "right_forearm"), ("left_upper_arm", "left_forearm"))
    base_radius: float = 0.2
    camera_view_deg: tuple[float, float] = (70.0, 45.0)  # how wide and tall the camera sees
    # A comfortable starting pose for the solver (joint name -> radians). Others start at 0.
    ready: dict[str, float] = field(default_factory=lambda: {
        "waist_pitch_joint": 0.6,
        "right_shoulder_pitch_joint": 0.3, "right_shoulder_roll_joint": -0.4, "right_elbow_joint": -1.5,
        "left_shoulder_pitch_joint": -1.0, "left_shoulder_roll_joint": 0.2, "left_elbow_joint": -0.6,
    })


ADDRESS_GAP = 0.005  # tip to ball while taking aim
BACKSWING = 0.20
FOLLOW_THROUGH = 0.10


@dataclass(frozen=True)
class Stance:
    """Where the robot stands and how it holds itself, ready to play one shot."""

    base: tuple[float, float, float]  # x, y on the floor, heading in degrees
    angles: np.ndarray  # every joint, in the model's order, with the tip just behind the ball
    sees_cue_ball: bool
    travels: np.ndarray  # points along the stroke (metres past contact) ...
    path: np.ndarray  # ... and the joint angles at each
    follow_through: float = FOLLOW_THROUGH  # how far past contact the tip goes


MOST_BALLS = 22
PARKED = [0.0, 0.0, -5.0]  # where ball markers that aren't in use go
HAND_GIVE = 0.003  # how far the bridge hand may "sink" into the cloth or rail: skin, not wood
PLAN_STEP = 0.01  # spacing of the solved points along the stroke
TIP_ON_CLOTH = "cue touches the cloth"
EXTENSION_RADIUS = 0.0125
EXTENSION_WEIGHT = 0.3  # kg per metre


class RobotBody:
    """extension: metres of tube pushed onto the end of the cue, as players do for a far cue ball.
    Both hands then hold the cue that much further back, so the robot stands further back too."""

    def __init__(self, table: GameTable, description: BodyDescription = BodyDescription(), extension: float = 0.0):
        self.table = table
        self.extension = extension
        self.description = description
        self.model = self._build_model()
        self.data = mujoco.MjData(self.model)
        self._balls = []
        self._elbows = [set(pair) for pair in description.elbows]
        self._place_balls(self.data)
        self.joints = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(self.model.njnt)]
        self.lower, self.upper = self.model.jnt_range[:, 0].copy(), self.model.jnt_range[:, 1].copy()
        root = ET.parse(description.urdf).getroot()
        limits = {j.get("name"): j.find("limit") for j in root.findall("joint")}
        missing = [n for n in self.joints if limits.get(n) is None]
        if missing:
            raise ValueError(f"the URDF needs a <limit> (effort, velocity, range) on: {', '.join(missing)}")
        for name in ("grip", "bridge", "camera", "cue_tip", description.cue_link, *description.hands):
            self._body(name)
        self.torque_limit = np.array([float(limits[n].get("effort")) for n in self.joints])
        self.speed_limit = np.array([float(limits[n].get("velocity")) for n in self.joints])
        self._table_geoms = {
            i for i in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("table_")
        }

    # ---- the simulator model -------------------------------------------------------------

    def _build_model(self) -> mujoco.MjModel:
        spec = mujoco.MjSpec.from_file(str(self.description.urdf))
        if self.extension:
            cue, butt = spec.body(self.description.cue_link), self.description.cue_butt
            cue.pos = cue.pos + np.array([self.extension, 0, 0])  # the hand is on the tube, behind the cue
            cue.add_geom(name="cue_extension", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[EXTENSION_RADIUS, 0, 0],
                         fromto=[butt - self.extension, 0, 0, butt, 0, 0], mass=EXTENSION_WEIGHT * self.extension)
        half_x, half_y = self.table.length / 2, self.table.width / 2
        world = spec.worldbody

        def block(name, centre, size, colour):
            world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=centre,
                           size=[s / 2 for s in size], rgba=colour)

        cloth, wood = [0.05, 0.45, 0.2, 1], [0.35, 0.2, 0.1, 1]
        block("table_bed", [0, 0, self.table.cloth_height - 0.05], [2 * half_x, 2 * half_y, 0.1], cloth)
        rail_z, rail_h = self.table.cloth_height + RAIL_HEIGHT / 2 - 0.05, RAIL_HEIGHT + 0.1
        for sign, side in ((1, "a"), (-1, "b")):
            block(f"table_end_{side}", [sign * (half_x + RAIL_WIDTH / 2), 0, rail_z],
                  [RAIL_WIDTH, 2 * (half_y + RAIL_WIDTH), rail_h], wood)
            block(f"table_side_{side}", [0, sign * (half_y + RAIL_WIDTH / 2), rail_z],
                  [2 * half_x, RAIL_WIDTH, rail_h], wood)
        # Markers for the balls on the table, so the robot can be checked against them.
        for i in range(MOST_BALLS):
            marker = world.add_body(name=f"ball_{i}", pos=PARKED, mocap=True)
            marker.add_geom(name=f"ball_{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[self.table.ball_diameter / 2, 0, 0],
                            rgba=[0.8, 0.05, 0.05, 1])
        world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.1], rgba=[0.6, 0.6, 0.6, 1])
        world.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
        return spec.compile()

    def _body(self, name: str) -> int:
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if i < 0:
            raise ValueError(f"the URDF has no link called {name!r}")
        return i

    def point(self, name: str, data: mujoco.MjData | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Position and rotation matrix of a named link, as the robot is now."""
        data = self.data if data is None else data
        i = self._body(name)
        return data.xpos[i].copy(), data.xmat[i].reshape(3, 3).copy()

    def place(self, base: tuple[float, float, float]) -> None:
        i = self._body(self.description.base_link)
        heading = math.radians(base[2])
        self.model.body_pos[i] = [base[0], base[1], 0.0]
        self.model.body_quat[i] = [math.cos(heading / 2), 0, 0, math.sin(heading / 2)]

    def set_angles(self, angles: np.ndarray) -> None:
        self.data.qpos[:] = angles
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    # ---- inverse kinematics --------------------------------------------------------------

    def _indices(self, names) -> list[int]:
        return [self.joints.index(n) for n in names]

    def solve(self, start: np.ndarray, move, grip=None, bridge=None, iterations: int = 120,
              hand_down: bool = False) -> np.ndarray | None:
        """Joint angles that put the cue tip and/or the bridge hand where asked.

        move:   names of the joints allowed to move.
        grip:   (tip position, cue axis): the cue held by the grip hand. Turning the
                cue about its own length is left free.
        bridge: position for the bridge hand.
        Returns None if the robot can't get there.
        """
        free = self._indices(move)
        angles = start.copy()
        jac_p, jac_r = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(iterations):
            self.set_angles(angles)
            errors, rows = [], []
            if grip is not None:
                target, axis = grip
                tip, rotation = self.point("cue_tip")
                mujoco.mj_jacBody(self.model, self.data, jac_p, jac_r, self._body("cue_tip"))
                along = rotation[:, 0]
                errors += [target - tip, 0.5 * np.cross(along, axis)]
                # Only turning that moves the cue's direction counts, not rolling it.
                rows += [jac_p[:, free].copy(), 0.5 * (np.eye(3) - np.outer(along, along)) @ jac_r[:, free]]
            if bridge is not None:
                hand, _ = self.point("bridge")
                mujoco.mj_jacBody(self.model, self.data, jac_p, jac_r, self._body("bridge"))
                errors.append(bridge - hand)
                rows.append(jac_p[:, free].copy())
                if hand_down:  # wrist above the bridge point, so the hand stands on the cloth
                    up = self.point("bridge")[1][:, 2]
                    vertical = np.array([0.0, 0.0, 1.0])
                    errors.append(0.2 * np.cross(up, vertical))
                    rows.append(0.2 * (np.eye(3) - np.outer(up, up)) @ jac_r[:, free])
            error, jacobian = np.concatenate(errors), np.vstack(rows)
            if np.abs(error).max() < 1e-6:
                return angles
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-4 * np.eye(len(error)), error)
            angles[free] = np.clip(angles[free] + np.clip(step, -0.3, 0.3), self.lower[free], self.upper[free])
        return angles if np.abs(error).max() < 2e-4 else None

    # ---- collisions ----------------------------------------------------------------------

    def set_balls(self, table_state: TableState | None) -> None:
        """Put the ball markers where the balls are."""
        self._balls = [] if table_state is None else [
            (ball_id, ball_centre(position, self.table)) for ball_id, position in table_state.positions.items()
        ]
        if len(self._balls) > MOST_BALLS:
            raise ValueError("more balls than the model has markers for")
        self._place_balls(self.data)

    @property
    def ball_count(self) -> int:
        return len(self._balls)

    def _place_balls(self, data: mujoco.MjData) -> None:
        for i in range(MOST_BALLS):
            data.mocap_pos[i] = self._balls[i][1] if i < len(self._balls) else PARKED

    def _role(self, body: str) -> str | None:
        if body in self.description.hands:
            return ("grip_hand", "bridge_hand")[self.description.hands.index(body)]
        return None

    def collision(self, angles: np.ndarray) -> str | None:
        """What is bumping into what at these angles, or None."""
        self.data.qpos[:] = angles
        self._place_balls(self.data)
        mujoco.mj_forward(self.model, self.data)
        for contact in self.data.contact[: self.data.ncon]:
            if contact.dist > 0:
                continue
            geoms = (contact.geom1, contact.geom2)
            bodies = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[g]) for g in geoms]
            balls = [b for b in bodies if b.startswith("ball_")]
            if balls:
                if len(balls) == 2:
                    continue  # two balls touching
                other = bodies[1] if bodies[0] == balls[0] else bodies[0]
                ball_id = self._balls[int(balls[0][5:])][0]
                if ball_id == self.table.cue_ball and other == self.description.cue_link:
                    continue  # that is the shot
                return f"{other} hits the {ball_id} ball"
            # Neighbouring parts of one arm meet at the elbow; the joint limits look after that.
            if set(bodies) in self._elbows:
                continue
            if "world" in bodies:
                if not self._table_geoms.intersection(geoms):
                    continue  # standing on the floor
                other = bodies[1] if bodies[0] == "world" else bodies[0]
                if self._role(other) == "bridge_hand" and contact.dist > -HAND_GIVE:
                    continue  # the bridge hand rests on the cloth or the rail
                bed = any(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) == "table_bed" for g in geoms)
                return TIP_ON_CLOTH if bed and other == self.description.cue_link else f"{other} hits the table"
            # The hands are meant to touch the cue.
            if self.description.cue_link in bodies and any(self._role(b) for b in bodies):
                continue
            return f"{bodies[0]} hits {bodies[1]}"
        return None

    # ---- the stroke ------------------------------------------------------------------------

    def stroke_path(self, address: np.ndarray, pose: CuePose) -> tuple[np.ndarray, np.ndarray, str | None]:
        """Joint angles with the tip at points along the stroke: (travels, angles, what went wrong).

        This is the path that gets played, so it is the one that gets checked. Only the grip
        arm moves. Travel is metres past contact (negative = behind the ball).
        """
        travels = np.arange(-BACKSWING, FOLLOW_THROUGH + PLAN_STEP / 2, PLAN_STEP)
        solved = np.tile(address, (len(travels), 1))
        start = int(np.argmin(np.abs(travels)))  # begin at the ball and work outwards
        for indices in (range(start, -1, -1), range(start + 1, len(travels))):
            angles = address
            for i in indices:
                angles = self.solve(angles, self.description.grip_arm, grip=(pose.tip(travels[i]), pose.axis))
                if angles is None:
                    return travels, solved, "the grip arm can't make the whole stroke"
                solved[i] = angles
        # Check the points and halfway between them. Once it is struck the cue ball is gone, and
        # the tip may brush the cloth, as a player's does after a low shot.
        after_contact = (f"{self.description.cue_link} hits the {self.table.cue_ball} ball", TIP_ON_CLOTH)
        halfway = (solved[1:] + solved[:-1]) / 2
        for travel, angles in [*zip(travels, solved), *zip(travels[:-1] + PLAN_STEP / 2, halfway), (-ADDRESS_GAP, address)]:
            trouble = self.collision(angles)
            if trouble and not (travel > 0 and trouble in after_contact):
                return travels, solved, trouble
        return travels, solved, None

    # ---- where to stand ------------------------------------------------------------------

    def _outside_table(self, x: float, y: float) -> bool:
        edge_x = self.table.length / 2 + RAIL_WIDTH
        edge_y = self.table.width / 2 + RAIL_WIDTH
        dx, dy = max(abs(x) - edge_x, 0.0), max(abs(y) - edge_y, 0.0)
        return math.hypot(dx, dy) >= self.description.base_radius

    def _stances(self, pose: CuePose):
        """Places to try standing: beside the cue, chest turned across it, grip arm at the back."""
        aim = pose.shot.direction_deg
        forward = np.array([math.cos(math.radians(aim)), math.sin(math.radians(aim))])
        left = np.array([-forward[1], forward[0]])
        for back in (0.7, 0.85, 0.55, 1.0, 0.4, 1.15):
            back += self.extension
            for aside in (0.35, 0.45, 0.25, 0.55):
                for turn in (-60, -40, -80, -20):
                    x, y = pose.ball_centre[:2] - back * forward + aside * left
                    if self._outside_table(x, y):
                        yield (float(x), float(y), aim + turn)
        # No room on that side (the cue lies along a rail): stand behind the cue, or across it.
        for back in (1.0, 0.85, 1.15, 0.7):
            back += self.extension
            for aside in (0.1, -0.1, -0.25, -0.4):
                for turn in (0, -25, 25):
                    x, y = pose.ball_centre[:2] - back * forward + aside * left
                    if self._outside_table(x, y):
                        yield (float(x), float(y), aim + turn)

    def _start_angles(self) -> np.ndarray:
        angles = np.zeros(self.model.nq)
        for name, value in self.description.ready.items():
            angles[self.joints.index(name)] = value
        return angles

    def find_stance(self, pose: CuePose, table_state: TableState,
                    extra_check: Callable[[Stance], str | None] | None = None,
                    bases=None) -> tuple[Stance | None, str]:
        """Somewhere to stand from which the whole stroke can be made. Also says why not.

        extra_check can turn a stance down (by saying why), and the search carries on.
        bases: only try standing at these spots.
        """
        d = self.description
        everything = (*d.waist, *d.grip_arm, *d.bridge_arm)
        self.set_balls(table_state)
        reason = "too far from the edge of the table"
        bridge = pose.bridge - self.extension * pose.axis
        for base in self._stances(pose) if bases is None else bases:
            self.place(base)
            aim = dict(grip=(pose.tip(-ADDRESS_GAP), pose.axis), bridge=bridge, iterations=80)
            # Preferably with the bridge hand standing upright; any way up if that can't be done.
            address = self.solve(self._start_angles(), everything, hand_down=True, **aim)
            if address is None or self.collision(address):
                address = self.solve(self._start_angles(), everything, **aim)
            if address is None:
                reason = "the hands can't both get onto the cue line"
                continue
            address, sees = self._look_at(address, pose.ball_centre)
            trouble = self.collision(address)
            if not trouble:
                travels, angles, trouble = self.stroke_path(address, pose)
            if not trouble:
                stance = Stance(base, address, sees, travels, angles)
                trouble = extra_check(stance) if extra_check else None
            if not trouble:
                return stance, "ok"
            reason = trouble
        return None, reason

    def _look_at(self, angles: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, bool]:
        """Turn the head towards `target`. Also says whether the camera can see it."""
        angles = angles.copy()
        pan, tilt = self._indices(self.description.neck)
        for _ in range(6):
            self.set_angles(angles)
            position, rotation = self.point("camera")
            x, y, z = rotation.T @ (target - position)
            angles[pan] = np.clip(angles[pan] + math.atan2(y, x), self.lower[pan], self.upper[pan])
            angles[tilt] = np.clip(angles[tilt] - math.atan2(z, math.hypot(x, y)), self.lower[tilt], self.upper[tilt])
        return angles, self.can_see(angles, target)

    def can_see(self, angles: np.ndarray, target: np.ndarray) -> bool:
        """Is `target` inside the camera's picture? (Does not check what is in the way.)"""
        self.set_angles(angles)
        position, rotation = self.point("camera")
        x, y, z = rotation.T @ (target - position)
        wide, tall = self.description.camera_view_deg
        return x > 0 and abs(math.degrees(math.atan2(y, x))) <= wide / 2 and abs(math.degrees(math.atan2(z, x))) <= tall / 2
