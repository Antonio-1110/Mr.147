"""Swing the cue with the robot's motors in MuJoCo, and measure what the tip really did."""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from mr147.interfaces.cue_arm import Shot
from mr147.robot_body.body import ADDRESS_GAP, BACKSWING, FOLLOW_THROUGH, RobotBody, Stance
from mr147.robot_body.cue_pose import CuePose, shot_from_tip

TIME_STEP = 0.0005
PLAN_STEP = 0.01
CRUISE = 0.03  # the last few cm before the ball are at a steady speed
STIFFNESS, DAMPING = 2500.0, 100.0  # controller gains (per second squared, per second)


def stroke_profile(speed: float) -> list[tuple[float, float, float, float]]:
    """The stroke as pieces of constant acceleration: (duration, start travel, start speed, acceleration).

    Travel is metres past contact along the cue (negative = behind the ball).
    """
    pieces = []
    t = 0.0

    def smooth(start, end, duration):
        """Move and stop again (half accelerating, half braking)."""
        half, distance = duration / 2, end - start
        a = distance / half**2
        pieces.append((half, start, 0.0, a))
        pieces.append((half, start + distance / 2, a * half, -a))

    def hold(where, duration):
        pieces.append((duration, where, 0.0, 0.0))

    hold(-ADDRESS_GAP, 0.2)
    smooth(-ADDRESS_GAP, -BACKSWING, 0.6)
    hold(-BACKSWING, 0.15)
    run = BACKSWING - CRUISE
    a = speed**2 / (2 * run)
    pieces.append((speed / a, -BACKSWING, 0.0, a))
    pieces.append(((CRUISE + 0.01) / speed, -CRUISE, speed, 0.0))
    brake = FOLLOW_THROUGH - 0.01
    pieces.append((2 * brake / speed, 0.01, speed, -speed**2 / (2 * brake)))
    hold(FOLLOW_THROUGH, 0.1)
    return pieces


def travel_at(pieces, t: float) -> float:
    for duration, start, speed, a in pieces:
        if t <= duration:
            return start + speed * t + a * t * t / 2
        t -= duration
    duration, start, speed, a = pieces[-1]
    return start + speed * duration + a * duration**2 / 2


@dataclass(frozen=True)
class StrokeResult:
    played: Shot | None  # what the tip actually did; None if it never reached the ball
    times: np.ndarray
    angles: np.ndarray  # joint angles at each time, as simulated
    peak_speed_use: float  # fastest joint, as a share of its speed limit
    peak_torque_use: float  # hardest-working motor, as a share of its torque limit
    bridge_moved_m: float  # how far the bridge hand drifted
    cue_off_bridge_m: float  # how far the cue's axis strayed from the bridge point
    contact_time: float | None


def joint_path(body: RobotBody, stance: Stance, pose: CuePose, speed: float) -> tuple[np.ndarray, np.ndarray]:
    """Joint angles over time for the stroke: only the grip arm moves."""
    body.place(stance.base)
    pieces = stroke_profile(speed)
    total = sum(p[0] for p in pieces)
    # Solve at points spaced evenly along the cue, then time them with the profile.
    travels = np.arange(-BACKSWING, FOLLOW_THROUGH + PLAN_STEP / 2, PLAN_STEP)
    solved, angles = [], None
    for travel in travels:
        angles = body.solve(stance.angles if angles is None else angles, body.description.grip_arm,
                            grip=(pose.tip(travel), pose.axis))
        if angles is None:
            raise ValueError(f"no arm pose with the tip {travel:.2f} m from the ball")
        solved.append(angles)
    solved = np.array(solved)
    times = np.arange(0.0, total, TIME_STEP)
    wanted = np.array([travel_at(pieces, t) for t in times])
    path = np.column_stack([np.interp(wanted, travels, solved[:, j]) for j in range(solved.shape[1])])
    return times, path


def speed_use(body: RobotBody, times: np.ndarray, path: np.ndarray) -> float:
    """The fastest any joint has to turn along `path`, as a share of its limit."""
    # Averaged over 10 ms: the path is made of straight bits with corners between them.
    steps = round(0.01 / TIME_STEP)
    return float(np.max(np.abs(path[steps:] - path[:-steps]) / (steps * TIME_STEP) / body.speed_limit))


def swing(body: RobotBody, stance: Stance, pose: CuePose) -> StrokeResult:
    """Drive the motors along the stroke and watch the tip."""
    speed = pose.shot.speed
    times, wanted = joint_path(body, stance, pose, speed)
    # Smooth velocity and acceleration targets (the path is made of straight bits).
    window = np.ones(21) / 21

    def smoothed(x):
        padded = np.pad(x, ((10, 10), (0, 0)), mode="edge")
        return np.column_stack([np.convolve(padded[:, j], window, "valid") for j in range(x.shape[1])])

    wanted = smoothed(wanted)
    velocity = smoothed(np.gradient(wanted, TIME_STEP, axis=0))
    acceleration = smoothed(np.gradient(velocity, TIME_STEP, axis=0))

    model, data = body.model, body.data
    model.opt.timestep = TIME_STEP
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT  # checked beforehand
    try:
        mujoco.mj_resetData(model, data)
        data.qpos[:] = wanted[0]
        mujoco.mj_forward(model, data)
        bridge_start = body.point("bridge")[0]
        mass = np.zeros(model.nv)  # inertia matrix times the wanted acceleration
        history = np.zeros_like(wanted)
        peak_speed = peak_torque = moved = off = 0.0
        played = contact_time = None
        last_tip, last_travel = None, None
        for i, t in enumerate(times):
            history[i] = data.qpos
            push = acceleration[i] + STIFFNESS * (wanted[i] - data.qpos) + DAMPING * (velocity[i] - data.qvel)
            mujoco.mj_mulM(model, data, mass, push)
            torque = mass + data.qfrc_bias
            peak_torque = max(peak_torque, float(np.max(np.abs(torque) / body.torque_limit)))
            data.qfrc_applied[:] = np.clip(torque, -body.torque_limit, body.torque_limit)
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            peak_speed = max(peak_speed, float(np.max(np.abs(data.qvel) / body.speed_limit)))

            tip, rotation = body.point("cue_tip")
            axis = rotation[:, 0]
            bridge = body.point("bridge")[0]
            moved = max(moved, float(np.linalg.norm(bridge - bridge_start)))
            off = max(off, float(np.linalg.norm(np.cross(bridge - tip, axis))))
            travel = float(np.dot(tip - pose.tip_at_contact, pose.axis))
            forward = t > 0.9  # past the backswing
            if played is None and forward and last_travel is not None and last_travel < 0 <= travel:
                share = -last_travel / (travel - last_travel)
                at_contact = last_tip + share * (tip - last_tip)
                tip_velocity = (tip - last_tip) / TIME_STEP
                played = shot_from_tip(at_contact, tip_velocity, axis, pose.ball_centre, body.table.ball_diameter / 2)
                contact_time = float(t)
            last_tip, last_travel = tip, travel
    finally:
        model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    return StrokeResult(played, times, history, peak_speed, peak_torque, moved, off, contact_time)


def aim_error_deg(asked: Shot, played: Shot) -> float:
    return math.remainder(played.direction_deg - asked.direction_deg, 360)
