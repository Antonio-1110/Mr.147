"""After the stroke: get the cue and both hands up, clear of any ball that comes rolling back."""

import mujoco
import numpy as np

from mr147.robot_body.body import RobotBody, Stance

DRAW_BACK = 0.12  # metres
CLEAR = 0.015  # room left above the top of a ball
QUICKEST = 0.35  # seconds: no ball in our tests comes back sooner, and it looks unhurried
BUSIEST = 0.9  # share of a joint's top speed, and of its motor's strength, the lift may use
# Where the tip goes from the end of the stroke: (up, back along the cue), in metres. Lowest first: it is quickest.
LIFTS = ((0.08, 0.0), (0.08, 0.1), (0.11, 0.05), (0.14, 0.0), (0.14, 0.15), (0.18, 0.05), (0.18, 0.25), (0.24, 0.1),
         (0.08, -0.1), (0.12, -0.2), (0.1, 0.2), (0.1, 0.3), (0.16, 0.35))


def lowest_over_the_cloth(body: RobotBody, angles: np.ndarray) -> float:
    """How high above the cloth the robot's lowest part over the playing area is (inf: nothing is over it)."""
    body.set_angles(angles)
    model, data, table = body.model, body.data, body.table
    lowest = np.inf
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g])
        if name == "world" or name.startswith("ball_"):
            continue
        radius, half, _ = model.geom_size[g]
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            radius, half = float(np.linalg.norm(model.geom_size[g])), 0.0
        along = data.geom_xmat[g].reshape(3, 3)[:, 2]
        points = data.geom_xpos[g] + np.linspace(-half, half, 9)[:, None] * along
        over = (np.abs(points[:, 0]) < table.length / 2) & (np.abs(points[:, 1]) < table.width / 2)
        if over.any():
            lowest = min(lowest, float(points[over, 2].min()) - radius - table.cloth_height)
    return lowest


def lift_clear(body: RobotBody, stance: Stance, start: np.ndarray, standing: np.ndarray, step: float) -> np.ndarray | None:
    """Joint angles every `step` seconds, from `start` (hands and cue down) to clear of the balls.

    Balls the body knows of (`set_balls`) are kept clear of on the way too.
    It takes QUICKEST seconds, or longer where the joints or motors need it.
    standing: the pose it walks in. Where the hands can't simply go up, it stands up part of the way.
    None if that doesn't work either.
    """
    d = body.description
    body.place(stance.base)
    body.set_angles(start)
    (tip, rotation), hand = body.point("cue_tip"), body.point("bridge")[0]
    axis = rotation[:, 0]
    high_enough = body.table.ball_diameter + CLEAR
    path = _straight_up(body, start, step)
    if path is not None:
        return path
    # Draw the cue back first, sliding through the bridge.
    drawn = body.solve(start, (*d.waist, *d.grip_arm, *d.bridge_arm), iterations=80,
                       grip=(tip - DRAW_BACK * axis, axis), bridge=hand)
    if drawn is not None:
        slide, path = _quickest(body, start, drawn, step), _straight_up(body, drawn, step)
        if path is not None and not _touches_a_ball(body, slide):
            return np.vstack((slide, path[1:]))
    for share in np.arange(0.1, 1.01, 0.1):
        end = start + share * (standing - start)
        if body.collision(end):
            break
        if lowest_over_the_cloth(body, end) >= high_enough:
            return _quickest(body, start, end, step)
    return None


def _straight_up(body: RobotBody, start: np.ndarray, step: float) -> np.ndarray | None:
    """The quickest of LIFTS that gets everything above the balls."""
    d = body.description
    body.set_angles(start)
    (tip, rotation), hand = body.point("cue_tip"), body.point("bridge")[0]
    axis = rotation[:, 0]
    high_enough = body.table.ball_diameter + CLEAR
    quickest = None
    for up, back in LIFTS:
        move = np.array([0.0, 0.0, up])
        end = body.solve(start, (*d.waist, *d.grip_arm, *d.bridge_arm), iterations=80,
                         grip=(tip + move - back * axis, axis), bridge=hand + move)
        if end is None or lowest_over_the_cloth(body, end) < high_enough or body.collision(end):
            continue
        path = _quickest(body, start, end, step)
        if _touches_a_ball(body, path):
            continue
        if quickest is None or len(path) < len(quickest):
            quickest = path
    return quickest


def _touches_a_ball(body: RobotBody, path: np.ndarray) -> bool:
    """Whether the robot, cue included, meets a ball along the way."""
    if not body.ball_count:
        return False
    for angles in path:
        body.collision(angles)
        for contact in body.data.contact[: body.data.ncon]:
            names = [mujoco.mj_id2name(body.model, mujoco.mjtObj.mjOBJ_BODY, body.model.geom_bodyid[g])
                     for g in (contact.geom1, contact.geom2)]
            if contact.dist < 0 and sum(n.startswith("ball_") for n in names) == 1 and "world" not in names:
                return True
    return False


def _quickest(body: RobotBody, start: np.ndarray, end: np.ndarray, step: float) -> np.ndarray:
    """Straight from start to end in joint angles, easing in and out, as fast as the motors manage."""
    seconds = max(QUICKEST, float(np.max(1.5 * np.abs(end - start) / (BUSIEST * body.speed_limit))))
    while True:
        u = np.linspace(0, 1, max(3, round(seconds / step) + 1))
        if seconds > 1.5 or _effort(body, start, end, seconds) <= BUSIEST:
            return start + (u * u * (3 - 2 * u))[:, None] * (end - start)
        seconds *= 1.1


def _effort(body: RobotBody, start: np.ndarray, end: np.ndarray, seconds: float) -> float:
    """The hardest-working motor along the way, as a share of its strength."""
    model, data = body.model, body.data
    most = 0.0
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        data.qpos[:] = start + v * v * (3 - 2 * v) * (end - start)
        data.qvel[:] = 6 * v * (1 - v) * (end - start) / seconds
        data.qacc[:] = (6 - 12 * v) * (end - start) / seconds**2
        torque = np.zeros(model.nv)
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)
        mujoco.mj_rne(model, data, 1, torque)
        most = max(most, float(np.max(np.abs(torque) / body.torque_limit)))
    data.qvel[:] = 0
    data.qacc[:] = 0
    return most
