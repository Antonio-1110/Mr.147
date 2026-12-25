"""Plan one snooker shot and have the simulated two-armed robot play it.

    uv run --extra robot python -m mr147.robot_body.play_one_shot
    uv run --extra robot python -m mr147.robot_body.play_one_shot --pictures out/

The steps: the planner picks a shot; the body layer finds where the cue must be and where
the robot can stand; MuJoCo swings the arm; the billiards simulator rolls the balls with
what the cue tip really did (not with what was asked for).
"""

import argparse
import logging
import math
from pathlib import Path

import mujoco
import numpy as np

from mr147.physics import PhysicsSimulator
from mr147.robot_body.body import RobotBody
from mr147.robot_body.cue_arm import RobotCueArm
from mr147.robot_body.cue_pose import ball_centre
from mr147.robot_body.stroke import aim_error_deg
from mr147.shot_planner import CueArmError, PlannerSettings, ShotPlanner, Uncertainty
from mr147.snooker.balls import Colour
from mr147.snooker.simulated_table import SimulatedTable
from mr147.table_memory.table_state import TableState

# The cue ball near the baulk end, where a robot standing on the floor can reach it.
LAYOUT = TableState({"white": (-1.45, -0.35), "red_01": (-1.55, 0.45), "black": (1.46, 0.0)})


def plan_shot(physics: PhysicsSimulator, table: TableState):
    # A perfect arm and camera: the point here is what the robot adds, not the planner's safety margin.
    settings = PlannerSettings(uncertainty=Uncertainty(cue_arm=CueArmError(0, 0, 0), camera_error_m=0.0),
                               stress_test_replays=1, confirm_replays=1)
    return ShotPlanner(physics, settings).plan(table, Colour.RED, Colour.BLACK)


def save_pictures(body: RobotBody, stroke, pose, table: TableState, folder: Path) -> None:
    """Three views of the robot taking aim, and one of the backswing."""
    model, data = body.model, body.data
    renderer = mujoco.Renderer(model, height=480, width=640)
    aim = pose.shot.direction_deg
    colours = {"white": [1, 1, 1, 1], "black": [0.05, 0.05, 0.05, 1], "red": [0.8, 0.05, 0.05, 1]}
    moments = {"address": 0.1, "backswing": 0.9, "follow_through": float(stroke.times[-1])}
    folder.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    for moment, when in moments.items():
        data.qpos[:] = stroke.angles[np.searchsorted(stroke.times, when, side="right") - 1]
        mujoco.mj_forward(model, data)
        for view, (azimuth, elevation, distance) in {"side": (aim + 90, -10, 2.6), "front": (aim + 160, -25, 3.0),
                                                     "above": (aim, -89, 3.2)}.items():
            if moment != "address" and view != "side":
                continue
            camera = mujoco.MjvCamera()
            camera.lookat[:] = [pose.ball_centre[0] - 0.4 * pose.axis[0], pose.ball_centre[1] - 0.4 * pose.axis[1], 1.0]
            camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
            renderer.update_scene(data, camera)
            scene = renderer.scene
            for ball_id, position in table.positions.items():
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, [body.table.ball_diameter / 2, 0, 0],
                                    ball_centre(position, body.table), np.eye(3).ravel(),
                                    np.array(colours[ball_id.split("_")[0]], dtype=np.float32))
                scene.ngeom += 1
            Image.fromarray(renderer.render()).save(folder / f"{moment}_{view}.png")
    renderer.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pictures", type=Path, help="save pictures of the robot playing into this folder")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    physics = PhysicsSimulator()
    plan = plan_shot(physics, LAYOUT)
    if plan is None:
        raise SystemExit("the planner found no shot")
    print(f"planned: pot {plan.target} in pocket {plan.pocket}, {plan.shot.speed} m/s, "
          f"direction {plan.shot.direction_deg:.3f} deg")

    simulated = SimulatedTable(LAYOUT, physics, cue_arm_error=None, camera_error_m=0.0)
    body = RobotBody(physics.table)
    arm = RobotCueArm(body, lambda: simulated.true_table, simulated)
    arm.play(plan.shot)

    reach, stroke, result = arm.last_reach, arm.last_stroke, simulated.last_result
    asked, played = reach.pose.shot, stroke.played
    x, y, heading = reach.stance.base
    print(f"robot stands at ({x:.2f}, {y:.2f}) facing {heading % 360:.0f} deg; camera sees the cue ball: "
          f"{'yes' if reach.stance.sees_cue_ball else 'no'}")
    print(f"cue raised to {asked.elevation_deg:.1f} deg to clear the rail (planned {plan.shot.elevation_deg:.1f})")
    print(f"aim error {aim_error_deg(asked, played):+.3f} deg, speed {played.speed:.3f} of {asked.speed:.3f} m/s, "
          f"tip off centre by {played.side - asked.side:+.3f} sideways, {played.height - asked.height:+.3f} up (ball radii)")
    print(f"fastest joint {stroke.peak_speed_use:.0%} of its limit, hardest motor {stroke.peak_torque_use:.0%}; "
          f"bridge point within {stroke.cue_off_bridge_m * 1000:.2f} mm of the cue")
    stop = result.final_table.positions.get("white")
    miss = f"{math.dist(stop, plan.cue_ball_stops_at) * 100:.1f} cm from plan" if stop else "potted (scratch)"
    print(f"result: potted {list(result.potted_ball_ids) or 'nothing'}; cue ball {miss}")
    if args.pictures:
        save_pictures(body, stroke, reach.pose, LAYOUT, args.pictures)
        print(f"pictures in {args.pictures}")


if __name__ == "__main__":
    main()
