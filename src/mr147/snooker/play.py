"""Watch the robot play a snooker break on the simulated table.

    uv run python -m mr147.snooker.play --seed 0
    uv run python -m mr147.snooker.play --seed 0 --perfect-hardware
    uv run python -m mr147.snooker.play --seed 0 --aim-error-deg 0.02 --camera-error-mm 0.25

See the robot's eyes at work, and a picture of every planned shot:

    uv run python -m mr147.snooker.play --seed 0 --camera rendered --pictures outputs/break0
    uv run python -m mr147.snooker.play --seed 0 --camera models/snooker.pt --pictures outputs/break0

Clear the table with a perfect arm, from tables left by a break-off, 30 frames in a row
(the planner trusts its simulation; goes for 147, another colour only when the black has no
shot; prints one line per frame):

    uv run python -m mr147.snooker.play --perfect-hardware --layout after-break --seed 300 --frames 30
    uv run python -m mr147.snooker.play --perfect-hardware --any-colour ...   # just clear, any colour
    uv run python -m mr147.snooker.play --perfect-hardware --maximum ...      # strict 147: no black, no break

See every shot the planner considered, on one web page (no 3D needed):

    uv run python -m mr147.snooker.play --seed 0 --show-plans outputs/snooker-plans.html

--camera simple    (default) balls reported straight from the simulator, a few mm off
--camera rendered  the robot's head camera renders the table, a perfect detector finds the
                   boxes, and the vision code works out where the balls are
--camera FILE.pt   the same, but your trained YOLO model finds the boxes
"""

import argparse
import logging
import random
import time
from pathlib import Path

from mr147.physics import PhysicsSimulator
from mr147.snooker.robot import NeedsHumanHelp, SnookerRobot
from mr147.shot_planner import CueArmError, PlannerSettings, ShotPlanner, Uncertainty
from mr147.snooker.layouts import after_break_off, open_table
from mr147.snooker.simulated_table import SimulatedTable


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="which random layout to play")
    parser.add_argument("--reds", type=int, default=15)
    parser.add_argument("--aim-error-deg", type=float, default=0.08, help="cue arm aim error (1 sd)")
    parser.add_argument("--speed-error-pct", type=float, default=3.0, help="cue arm speed error (1 sd)")
    parser.add_argument("--camera-error-mm", type=float, default=1.0, help="ball position error (1 sd)")
    parser.add_argument("--camera-miss-chance", type=float, default=0.0, help="chance a ball goes unseen")
    parser.add_argument("--perfect-hardware", action="store_true", help="no arm or camera error at all")
    parser.add_argument("--trust-simulation", action=argparse.BooleanOptionalAction, default=True,
                        help="with --perfect-hardware: the planner knows its shots come true exactly (skips the "
                             "stress test, looks two ahead from many shots, grades positions with today's arm "
                             "error). --no-trust-simulation: plan as if the error were zero (the old way)")
    parser.add_argument("--layout", choices=("open", "after-break"), default="open",
                        help="open: reds spread out; after-break: a racked table after a random break-off")
    parser.add_argument("--maximum", action="store_true",
                        help="the strict 147: black after every red, and the break ends if there is no black")
    parser.add_argument("--any-colour", action="store_true",
                        help="just clear the table: take whichever colour after a red gives the best position. "
                             "Default: go for 147 (black after every red), another colour only when the black "
                             "has no shot")
    parser.add_argument("--no-combinations", action="store_true", help="don't plan red-onto-red combinations")
    parser.add_argument("--frames", type=int, default=1, help="play this many layouts (seed, seed+1, ...)")
    parser.add_argument("--quick", action="store_true", help="smaller search: faster but weaker")
    parser.add_argument("--max-shots", type=int, default=60)
    parser.add_argument("--camera", default="simple", help="simple, rendered, or a YOLO model file (.pt)")
    parser.add_argument("--pictures", type=Path, help="save a picture of every planned shot here")
    parser.add_argument("--show-plans", type=Path, help="write a web page of every shot considered (.html)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.frames == 1 else logging.WARNING, format="%(message)s")

    todays_arm = CueArmError(direction_deg=0.03, speed_fraction=0.02, tip_offset=0.01)
    trust = args.perfect_hardware and args.trust_simulation
    if args.perfect_hardware:
        cue_arm_error, camera_error_m = None, 0.0
    else:
        cue_arm_error = CueArmError(direction_deg=args.aim_error_deg, speed_fraction=args.speed_error_pct / 100)
        camera_error_m = args.camera_error_mm / 1000
    # The planner is told how precise the hardware really is (with a perfect arm it trusts,
    # today's arm error is only used to grade positions).
    if trust:
        uncertainty = Uncertainty(cue_arm=todays_arm, camera_error_m=0.0005)
    else:
        uncertainty = Uncertainty(cue_arm=cue_arm_error or CueArmError(0, 0, 0), camera_error_m=camera_error_m)

    physics = PhysicsSimulator()
    cleared = 0
    for seed in range(args.seed, args.seed + args.frames):
        settings = PlannerSettings(uncertainty=uncertainty, random_seed=seed, trust_simulation=trust)
        if args.no_combinations:
            settings.combinations_to_try = 0
        if args.quick:
            settings.pot_options_to_try = 3
            settings.speeds = (1.0, 2.0)
            settings.heights = (-0.4, 0.0, 0.4)
            settings.stress_test_replays = 8
            settings.trust_two_ahead_finalists = 8
        cleared += play_frame(args, seed, physics, settings, cue_arm_error, camera_error_m)
    if args.frames > 1:
        print(f"\ncleared {cleared}/{args.frames}")


def play_frame(args, seed: int, physics: PhysicsSimulator, settings: PlannerSettings, cue_arm_error,
               camera_error_m: float) -> bool:
    rng = random.Random(seed)
    start = open_table(rng, args.reds) if args.layout == "open" else after_break_off(rng, physics)
    table = SimulatedTable(
        start,
        physics,
        cue_arm_error=cue_arm_error,
        camera_error_m=camera_error_m,
        chance_camera_misses_a_ball=args.camera_miss_chance,
        random_seed=seed,
    )
    vision = table
    renderer = None
    if args.camera != "simple" or args.pictures:
        from mr147.vision.scene import Renderer

        renderer = Renderer(1280, 720, seed=seed)
    if args.camera != "simple":
        vision = robot_eyes(args.camera, renderer, table, seed)

    on_plan = None
    if args.pictures:
        import cv2

        from mr147.vision.draw_plan import draw_plan

        args.pictures.mkdir(parents=True, exist_ok=True)

        def on_plan(table_before, plan):
            n = len(list(args.pictures.glob("shot*.jpg"))) + 1
            picture = draw_plan(renderer, table_before, plan, physics.pockets)
            cv2.imwrite(str(args.pictures / f"shot{n:02d}.jpg"), picture[..., ::-1])

    planner, cue_arm, recorder = ShotPlanner(physics, settings), table, None
    if args.show_plans:
        from mr147.shot_planner.plan_viewer import PlanRecorder

        recorder = PlanRecorder(physics, f"Snooker, layout {seed}")
        planner, cue_arm = recorder.watch_planner(planner), recorder.watch_cue_arm(table)
    robot = SnookerRobot(vision=vision, cue_arm=cue_arm, planner=planner, on_plan=on_plan,
                         clearance=not args.maximum, go_for_147=not args.any_colour)

    started = time.time()
    reds = len(start.ball_ids("red"))
    try:
        try:
            score = robot.play_break(args.max_shots)
        except NeedsHumanHelp as problem:  # e.g. the cue ball went in-off
            score, robot.last_note = robot.rules.score, f"needs help: {problem}"
            robot.rules.phase = robot.rules.phase.FAILED
        balls_left = len(table.true_table.positions) - 1
        won = robot.rules.phase.name == "FINISHED"
        why = "" if won else (robot.last_note or robot.rules.why_failed or f"stopped after {args.max_shots} shots")
        print(f"frame {seed}: {'CLEARED' if won else 'not cleared'}  break {score}  "
              f"{robot.memory.shots_played} shots  {reds} reds at start  {balls_left} balls left  "
              f"{time.time() - started:.0f}s  {why}", flush=True)
        return won
    finally:
        if recorder is not None:
            print(f"shot plans: {recorder.write(args.show_plans)}")


def robot_eyes(camera: str, renderer, table: SimulatedTable, seed: int):
    """The real vision chain, looking at the simulated table through a rendered camera."""
    from mr147.vision.camera_vision import CameraVision
    from mr147.vision.scene import CameraPose
    from mr147.vision.sim_camera import PerfectDetector, SimCamera

    start = CameraPose((-2.3, -1.4, 0.75), (0.0, 0.0, 0.0), 65.0)  # standing at a baulk corner
    sim_camera = SimCamera(renderer, lambda: table.true_table, start, seed=seed)
    if camera == "rendered":
        detector = PerfectDetector(sim_camera, seed=seed)
    else:
        from mr147.vision.detector import YoloDetector

        detector = YoloDetector(camera)
    return CameraVision(sim_camera, detector)


if __name__ == "__main__":
    main()
