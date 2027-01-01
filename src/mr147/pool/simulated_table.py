"""A fake pool table that acts as camera and cue arm, so the pool robot runs on a laptop.

  * Cue arm: plays each shot with random error, and can place a ball by hand
             (the cue ball with ball in hand, or the 8 if it drops on the break).
  * Camera:  reports every ball a little off, named the pool way ("1".."15", "white").

No referee: the robot plays alone and the run ends at the first miss or foul.
"""

import random
from collections.abc import Sequence

from mr147.interfaces.cue_arm import Shot
from mr147.interfaces.vision import Detection, DetectionFrame, ViewRequest
from mr147.physics import PhysicsSimulator
from mr147.pool.table import Position
from mr147.shot_planner.uncertainty import CueArmError
from mr147.table_memory.table_state import TableState


class SimulatedPoolTable:
    def __init__(
        self,
        starting_table: TableState,
        physics: PhysicsSimulator,
        *,
        cue_arm_error: CueArmError | None = CueArmError(),
        camera_error_m: float = 0.001,
        random_seed: int = 0,
        motion_fps: float | None = None,
        break_place_error_m: float = 0.0,
    ):
        self.true_table = starting_table
        self.physics = physics
        self.cue_arm_error = cue_arm_error
        self.camera_error_m = camera_error_m
        self.rng = random.Random(random_seed)
        # How far off the cue ball is put down for the break (1 sd). Its own dice, so the
        # rest of the rack's errors stay the same with and without it.
        self.break_place_error_m = break_place_error_m
        self._place_rng = random.Random(f"place {random_seed}")
        self.shots_played = 0
        self.last_result = None
        self.first_hits: list[tuple[str, str | None]] = []  # each shot: (lowest ball on the table, ball hit first)
        self.first_result = None  # the break's, so its legality can be reported afterwards
        # With motion_fps, each shot also keeps where every ball was, frame by frame (for replays).
        self.motion_fps = motion_fps
        self.last_motion: list[dict[str, Position]] = []
        self.last_shot_played: Shot | None = None

    # ---- VisionSystem ----------------------------------------------------------------

    def observe(self, in_play: Sequence[str] | None = None) -> DetectionFrame:
        return self._take_picture("main")

    def request_better_view(self, request: ViewRequest) -> DetectionFrame:
        return self._take_picture("closer look")

    # ---- CueArm, plus placing the cue ball ---------------------------------------------

    def place_ball(self, ball: str, position: Position) -> None:
        """Put a ball here by hand: the cue ball with ball in hand, or a ball that is respotted."""
        if ball == "white" and self.shots_played == 0 and self.break_place_error_m:
            position = tuple(v + self._place_rng.gauss(0, self.break_place_error_m) for v in position)
        self.true_table = self.true_table.with_ball_at(ball, position)

    def play(self, shot: Shot) -> None:
        if self.cue_arm_error is not None:
            shot = self.cue_arm_error.add_to(shot, self.rng)
        self.last_shot_played = shot
        if self.motion_fps:
            result, self.last_motion = self.physics.simulate_motion(self.true_table, shot, self.motion_fps)
        else:
            result = self.physics.simulate(self.true_table, shot)
        numbers = [int(b) for b in self.true_table.positions if b != self.physics.table.cue_ball]
        self.first_hits.append((str(min(numbers, default=0)), result.first_ball_hit))
        self.last_result = result
        self.first_result = self.first_result or result
        self.true_table = result.final_table
        self.shots_played += 1

    # ---- helpers ---------------------------------------------------------------------

    def _take_picture(self, camera_view: str) -> DetectionFrame:
        detections = []
        for name, (x, y) in self.true_table.positions.items():
            seen = (x + self.rng.gauss(0, self.camera_error_m), y + self.rng.gauss(0, self.camera_error_m))
            detections.append(Detection(name, *seen, confidence=0.95))
        return DetectionFrame(tuple(detections), timestamp=float(self.shots_played), camera_view=camera_view, game="pool")
