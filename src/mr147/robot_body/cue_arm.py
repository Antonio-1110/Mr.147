"""RobotCueArm: the CueArm the game robots already know, played by a robot body."""

from collections.abc import Callable
from dataclasses import dataclass

from mr147.interfaces.cue_arm import CueArm, Shot
from mr147.robot_body.body import RobotBody, Stance
from mr147.robot_body.cue_pose import CuePose, ball_centre, cue_pose
from mr147.robot_body.stroke import StrokeResult, joint_path, speed_use, swing
from mr147.table_memory.table_state import TableState


class CannotPlayShot(Exception):
    pass


@dataclass(frozen=True)
class Reach:
    """The answer to "can you play this shot?"."""

    ok: bool
    reason: str
    pose: CuePose | None = None  # includes the elevation the cue really needs
    stance: Stance | None = None


class RobotCueArm:
    """Plays each shot with the robot, then hands what the cue tip actually did to `strike`.

    In simulation `strike` is the simulated table, which rolls the balls.
    table_now says where the robot believes the balls are (from vision or memory).

    Unlike the simulated table's own arm, this one can refuse: play() raises CannotPlayShot.
    The game robots don't handle that yet, so ask can_play() first.
    """

    def __init__(self, body: RobotBody, table_now: Callable[[], TableState], strike: CueArm,
                 true_table: Callable[[], TableState] | None = None, joint_friction: float = 0.0):
        self.body = body
        self.table_now = table_now
        self.strike = strike
        self.true_table = true_table  # simulation only: where the balls really are
        self.joint_friction = joint_friction
        self.last_stroke: StrokeResult | None = None
        self.last_reach: Reach | None = None

    def can_play(self, shot: Shot) -> Reach:
        table_state = self.table_now()
        pose = cue_pose(shot, table_state, self.body.table)
        if pose is None:
            return Reach(False, "the rail or another ball is in the cue's way")
        if shot.side and pose.shot.elevation_deg > shot.elevation_deg:
            # A raised cue with side spin curves the cue ball, and nothing re-aims for that yet.
            return Reach(False, "a side spin shot would need the cue raised, which changes where it goes", pose)

        def fast_enough(stance: Stance) -> str | None:
            use = speed_use(self.body, joint_path(stance, pose.shot.speed)[1])
            return None if use <= 1 else f"a joint would have to turn {use:.1f} times faster than it can"

        stance, reason = self.body.find_stance(pose, table_state, fast_enough)
        return Reach(stance is not None, reason, pose, stance)

    def play(self, shot: Shot) -> None:
        reach = self.can_play(shot)
        if not reach.ok:
            raise CannotPlayShot(reach.reason)
        self.last_reach = reach
        true_ball = None
        if self.true_table is not None:
            true_ball = ball_centre(self.true_table().positions[self.body.table.cue_ball], self.body.table)
        self.last_stroke = swing(self.body, reach.stance, reach.pose, true_ball, self.joint_friction)
        if self.last_stroke.peak_torque_use > 1:
            raise CannotPlayShot("the motors aren't strong enough for this stroke")
        if self.last_stroke.played is None:
            raise CannotPlayShot("the cue tip never reached the ball")
        self.strike.play(self.last_stroke.played)
