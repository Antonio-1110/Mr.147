"""RobotCueArm: the CueArm the game robots already know, played by a robot body."""

from collections.abc import Callable
from dataclasses import dataclass

from mr147.interfaces.cue_arm import CueArm, Shot
from mr147.robot_body.body import RobotBody, Stance
from mr147.robot_body.cue_pose import CuePose, cue_pose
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
    table_now says where the balls are (from vision, or the simulated table).
    """

    def __init__(self, body: RobotBody, table_now: Callable[[], TableState], strike: CueArm):
        self.body = body
        self.table_now = table_now
        self.strike = strike
        self.last_stroke: StrokeResult | None = None
        self.last_reach: Reach | None = None

    def can_play(self, shot: Shot) -> Reach:
        pose = cue_pose(shot, self.table_now(), self.body.table)
        if pose is None:
            return Reach(False, "the rail or another ball is in the cue's way")
        stance, reason = self.body.find_stance(pose)
        if stance is None:
            return Reach(False, reason, pose)
        use = speed_use(self.body, *joint_path(self.body, stance, pose, pose.shot.speed))
        if use > 1:
            return Reach(False, f"a joint would have to turn {use:.1f} times faster than it can", pose, stance)
        return Reach(True, reason, pose, stance)

    def play(self, shot: Shot) -> None:
        reach = self.can_play(shot)
        if not reach.ok:
            raise CannotPlayShot(reach.reason)
        self.last_reach = reach
        self.last_stroke = swing(self.body, reach.stance, reach.pose)
        if self.last_stroke.peak_torque_use > 1:
            raise CannotPlayShot("the motors aren't strong enough for this stroke")
        if self.last_stroke.played is None:
            raise CannotPlayShot("the cue tip never reached the ball")
        self.strike.play(self.last_stroke.played)
