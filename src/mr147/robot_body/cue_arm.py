"""RobotCueArm: the CueArm the game robots already know, played by a robot body."""

from collections.abc import Callable
from dataclasses import dataclass, replace

from mr147.interfaces.cue_arm import CueArm, Shot
from mr147.robot_body.body import RobotBody, Stance
from mr147.robot_body.cue_pose import MAX_ELEVATION_DEG, CuePose, ball_centre, cue_pose
from mr147.robot_body.stroke import StrokeResult, aim_error_deg, joint_path, speed_use, swing
from mr147.table_memory.table_state import TableState


HOPELESS = 1.5  # a joint this much too slow in one stance won't be fast enough in another
PRACTICE_SWINGS = 2
GOOD_AIM_DEG = 0.005
STEEPEST_DEG = 40.0  # how far it will raise the cue when only showing the swing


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

    Before a shot it takes practice swings: if the tip strays a little from the line, which it
    does the same way every time, it aims off by that much.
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

    def can_play(self, shot: Shot, in_principle: bool = False) -> Reach:
        """in_principle: only ask if it can stand and move that way, not if its motors are fast
        enough or if a raised cue would curve the shot (for drawing the swing)."""
        table_state = self.table_now()
        pose = cue_pose(shot, table_state, self.body.table, STEEPEST_DEG if in_principle else MAX_ELEVATION_DEG)
        if pose is None:
            return Reach(False, "the rail or another ball is in the cue's way")
        if not in_principle and shot.side and pose.shot.elevation_deg > shot.elevation_deg:
            # A raised cue with side spin curves the cue ball, and nothing re-aims for that yet.
            return Reach(False, "a side spin shot would need the cue raised, which changes where it goes", pose)

        def fast_enough(stance: Stance) -> str | None:
            use = speed_use(self.body, joint_path(stance, pose.shot.speed)[1])
            reason = f"a joint would have to turn {use:.1f} times faster than it can"
            if use > HOPELESS:
                raise CannotPlayShot(reason)
            return None if use <= 1 else reason

        try:
            stance, reason = self.body.find_stance(pose, table_state, None if in_principle else fast_enough)
        except CannotPlayShot as why:
            stance, reason = None, str(why)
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
        self._practise(shot, reach, true_ball)
        if self.last_stroke.peak_torque_use > 1:
            raise CannotPlayShot("the motors aren't strong enough for this stroke")
        if self.last_stroke.played is None:
            raise CannotPlayShot("the cue tip never reached the ball")
        self.strike.play(self.last_stroke.played)

    def _practise(self, shot: Shot, reach: Reach, true_ball) -> None:
        """Swing again from the same spot, aimed off by the last swing's error, and keep the better one."""
        aim_off = 0.0
        for _ in range(PRACTICE_SWINGS):
            best = self.last_stroke
            if best.played is None or abs(aim_error_deg(reach.pose.shot, best.played)) <= GOOD_AIM_DEG:
                return
            aim_off -= aim_error_deg(reach.pose.shot, best.played)
            table_state = self.table_now()
            pose = cue_pose(replace(shot, direction_deg=shot.direction_deg + aim_off), table_state, self.body.table)
            stance = pose and self.body.find_stance(pose, table_state, bases=[reach.stance.base])[0]
            if not stance:
                return
            again = swing(self.body, stance, pose, true_ball, self.joint_friction)
            if again.played is None or again.peak_speed_use > 1 or again.peak_torque_use > 1 or (
                    abs(aim_error_deg(reach.pose.shot, again.played)) >= abs(aim_error_deg(reach.pose.shot, best.played))):
                return
            self.last_stroke = again
