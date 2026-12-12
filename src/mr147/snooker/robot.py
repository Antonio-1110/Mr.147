"""SnookerRobot: look -> plan -> shoot -> check, until 147 or a miss.

This file only connects the parts. Every decision belongs to one of them:

    VisionSystem   (interfaces)    what is on the table
    TableMemory    (table_memory)  whether to believe it, and what has been potted
    PerfectBreak   (snooker.rules)       which ball is on, and which comes next
    ShotPlanner    (shot_planner)  which shot to play, and where the cue ball should stop
    CueArm         (interfaces)    playing it
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace

from mr147.interfaces.cue_arm import CueArm
from mr147.interfaces.vision import DetectionFrame, VisionSystem
from mr147.snooker.rules import PerfectBreak
from mr147.shot_planner import PlannedShot, ShotPlanner
from mr147.snooker.balls import CUE_BALL, Colour, colour_of
from mr147.snooker.shot_goal import break_goal
from mr147.table_memory import FrameCheck, TableMemory, TableState

log = logging.getLogger(__name__)

# A function that checks a frame: (frame, trust_camera) -> verdict.
FrameChecker = Callable[[DetectionFrame, bool], FrameCheck]


class NeedsHumanHelp(RuntimeError):
    """Vision can't produce a believable table, even after looking again."""


@dataclass
class ShotReport:
    plan: PlannedShot | None  # None if no shot was played
    check: FrameCheck | None  # what the table memory made of the frame afterwards
    score: int
    note: str = ""


class SnookerRobot:
    def __init__(
        self,
        vision: VisionSystem,
        cue_arm: CueArm,
        planner: ShotPlanner,
        better_views_before_giving_up: int = 3,
        on_plan: Callable[[TableState, PlannedShot], None] | None = None,
        clearance: bool = False,
        go_for_147: bool = False,
    ):
        self.vision = vision
        self.cue_arm = cue_arm
        self.planner = planner
        self.better_views_before_giving_up = better_views_before_giving_up
        self.on_plan = on_plan  # e.g. save a picture of each planned shot
        self.memory = TableMemory()
        self.rules: PerfectBreak | None = None
        # False: the strict 147 (black after every red). True: a normal clearance (any colour
        # after a red, several reds in one shot are fine): clear the table, whatever the score.
        self.clearance = clearance
        # With clearance: play every shot as the strict 147 would (one red, then the black),
        # and only when that has no shot at all fall back to anything legal that keeps the
        # break going (another colour, two reds at once).
        self.go_for_147 = go_for_147
        self.last_note = ""  # why the break ended

    def play_break(self, max_shots: int = 40) -> int:
        """Play until the break is over. Returns the score."""
        self.look_at_table()
        for _ in range(max_shots):
            report = self.play_one_shot()
            self.last_note = report.note
            if self.rules.is_over or report.plan is None:
                log.info("break over: %d (%s)", report.score, report.note or self.rules.phase.name)
                break
        return self.rules.score

    def look_at_table(self) -> None:
        """First look at the table before the break starts."""

        def check(frame: DetectionFrame, trust_camera: bool) -> FrameCheck:
            return self.memory.first_look(frame, trust_camera=trust_camera)

        result = self._look_until_believable(check)
        reds = result.table.count_by_colour()[Colour.RED]
        self.rules = PerfectBreak.starting_with(reds, clearance=self.clearance)
        log.info("%d reds on the table, best possible break %d", reds, self.rules.best_possible_score())

    def play_one_shot(self) -> ShotReport:
        assert self.rules is not None, "call look_at_table() first"
        ball_on = self.rules.ball_on()
        if ball_on is None:
            return ShotReport(None, None, self.rules.score, self.rules.why_failed or "break finished")

        # Plan.
        respotted = self.rules.colours_respotted_if_potted()
        plan = None
        if self.go_for_147 and self.rules.any_colour:
            strict = replace(self.rules, any_colour=False, several_reds=False)
            plan = self.planner.plan_for(self.memory.table, break_goal(strict, self.memory.table))
            if plan is None or not _leaves_a_shot(plan):
                # The 147 shot is impossible, or leaves nothing to pot next: see whether
                # another colour keeps the break going, and take it if it does.
                anything = self.planner.plan_for(self.memory.table, break_goal(self.rules, self.memory.table))
                if anything is not None and (plan is None or _leaves_a_shot(anything)):
                    log.info("no shot that keeps the 147 alive and the break going: playing for the clearance")
                    plan = anything
        if plan is None:
            plan = self.planner.plan_for(self.memory.table, break_goal(self.rules, self.memory.table))
        if plan is None:
            wanted = " or ".join(str(c) for c in self.rules.balls_on())
            return ShotReport(None, None, self.rules.score, f"no way to pot the {wanted}")
        ball_on = colour_of(plan.potted_ball)
        log.info(
            "shot %d: %s into pocket %d  chance %.0f%%  position %.2f  cue ball stops at (%.2f, %.2f)",
            self.memory.shots_played + 1,
            plan.target,
            plan.pocket,
            100 * plan.chance_of_potting,
            plan.position_quality,
            *plan.cue_ball_stops_at,
        )

        if self.on_plan is not None:
            self.on_plan(self.memory.table, plan)

        # Shoot.
        self.cue_arm.play(plan.shot)

        # Check what happened.
        def check(frame: DetectionFrame, trust_camera: bool) -> FrameCheck:
            return self.memory.after_shot(
                frame, planned_pots=[ball_on], respotted_colours=respotted, trust_camera=trust_camera
            )

        result = self._look_until_believable(check)
        nominated = colour_of(plan.target) if ball_on != Colour.RED else None
        self.rules.record_shot(result.potted, nominated)
        return ShotReport(plan, result, self.rules.score, self.rules.why_failed or "")

    def _look_until_believable(self, check: FrameChecker) -> FrameCheck:
        """Ask vision for better views until the table memory accepts a frame.

        If it still disagrees after a few tries, believe the camera: most likely
        the shot simply didn't do what the plan said.
        """
        frame = self.vision.observe(in_play=self.memory.in_play())
        for attempt in range(1, self.better_views_before_giving_up + 1):
            result = check(frame, False)
            if result.accepted:
                return result
            log.info("frame rejected (%d): %s", attempt, "; ".join(result.view_request.reasons))
            frame = self.vision.request_better_view(result.view_request)

        result = check(frame, True)
        if CUE_BALL.value not in result.table.positions:
            raise NeedsHumanHelp("can't find the cue ball")
        return result


def _leaves_a_shot(plan: PlannedShot) -> bool:
    """Does the plan leave the cue ball where the next ball can be potted (or end the frame)?"""
    return plan.position_quality > 0 or (plan.two_ahead or 0) > 0
