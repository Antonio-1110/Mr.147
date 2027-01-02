"""PoolRobot: break, then run out the rack. Look -> plan -> shoot -> check, like the snooker robot.

It plays alone, to show good technique and clear the table: the run is over as
soon as a shot misses or fouls.

    BreakPlanner   (break_shot)     where to put the cue ball and how to break
    TableMemory    (table_memory)   whether to believe vision, what has been potted
    NineBallGame / TenBallGame / EightBallGame    which ball may be hit, who has won
    ShotPlanner    (shot_planner)   the shot, with the game's own ShotGoal
    place_and_plan (ball_in_hand)   where to put the cue ball when we have ball in hand

The camera can't see which ball the cue ball hit first or whether a ball touched
a cushion, so the rules are told what the plan intended for those (the ball we
aimed at, and for the 8 and in 10-ball the pocket we aimed at). What went down is what vision saw.
"""

import logging
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol

from mr147.interfaces.cue_arm import CueArm
from mr147.interfaces.vision import DetectionFrame, ViewRequest, VisionSystem
from mr147.pool.ball_in_hand import place_and_plan
from mr147.pool.balls import CUE_BALL, EIGHT_BALL, ball_id, describe, number_of
from mr147.pool.break_shot import GAMES, BreakPlanner
from mr147.pool.eight_ball import EightBallGame
from mr147.pool.nine_ball import NineBallGame
from mr147.pool.shot import ShotOutcome
from mr147.pool.shot_goals import eight_ball_goal, eight_ball_goals_by_group, nine_ball_goal, ten_ball_goal
from mr147.pool.table import Position, distance, free_head_spot, respot_position
from mr147.pool.ten_ball import TenBallGame
from mr147.shot_planner import ShotPlanner
from mr147.table_memory import NINE_BALL_BALLS, POOL_BALLS, TEN_BALL_BALLS, FrameCheck, TableMemory

log = logging.getLogger(__name__)


class PlacesBalls(Protocol):
    def place_ball(self, ball: str, position: Position) -> None:
        """Put a ball here by hand: the cue ball with ball in hand, or the 8 if it drops on the break."""
        ...


@dataclass
class RunReport:
    balls_potted: int
    shots: int
    won: bool  # potted the 9 / the 10 / the 8 legally
    note: str
    break_result: str = ""  # "potted", "dry" (nothing dropped) or "scratch"
    balls_on_break: int = 0
    # Each shot after the break as "ball->pocket number" (the shot the robot chose to play),
    # "push" for a push out. Lets a display check whether two racks were cleared the same way.
    shot_list: list[str] = field(default_factory=list)


class PoolRobot:
    def __init__(
        self,
        vision: VisionSystem,
        cue_arm: CueArm,
        hand: PlacesBalls,
        planner: ShotPlanner,
        game: str = "nine",  # "nine", "ten", "eight" or "chinese"
        break_planner: BreakPlanner | None = None,
        better_views_before_giving_up: int = 3,
        line_up: bool = False,
        keep_going_after_break: bool = False,
        push_out_if_better_by: float | None = 0.1,
        in_order: bool = False,
        re_aim_break: bool = False,
        push_out: bool = True,
    ):
        self.vision = vision
        self.cue_arm = cue_arm
        self.hand = hand
        self.planner = planner
        self.game_kind = game
        self.break_planner = break_planner or BreakPlanner(
            planner.physics, game, cue_arm=planner.settings.uncertainty.cue_arm
        )
        self.better_views_before_giving_up = better_views_before_giving_up
        # Like a player getting down on the shot: keep looking on the way down, then correct the
        # aim for the better positions. (Eyes that can't do that walk up for a closer look and
        # plan again.) Worth it with a real camera; pointless with the simple one.
        self.line_up = line_up
        # To measure the run-out on its own: whatever the break does (nothing drops, or the cue
        # ball goes in), the robot carries on from where the balls lie. After a scratch it puts
        # the cue ball behind the head string, like ball in hand in the kitchen.
        self.keep_going_after_break = keep_going_after_break
        # Right after the break, push out instead of playing a pot when the push out leaves
        # this much better odds of potting the ball on and then the ball after (the planner's
        # quick two-ahead estimate, for both). None: only push out when there is no pot at all.
        self.push_out_if_better_by = push_out_if_better_by
        # False: never push out, always play a shot. The goal is to clear racks this way.
        self.push_out = push_out
        # 9-ball and 10-ball: run every ball in order (only the ball on may drop; the 9 or 10 last).
        self.in_order = in_order
        # After placing the cue ball for the break, look where it really lies and aim from there.
        self.re_aim_break = re_aim_break
        self._hand_in_kitchen = False
        self.looks_for_vanished = 2  # extra looks after the break for balls that seem to be gone
        self.memory = TableMemory(balls={"nine": NINE_BALL_BALLS, "ten": TEN_BALL_BALLS}.get(game, POOL_BALLS))
        self.game = GAMES[game][0]()
        self.balls_potted = 0
        self.shots = 0
        self.shot_list: list[str] = []

    def run_rack(self, max_shots: int = 30, rng: random.Random | None = None) -> RunReport:
        """Break and try to clear the table. Returns how it went."""
        rng = rng or random.Random(0)
        self._look(first=True, racked=True)

        plan = self.break_planner.plan(rng)
        log.info(
            "break from (%.2f, %.2f) at %.1f m/s: keeps the table %.0f%%, then leaves a shot %.0f%%",
            *plan.cue_ball, plan.shot.speed, 100 * plan.keeps_table, 100 * plan.leaves_a_shot,
        )
        self.hand.place_ball("white", plan.cue_ball)
        if self.re_aim_break:
            plan = self._re_aim(plan)
        self.cue_arm.play(plan.shot)
        note = self._after_shot(first_ball_hit=None, aimed_pocket=None, is_break=True)
        scratched = "white" not in self.memory.table.positions
        break_result = "scratch" if scratched else ("potted" if self.balls_potted else "dry")
        balls_on_break = self.balls_potted
        if note is not None and self.keep_going_after_break and not self.game.is_over:
            log.info("break: %s; carrying on anyway (break left out of the run)", note)
            self._carry_on_after_break(scratched)
            note = None

        return self._run_out(note, max_shots, break_result, balls_on_break)

    def run_from(self, scratched: bool = False, max_shots: int = 30) -> RunReport:
        """Clear a table as a break left it (the robot has not seen the break itself).

        scratched: the cue ball is in hand behind the head string.
        """
        self._look(first=True)
        self.game.on_table = {number_of(str(b)) for b in self.memory.table.positions if b != "white"}
        self.game.is_break = False
        self._carry_on_after_break(scratched)
        return self._run_out(None, max_shots)

    def _run_out(self, note: str | None, max_shots: int, break_result: str = "", balls_on_break: int = 0) -> RunReport:
        while note is None and self.shots < max_shots:
            note = self._play_one_shot()
        report = RunReport(self.balls_potted, self.shots, self.game.winner == 0, note or "shot limit",
                           break_result, balls_on_break, list(self.shot_list))
        log.info("run over: %d balls in %d shots (%s)", report.balls_potted, report.shots, report.note)
        return report

    def _re_aim(self, plan):
        """The planned break, aimed again at the head ball from where the cue ball is seen to lie."""
        head_ball = self.break_planner.head_ball

        def seen(frame: DetectionFrame, name: str, expected: Position) -> Position:
            near = [d.position for d in frame.detections if str(d.colour) == name and distance(d.position, expected) < 0.03]
            return min(near, key=lambda p: distance(p, expected), default=expected)

        # A whole new look: the cue ball was moved by hand since the last one, and the pictures
        # while getting down only sharpen balls that are already known to be there.
        frame = self.vision.observe(in_play=self.memory.in_play())
        look_down = getattr(self.vision, "look_while_getting_down", None)
        if look_down is not None:
            frame = look_down(seen(frame, "white", plan.cue_ball), plan.shot.direction_deg)
        return self.break_planner.aim_again(plan, seen(frame, "white", plan.cue_ball), seen(frame, "1", head_ball))

    def _carry_on_after_break(self, scratched: bool) -> None:
        """Forget the break's foul or miss: the robot plays on, and may push out as after a legal break."""
        game = self.game
        game.shooter, game.last_foul, game.ball_in_hand = 0, None, False
        if isinstance(game, NineBallGame):  # 8-ball counts no fouls and has no push out
            game.fouls_in_a_row[0] = 0
            game.push_out_available = True
        self._hand_in_kitchen = scratched

    # ---- one shot ----------------------------------------------------------------------

    def _goal(self):
        if isinstance(self.game, TenBallGame):
            return ten_ball_goal(self.game, in_order=self.in_order)
        if isinstance(self.game, NineBallGame):
            return nine_ball_goal(self.game, in_order=self.in_order)
        return eight_ball_goal(self.game)

    def _choosing_group(self) -> bool:
        """8-ball, open table, perfect arm: worth playing both groups out before taking one."""
        return (isinstance(self.game, EightBallGame) and self.game.table_is_open
                and self.planner.settings.trust_simulation)

    def _place_and_plan(self, table, goal, behind_head_string: bool = False):
        goals = eight_ball_goals_by_group(self.game) if self._choosing_group() else [goal]
        placed = [(g, place_and_plan(table, g, self.planner, behind_head_string=behind_head_string)) for g in goals]
        placed = [(g, p) for g, p in placed if p is not None]
        if len(placed) < 2:
            return placed[0][1] if placed else None

        def how_far(pair):
            _, (spot, plan) = pair
            return self.planner.leads_to_finish(table.with_ball_at("white", spot), plan), plan.score

        return max(placed, key=how_far)[1]

    def _play_one_shot(self) -> str | None:
        table = self.memory.table
        if not self.game.on_table:
            return "every ball the robot knows of is gone"  # it lost track of one
        goal = self._goal()
        placed = None
        if self._hand_in_kitchen:  # scratched on the break: cue ball goes behind the head string
            self._hand_in_kitchen = False
            placed = self._place_and_plan(table, goal, behind_head_string=True)
            if placed is None:  # nothing to pot from there: put it on the head spot and push out
                self.hand.place_ball("white", free_head_spot([p for b, p in table.positions.items() if b != "white"]))
                self._look(first=False)
                table = self.memory.table
            elif isinstance(self.game, NineBallGame):
                self.game.push_out_available = False  # it is ball in hand now, not a push out
        if placed is not None:
            spot, plan = placed
            self.hand.place_ball("white", spot)
        elif self.game.ball_in_hand:
            placed = self._place_and_plan(table, goal)
            if placed is None:
                return "ball in hand, but no pot anywhere"
            spot, plan = placed
            self.hand.place_ball("white", spot)
        elif "white" not in table.positions:
            return "can't find the cue ball"
        else:
            if self._choosing_group():
                plan = self.planner.plan_between(table, eight_ball_goals_by_group(self.game))
            else:
                plan = self.planner.plan_for(table, goal)
            if self.push_out and getattr(self.game, "push_out_available", False):
                if plan is None:
                    return self._push_out(goal)
                # A hard shot right after the break (a long bank, or a pot that leaves
                # nothing): rolling the cue ball to an easy pot may be the better bet.
                if self.push_out_if_better_by is not None:
                    gain = self.planner.push_out_gain(table, goal)
                    if gain is not None and gain > self.push_out_if_better_by:
                        return self._push_out(goal, why=f"better than this {100 * plan.chance_of_potting:.0f}% "
                                                        f"{plan.kind} by {100 * gain:.0f} points")
            if plan is None:
                return "no pot from here"
            if self.line_up:
                plan = self._line_up(plan, goal) or plan

        what = describe(number_of(plan.target))
        if plan.combination_onto:
            what = f"combination: {what} onto the {describe(number_of(plan.combination_onto))}"
        elif plan.kind == "kick" or plan.off_a_cushion:
            what = f"{'kick' if plan.kind == 'kick' else 'bank'}: {what}"
        log.info(
            "shot %d: %s into pocket %d  goes in %.0f%%  next ball there %.0f%% (pot chance %.0f%%)%s",
            self.shots + 1, what, plan.drops_in,
            100 * plan.chance_of_potting, 100 * plan.chance_break_continues, 100 * plan.position_quality,
            "" if plan.two_ahead is None else f"  two ahead {100 * plan.two_ahead:.0f}%",
        )
        self.shot_list.append(f"{number_of(plan.target)}->{plan.drops_in}")
        self.cue_arm.play(plan.shot)
        return self._after_shot(
            first_ball_hit=number_of(plan.target), aimed_pocket=plan.drops_in, is_break=False, meant_to_pot=plan.potted_ball
        )

    def _push_out(self, goal, why: str = "no pot after the break") -> str | None:
        """Right after the break, with nothing (easy) to pot: roll the cue ball to a spot that has a pot."""
        plan = self.planner.plan_push_out(self.memory.table, goal)
        if plan is None:
            return "no pot from here, and no push out that leaves one"
        log.info("shot %d: push out (%s): roll the cue ball to (%.2f, %.2f), leaving a %.0f%% pot",
                 self.shots + 1, why, *plan.cue_ball_stops_at, 100 * plan.score)
        self.shot_list.append("push")
        self.cue_arm.play(plan.shot)
        self.shots += 1
        check = self._look(first=False)
        potted = [number_of(str(name)) for name, n in check.potted.items() for _ in range(n)]
        if "white" not in check.table.positions:
            potted.append(CUE_BALL)
        self.game.push_out(ShotOutcome(first_ball_hit=None, potted=tuple(potted)))
        for ball in self.game.respot:
            spot = respot_position(list(self.memory.table.positions.values()))
            self.hand.place_ball(ball_id(ball), spot)
            self._look(first=False)
        self.balls_potted += len([b for b in potted if b not in (CUE_BALL,) + self.game.respot])
        self.balls_potted -= self._put_back_in_the_game(check)
        if self.game.last_foul:
            return f"foul: {self.game.last_foul}"
        return None

    def _line_up(self, plan, goal):
        """Look closely at the balls this shot depends on, then aim again from there."""
        table = self.memory.table
        look_down = getattr(self.vision, "look_while_getting_down", None)
        if look_down is not None:  # pictures on the way down into the stance: no extra walking
            frame = look_down(table.positions["white"], plan.shot.direction_deg)
            return self.planner.adjust(self.memory.refine(frame), plan, goal)
        balls = ["white", plan.target] + ([plan.combination_onto] if plan.combination_onto else [])
        spots = tuple(table.positions[b] for b in balls if b in table.positions)
        frame = self.vision.request_better_view(
            ViewRequest(("lining up the shot",), spots, in_play=tuple(self.memory.in_play() or ()))
        )
        refined = self.memory.refine(frame)
        return self.planner.plan_for(refined, goal)

    def _after_shot(self, first_ball_hit: int | None, aimed_pocket: int | None, is_break: bool,
                    meant_to_pot: str | None = None) -> str | None:
        """Look at the table, tell the rules what happened. Returns why the run is over, or None."""
        self.shots += 1
        pocket = self.planner.physics.pockets[aimed_pocket] if aimed_pocket is not None else None
        check = self._look(first=False, meant_to_pot=meant_to_pot, pocket=pocket)
        potted = [number_of(str(name)) for name, n in check.potted.items() for _ in range(n)]
        cue_ball_gone = "white" not in check.table.positions
        object_balls = [b for b in potted if b != CUE_BALL]
        if cue_ball_gone:
            potted.append(CUE_BALL)
        called = None if meant_to_pot is None else number_of(meant_to_pot)

        outcome = ShotOutcome(
            first_ball_hit=first_ball_hit if not is_break else min(self.game.on_table),
            potted=tuple(potted),
            pockets={b: aimed_pocket for b in (EIGHT_BALL, called) if b in potted and aimed_pocket is not None},
            cushion_after_contact=True,  # can't be seen; a planned pot always reaches a cushion or a pocket
            balls_to_cushion_on_break=4 if is_break else 0,
            called_pocket=aimed_pocket,
            called_ball=called,
        )
        self.game.play(outcome)
        for ball in self.game.respot:  # the 8 on the break, or an early 10: no referee, so the robot puts it back
            spot = respot_position([p for b, p in self.memory.table.positions.items()])
            self.hand.place_ball(ball_id(ball), spot)
            self._look(first=False)  # memory sees it come back (not counted as a pot)
            object_balls.remove(ball)
        self.balls_potted += len(object_balls) - self._put_back_in_the_game(check)
        if self.game.is_over:
            return self.game.why_over
        if self.game.last_foul:
            return f"foul: {self.game.last_foul}"
        if self.game.shooter != 0:
            return "missed" if not object_balls else "potted, but not a ball that keeps the table"
        return None

    # ---- looking -----------------------------------------------------------------------

    def _put_back_in_the_game(self, check: FrameCheck) -> int:
        """Balls we had wrongly counted as potted must be played after all, and a ball that another
        one was taken for is gone. Returns how many more there are to play than we thought."""
        balls = [number_of(str(b)) for b in check.came_back if str(b) != "white"]
        if balls:
            log.info("not potted after all: %s", ", ".join(describe(b) for b in balls))
        self.game.on_table.update(balls)
        gone = {number_of(str(b)) for b in check.never_there if str(b) != "white"}
        self.game.on_table -= gone
        return len(balls) - len(gone)

    def _check_what_vanished(self, frame: DetectionFrame) -> DetectionFrame:
        """After a break or a push out any ball may have dropped, so memory can't tell a potted ball
        from one that is out of sight. Before believing a ball is gone, look where it could hide."""
        hidden_places = getattr(self.vision, "hidden_places", None)
        for _ in range(self.looks_for_vanished):
            gone = Counter(self.memory.in_play()) - Counter(str(d.colour) for d in frame.detections)
            places = hidden_places() if hidden_places is not None and gone else ()
            if not places:
                break
            reason = f"did the {', '.join(sorted(gone))} drop, or is it hidden?"
            frame = self.vision.request_better_view(ViewRequest((reason,), places, in_play=tuple(self.memory.in_play())))
        return frame

    def _look(self, first: bool, meant_to_pot: str | None = None, pocket: Position | None = None,
              racked: bool = False) -> FrameCheck:
        def check(frame: DetectionFrame, trust: bool) -> FrameCheck:
            if first:
                return self.memory.first_look(frame, trust_camera=trust, racked=racked)
            # Told what the shot meant to pot, memory asks for a closer look when any other
            # ball vanished (it may only be hidden), instead of counting it as potted.
            planned = [meant_to_pot] if meant_to_pot is not None else None
            return self.memory.after_shot(frame, planned_pots=planned, trust_camera=trust)

        frame = self.vision.observe(in_play=self.memory.in_play())
        if meant_to_pot is not None and pocket is not None and meant_to_pot not in {str(d.colour) for d in frame.detections}:
            # Like a player: walk over and check it really dropped (a ball hanging in the
            # jaws can hide behind the rail from further away).
            request = ViewRequest((f"did the {meant_to_pot} drop?",), (pocket,), in_play=tuple(self.memory.in_play() or ()))
            frame = self.vision.request_better_view(request)
        elif not first and meant_to_pot is None:
            frame = self._check_what_vanished(frame)
        for _ in range(self.better_views_before_giving_up):
            result = check(frame, False)
            if result.accepted:
                return result
            frame = self.vision.request_better_view(result.view_request)
        return check(frame, True)
