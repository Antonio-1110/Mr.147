"""The shot search.

Works for any game. The game's own folder says what a shot must do (a ShotGoal)
and the simulator knows the table (a GameTable), so nothing here is snooker-
or pool-specific except the snooker shortcut `plan()`.

Given the table and the ball on, find the shot that pots it and leaves the cue
ball in a good place for the next ball. Cheapest filters first:

  1. List pots:        geometry lists every sensible (ball, pocket) pair;
                       keep the easiest few. Also a few banks (object ball off one
                       cushion into the pocket) and, when there is no direct pot,
                       kicks (cue ball off one cushion first). They compete on the
                       same score, so a bank is only chosen when it really is the
                       better shot. Still no direct pot: a backup of banks and
                       kicks off two or three cushions (mirror routes).
  2. Tune the aim:     ghost-ball aiming ignores "throw" (friction between the
                       balls), so adjust the direction in the simulator until the
                       object ball really heads for the pocket. For a bank, until it
                       comes off the cushion heading for the pocket (cushions don't
                       bounce like a mirror: speed and spin change the angle).
  3. Try variations:   simulate each pot at several speeds and spins. Keep those
                       that do the job (pot the ball on, cue ball stays on).
                       Score where the cue ball stops.
     Split search:     if balls are tied up, also try a wider range of speeds and
                       spins on the best pots, looking for shots that pot the ball
                       AND send the cue ball into the cluster ("split" shots).
     Landing area:     (PlannerSettings.forgiving) replay the best 30 a few times with arm
                       error and keep those whose finishing positions, on average, leave
                       the likeliest next pot.
  4. Stress test:      replay the best few with arm and camera error, then
                       re-test the top 3 with fresh replays (picking the best of
                       many short tests over-rates the winner). For every
                       replay that goes in, look one shot ahead: is there a next
                       ball to pot from where the cue ball stopped, and how open is
                       the table? A split changes the table differently every time,
                       so it is judged on these averages, never on one simulation.
  5. Look two ahead:   for the best few, plan the next shot quickly from where the
                       cue ball stops: can the next ball be potted (chance with
                       today's arm error) AND leave the cue ball where the ball after
                       that is easy too? A spot with an easy next ball but nowhere to
                       go from it is a trap; this is how the robot sees it.
  6. Choose:           score = chance it goes in
                               x chance there is a next ball afterwards (the safety net)
                               x quality of the position (easy next ball, open table,
                                 and an easy ball after that).
                       This is "how likely the break carries on, and how well".

The robot then plays only this one shot, looks at the table again and plans the
next one (plan a little ahead, play one, replan).

Snookered (no pot at all, and no straight line to the ball on): plan_escape()
lists routes off one to three cushions onto the ball on (escape_routes.py, the
mirror method), corrects each aim in the simulator until the cue ball really
meets the ball, and picks the route that hits it most often with arm and camera
error added.
"""

import math
import random
from dataclasses import dataclass, field, replace

from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator, ShotResult
from mr147.shot_planner import escape_routes, pot_geometry
from mr147.shot_planner.escape_routes import EscapeOption
from mr147.shot_planner.pocket_window import SOFT_SPEED, PocketWindows
from mr147.shot_planner.pot_geometry import PotOption
from mr147.shot_planner.shot_goal import ShotGoal
from mr147.shot_planner.table_openness import ball_is_tied_up, table_openness
from mr147.shot_planner.uncertainty import Uncertainty
from mr147.snooker.balls import Colour
from mr147.snooker.table import Position
from mr147.table_memory.table_state import TableState

SAME_TABLE_M = 0.0005  # every ball within this of where a finish expected it: same table
PUSH_OUT_REPLAYS = 8  # with push_out_wide: how often each of the best push outs is replayed with arm error


@dataclass
class PlannerSettings:
    pot_options_to_try: int = 6  # how many (ball, pocket) pairs to simulate
    # Combination shots (only for games whose ShotGoal asks for them): this many of
    # the easiest-looking ones are simulated alongside the ordinary pots.
    combinations_to_try: int = 3
    # Banks (object ball off one cushion) are always considered: this many of the
    # easiest-looking ones are simulated. Kicks (cue ball off one cushion first) only
    # when there is no direct pot at all. 0 switches them off.
    banks_to_try: int = 3
    kicks_to_try: int = 3
    # The backup: when there is no direct pot, also this many of the easiest banks and
    # kicks off two to `multi_cushion_max` cushions. 0 switches them off.
    multi_cushion_shots_to_try: int = 4
    multi_cushion_max: int = 3
    speeds: tuple[float, ...] = (0.8, 1.3, 2.0, 3.0)  # metres per second
    heights: tuple[float, ...] = (-0.5, -0.25, 0.0, 0.25, 0.5)  # screw ... follow
    sides: tuple[float, ...] = (0.0,)  # side spin (off by default)

    aim_good_enough_deg: float = 0.02  # stop tuning when the object ball is this close
    aim_tuning_attempts: int = 4

    stress_tests_per_pot_option: int = 2  # best-position shots per (ball, pocket) to stress test
    stress_test_replays: int = 24
    # Picking the best of many short stress tests flatters the winner (some of its luck
    # is counted as skill). So the top few are tested again with fresh replays, and the
    # choice is made on those fresh numbers only.
    confirm_top: int = 3
    confirm_replays: int = 30
    uncertainty: Uncertainty = field(default_factory=Uncertainty)

    # 0 = only care about potting this ball, 1 = position counts as much as the pot.
    # Kept low on purpose: in a 147, one miss ends everything.
    position_weight: float = 0.4
    # Within "position": 0 = only the next ball matters, 1 = only how open the table is.
    # This is what makes the robot split a pack instead of leaving it tied up. It is
    # scaled by how tied up the table is before the shot: on an open table it counts
    # for nothing, so it never trades an easy next ball for openness it doesn't need.
    openness_weight: float = 0.35

    # Split search: only when the table is tied up (openness below `tied_up_below`).
    tied_up_below: float = 0.7
    split_search_pots: int = 2  # the best this-many pots get the wider search
    split_speeds: tuple[float, ...] = (1.6, 2.4, 3.2, 4.0)
    split_heights: tuple[float, ...] = (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6)
    split_sides: tuple[float, ...] = (-0.35, 0.0, 0.35)
    split_finalists_per_pot_option: int = 1  # split shots stress-tested per (ball, pocket)
    random_seed: int = 0
    # Look one shot ahead for real: for the top few, check in the simulator that the
    # next ball can actually be potted from where the cue ball should stop (the quick
    # geometry check alone is often fooled: kisses, throw, jaws). If not, the shot's
    # score is multiplied by this. 1.0 switches the check off.
    no_real_next_shot_factor: float = 1.0
    # Send the object ball through the middle of the pocket's opening as seen from the
    # ball (pocket_window.py), not at the simulator's pocket centre behind the jaws.
    aim_through_mouth: bool = True
    # Judge where the cue ball stops by the real chance of potting the next ball from
    # there (pocket_window.pot_chance), not the rough ease score. Needs aim_through_mouth.
    position_from_chance: bool = True

    # Look two balls ahead (needs a game whose ShotGoal has next_goal, and position_from_chance).
    # The position part of the score becomes
    #     (1 - two_ahead_weight) x chance of potting the next ball
    #   + two_ahead_weight x best "chance of potting the next ball x chance of potting the one
    #                            after" over the next shots we could play.
    # 0 switches it off (one ball ahead, as before).
    two_ahead_weight: float = 0.5
    # Looking two ahead may only pick a shot whose chance of going in is at most this much
    # below the shot it would have picked looking one ahead (today's arm misses; position
    # never buys a harder pot).
    two_ahead_max_chance_drop: float = 0.05
    two_ahead_finalists: int = 6  # this many of the best stress-tested shots get the look ahead
    two_ahead_pots: int = 3  # the next ball's easiest this-many (ball, pocket) pairs are tried
    # The next shot's search. None = the same speeds and spins as a real plan: a smaller
    # search misses the shots that get position and makes good spots look like traps.
    two_ahead_speeds: tuple[float, ...] | None = None
    two_ahead_heights: tuple[float, ...] | None = None
    # Look three balls ahead, over the whole landing area (with arm error only). Each of the best
    # shots is replayed this many times with arm error; from every spot the cue ball lands on the
    # next shot is planned quickly and played with arm error, and from there the two balls after
    # are looked at. The average takes the place of the two-ahead value, which judges one ball
    # less, from the one spot the cue ball reaches when struck perfectly. 0 switches it off.
    three_ahead_landings: int = 0
    three_ahead_weight: float = 1.0  # as two_ahead_weight, for the three-ahead value
    # The quick searches inside it stop at the first shot this good: most next shots are easy.
    three_ahead_good_enough: float = 0.98
    # No good shot here (the best score is under hard_below): compare more shots, and replay each
    # this many times. 30 replays are rough for a shot that goes in half the time, and the one
    # that looks best is then often just the luckiest: banks rated 75% really went in 55%.
    hard_shot_replays: int = 0  # 0 switches it off
    hard_below: float = 0.85
    hard_confirm_top: int = 6
    # Play the chosen shot this many times at each of a few slightly different aims, and keep the
    # aim in the middle of what works best (see _centre_aim). 0 switches it off.
    centre_aim_replays: int = 0
    centre_aim_offsets: tuple[float, ...] = (-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09)  # degrees
    # Judge the pots after this one by distance to the pocket and cue speed as well
    # (pocket_window.full_pot_chance). Only on tables with angled pool jaws.
    full_pot_chance: bool = False

    # Perfect arm: the simulation comes true exactly, so there is nothing to stress test
    # (every replay would be the same). The arm and camera error in `uncertainty` are then
    # only used to grade positions (a 95% next pot beats a thin 60% one, which a perfect arm
    # would also make but which leaves less room for the planner's own small mistakes).
    # The time saved goes into looking two ahead from many more shots.
    trust_simulation: bool = False
    trust_two_ahead_finalists: int = 24
    # Perfect arm, when no shot leaves a direct pot of the next ball: this many of the best
    # shots (and push-out spots) get the next shot planned for real, banks and kicks included.
    trust_rescue_finalists: int = 10
    # Perfect arm: when the chosen shot's two-ahead value is below this (a shaky position),
    # the next two shots are planned in full after the best few shots, and the shot that
    # really leads on is played.
    trust_verify_below: float = 0.5
    # Perfect arm: with this many shots or fewer to finish (games whose ShotGoal says so, like
    # 8-ball), play the rest out for real before choosing, and keep to that finish while the
    # table comes out as expected. Looking two ahead can't see a ball that will be left without
    # a pot at the end. 8 = the whole rack in 8-ball.
    trust_play_out_last: int = 8
    # Perfect arm: re-simulate each candidate shot with the balls listed in other orders and
    # drop those whose outcome changes (chaotic cluster contacts that only "work" by luck).
    trust_order_check: bool = True
    # Pick the shots to stress test by where they really leave the cue ball. 0: by the one perfect
    # simulation, 2 per (ball, pocket). Otherwise the best `landing_shortlist` shots are first
    # replayed this many times with arm error, and the `landing_finalists` that on average leave
    # the likeliest next pot go on. One perfect simulation prefers a spot that is ideal if struck
    # perfectly but next to a snooker; this prefers an area that is good all over.
    landing_replays: int = 0
    landing_shortlist: int = 30
    landing_per_pot_option: int = 8
    landing_finalists: int = 10
    # Fine-tune the best few of those before the stress test: the same pot a little softer or
    # harder, with a little more or less follow and side, as long as the landing area gets better.
    # (The first search tries a coarse grid, so the cue ball's stops lie far apart.)
    refine_shots: int = 0  # how many of the best shots to fine-tune; 0 switches it off
    refine_rounds: int = 2  # each with half the step of the one before
    refine_steps: tuple[float, float, float] = (0.15, 0.12, 0.15)  # share of the speed, height, side
    # With arm error too: try push outs in more directions and speeds, that may roll into balls,
    # replay the best ones with arm error, and if no spot leaves a direct pot look for a real
    # shot of any kind (bank, kick, combination). A perfect arm always does all this.
    push_out_wide: bool = False
    # When nothing pots at all: search again, wider (more pots, banks, kicks, combinations,
    # speeds and side spin) before giving up.
    wide_search_when_stuck: bool = True

    @classmethod
    def forgiving(cls, **changes) -> "PlannerSettings":
        """For an arm that is a little off: leave the next shot easy wherever the cue ball lands.

        Position counts in full (score = chance of this pot x chance of the next), shots are
        picked by their whole landing area, and there are more speeds and side spins to pick
        from. 9-ball, 60 racks, 2026-12-25 (pool.clear_chance): the chance of clearing a rack
        went from 54% to 68%. The extra speeds and spins alone gave nothing (52%).
        2027-01-01: the best shots are fine-tuned and later pots judged with full_pot_chance:
        63% to 75% on the 60 practice tables of the standard pool test.
        """
        return cls(**{**dict(position_weight=1.0, landing_replays=6, push_out_wide=True,
                             speeds=(0.6, 0.9, 1.3, 1.7, 2.2, 3.0), sides=(-0.3, 0.0, 0.3),
                             refine_shots=6, full_pot_chance=True), **changes})
    # Escapes (plan_escape): when there is nothing to pot, the easiest-looking this-many
    # routes onto the ball on (straight, or off up to `escape_max_cushions` cushions) are
    # tuned in the simulator at each speed, then stress tested. 0 switches them off.
    escapes_to_try: int = 6
    escape_max_cushions: int = 3
    escape_speeds: tuple[float, ...] = (1.5, 2.5, 3.5)  # metres per second: three cushions need pace
    escape_aim_good_enough_m: float = 0.002  # stop tuning when the cue ball is this close to full ball
    escape_aim_tuning_attempts: int = 8


@dataclass(frozen=True)
class PlannedShot:
    shot: Shot
    target: str  # ball id being potted, e.g. "red_07"
    pocket: int  # index into PhysicsSimulator.pockets
    chance_of_potting: float  # share of stress-test replays that went in
    position_quality: float  # 0..1, how easy the next pot is from where the cue ball stops (average over the stress test)
    score: float
    cue_ball_stops_at: Position
    cue_ball_path: tuple[Position, ...]
    predicted_table: TableState  # the table after the shot (with any respot done)
    table_openness: float = 1.0  # 0..1, how open the table is afterwards (average over the stress test)
    chance_break_continues: float = 1.0  # of the replays that went in: share that left a next ball to pot
    splits_the_pack: bool = False  # the cue ball runs into tied-up balls after the pot
    combination_onto: str | None = None  # a combination: `target` is hit first and pots this ball
    push_out: bool = False  # 9-ball push out: just roll the cue ball to a better spot
    kind: str = "pot"  # "pot", "combination", "bank", "kick" or "escape"
    cushion_point: Position | None = None  # bank/kick: where the ball should meet the cushion (mirror guess)
    # Two balls ahead: from where the cue ball stops, the best next shot's
    # (chance it goes in x chance of potting the ball after). None = not looked at.
    two_ahead: float | None = None
    # Where the simulated ball really went. A shot found while trying for `pocket` can drop the ball
    # in another one; where the rules don't call pockets that is just as good, so it may be chosen.
    # Say, draw and check these, not the pocket that was tried for.
    drops_in: int | None = None  # index into PhysicsSimulator.pockets
    potted_ball_path: tuple[Position, ...] = ()  # the potted ball's way there: start, each bounce, pocket
    # The stress test, replay by replay: where the cue ball stopped, and whether the shot did its job.
    # (Replays where the cue ball went down have no entry.) For showing people what the odds are made of.
    landings: tuple[tuple[Position, bool], ...] = ()

    @property
    def off_a_cushion(self) -> bool:
        """Does the potted ball bounce on the way (more than a touch of the pocket's own jaws)?"""
        pocket = self.potted_ball_path[-1] if self.potted_ball_path else (0.0, 0.0)
        return any(math.dist(p, pocket) > 0.2 for p in self.potted_ball_path[1:-1])
    # Banks and kicks off two or three cushions, and escapes: every cushion point in
    # order (mirror guess). Escape: nothing is aimed at a pocket (pocket is -1), the cue
    # ball meets these points and then `target`; chance_of_fair_hit is the share of
    # stress-test replays that hit the ball on legally, and chance_of_potting is 0.
    cushion_points: tuple[Position, ...] = ()
    chance_of_fair_hit: float = 1.0

    @property
    def potted_ball(self) -> str:
        return self.combination_onto or self.target


@dataclass(frozen=True)
class TriedShot:
    """One shot that potted the ball in the one perfect simulation (step 3), kept for pictures."""

    target: str
    pocket: int
    shot: Shot
    cue_ball_path: tuple[Position, ...]
    cue_ball_stops_at: Position
    position_value: float  # 0..1, what step 4 used to pick finalists
    splits_the_pack: bool


@dataclass(frozen=True)
class PlanSearch:
    """Everything one plan_for() call looked at, so a person can see why it chose what it did.

    tried:      every shot that potted the ball in the perfect simulation
    finalists:  the ones stress tested, with their scores (best first)
    confirmed:  the top few re-tested with fresh replays (best first; [0] is the choice)
    """

    table: TableState
    targets: tuple[str, ...]
    tried: tuple[TriedShot, ...]
    finalists: tuple["PlannedShot", ...]
    confirmed: tuple["PlannedShot", ...]

    @property
    def chosen(self) -> "PlannedShot | None":
        if self.confirmed:
            return self.confirmed[0]
        return self.finalists[0] if self.finalists else None


@dataclass(frozen=True)
class _Candidate:
    """A shot that pots the ball on in the simulator (before stress testing)."""

    pot: PotOption
    shot: Shot
    result: ShotResult
    table_after: TableState
    position_quality: float
    openness: float
    splits: bool = False  # the cue ball touched a tied-up ball after the first contact

    def position_value(self, openness_weight: float) -> float:
        return (1 - openness_weight) * self.position_quality + openness_weight * self.openness


def _tune(physics: PhysicsSimulator, settings: PlannerSettings, table: TableState, pot: PotOption, shot: Shot) -> None:
    """ShotPlanner._tune_aim on its own, for the simulator's helpers (see _tune_ahead)."""
    planner = ShotPlanner.__new__(ShotPlanner)
    planner.physics, planner.settings = physics, settings
    planner._tune_aim(table, pot, shot)


def _tune_and_spin(physics: PhysicsSimulator, settings: PlannerSettings, table: TableState, pot: PotOption, shot: Shot,
                   heights: tuple[float, ...]) -> None:
    """One pot and speed of ShotPlanner.best_next_shot, for the simulator's helpers."""
    planner = ShotPlanner.__new__(ShotPlanner)
    planner.physics, planner.settings = physics, settings
    direction = planner._tune_aim(table, pot, shot)
    for height in heights if direction is not None else ():
        try:
            physics.simulate(table, Shot(direction, shot.speed, height=height))
        except ValueError:
            pass


class ShotPlanner:
    def __init__(self, physics: PhysicsSimulator, settings: PlannerSettings | None = None):
        self.physics = physics
        self.settings = settings or PlannerSettings()
        self.windows = PocketWindows(physics) if self.settings.aim_through_mouth else None
        self._verified: float | None = None  # set by _verify: how far the latest choice really leads
        # Perfect arm: finishes played out to the end, as (table, shot to play from it). While the
        # table comes out as expected the planner keeps to them; planning afresh could wander off
        # a finish it had already found.
        self._known_finish: list[tuple[TableState, PlannedShot]] = []
        self.last_search: PlanSearch | None = None  # what the latest plan_for() looked at

    def plan(
        self,
        table: TableState,
        ball_on: Colour,
        next_ball_on: Colour | None,
        respotted_colours: set[Colour] = frozenset(),
    ) -> PlannedShot | None:
        """Snooker: the best shot to pot `ball_on` while playing position for `next_ball_on`.

        Returns None if no pot could be found.
        """
        from mr147.snooker.shot_goal import snooker_goal  # snooker imports the planner, not the other way round

        return self.plan_for(table, snooker_goal(table, ball_on, next_ball_on, respotted_colours))

    def plan_for(self, table: TableState, goal: ShotGoal) -> PlannedShot | None:
        """Any game: the best shot that does what `goal` asks. None if no pot could be found."""
        self._verified = None
        if self.settings.trust_simulation and goal.shots_left is not None:
            known = self._known_plan(table)
            if known is not None and known.target in goal.targets:
                return known
        plan = self._plan_for(table, goal)
        verified = self._verified  # perfect arm: how far the chosen shot really leads (None = not checked)
        dead_end_ahead = verified is not None and verified < 2.0
        if (plan is None or dead_end_ahead) and self.settings.wide_search_when_stuck:
            # Nothing pots, or (perfect arm) every shot looked at runs into a dead end within
            # two shots: search again, wider, and keep the wider plan if it leads further.
            normal = self.settings
            self.settings = self.wide_settings()
            try:
                self._verified = None
                wide_plan = self._plan_for(table, goal, wide=True)
            finally:
                self.settings = normal
            wide_value = self._verified
            if wide_value is None:  # not checked: its position looked solid (or it ends the game)
                wide_value = 2.0 if wide_plan is not None and (wide_plan.two_ahead or 0.0) >= self.settings.trust_verify_below else 0.0
            if plan is None or (wide_plan is not None and wide_value > verified):
                plan = wide_plan
        return plan

    def adjust(self, table: TableState, plan: PlannedShot, goal: ShotGoal) -> PlannedShot | None:
        """The same shot, aimed again now that the balls' places are known better.

        Same ball, pocket, speed and spin; only the aim changes. That takes a fraction of the
        time of planning from scratch, which is only done when the shot turns out to be clearly
        worse than it looked (a ball in the way after all, or a much smaller chance).
        """
        s = self.settings
        if s.trust_simulation:
            return self.plan_for(table, goal)
        table = self.physics.on_the_cloth(table)
        self._openness_weight = s.openness_weight * (1.0 - self._openness(table, goal))
        self._tied_up = self._tied_up_balls(table, goal)
        if plan.kind == "combination":
            pots = pot_geometry.all_combination_options(
                table, goal.targets, goal.combination_onto(table), self.physics.pockets, self.physics.table)
        elif plan.kind in ("bank", "kick"):
            pots = self._cushion_shots(table, goal, have_direct_pot=False)
        else:
            pots = pot_geometry.all_pot_options(
                table, goal.targets, self.physics.pockets, self.physics.table, self.windows)
        for pot in pots:
            if (pot.kind, pot.target, pot.pocket, pot.combination_onto) != (
                    plan.kind, plan.target, plan.pocket, plan.combination_onto):
                continue
            if len(pot.cushion_points) != len(plan.cushion_points) or any(
                    pot_geometry.distance(a, b) > 0.1 for a, b in zip(pot.cushion_points, plan.cushion_points)):
                continue  # the same pocket, but another way round the cushions
            direction = self._tune_aim(table, pot, replace(plan.shot, direction_deg=pot.aim_direction_deg))
            if direction is None:
                continue
            candidate = self._try_shot(table, pot, replace(plan.shot, direction_deg=direction), goal)
            if candidate is None:
                continue
            self._replay_ahead(table, [candidate.shot], None, s.confirm_replays)
            again = self._stress_test(table, candidate, goal, random.Random(s.random_seed), s.confirm_replays,
                                      retune=False)
            if again.score >= plan.score - 0.15:
                return replace(again, two_ahead=plan.two_ahead)
        return self.plan_for(table, goal)

    def plan_between(self, table: TableState, goals: list[ShotGoal]) -> PlannedShot | None:
        """Perfect arm, a choice of goals (8-ball: solids or stripes): the plan of the first
        goal, most open balls first, that can be played out to the end; else the best score."""
        plans = []
        for goal in sorted(goals, key=lambda g: self._openness(table, g), reverse=True):
            plan = self.plan_for(table, goal)
            if plan is not None:
                if self.leads_to_finish(table, plan):
                    return plan
                plans.append(plan)
        return max(plans, key=lambda p: p.score, default=None)

    def leads_to_finish(self, table: TableState, plan: PlannedShot) -> bool:
        """Has the rest of the rack after this shot been played out to the end already?"""
        if not self._known_finish:
            return False
        return self._known_plan(self.physics.simulate(table, plan.shot).final_table) is not None

    def _known_plan(self, table: TableState) -> PlannedShot | None:
        """The next shot of a finish already played out, if the table is just as it expected."""
        for expected, plan in self._known_finish:
            if expected.positions.keys() == table.positions.keys() and all(
                    pot_geometry.distance(p, table.positions[b]) < SAME_TABLE_M for b, p in expected.positions.items()):
                return plan
        return None

    def wide_settings(self) -> PlannerSettings:
        """The settings for a last, wider search when the normal one finds nothing that pots."""
        s = self.settings
        return replace(
            s, pot_options_to_try=max(s.pot_options_to_try, 16), combinations_to_try=max(s.combinations_to_try, 8),
            banks_to_try=max(s.banks_to_try, 12) if s.banks_to_try else 0,
            kicks_to_try=max(s.kicks_to_try, 12) if s.kicks_to_try else 0,
            speeds=tuple(sorted(set(s.speeds) | {0.5, 4.0, 5.5})),
            heights=tuple(sorted(set(s.heights) | {-0.7, 0.7})),
            sides=tuple(sorted(set(s.sides) | {-0.35, 0.35})),
            aim_tuning_attempts=s.aim_tuning_attempts + 3,
        )

    def _plan_for(self, table: TableState, goal: ShotGoal, wide: bool = False) -> PlannedShot | None:
        table = self.physics.on_the_cloth(table)  # the eyes can put a ball a hair inside a cushion
        rng = random.Random(self.settings.random_seed)
        openness_now = self._openness(table, goal)
        self._openness_weight = self.settings.openness_weight * (1.0 - openness_now)
        self._tied_up = self._tied_up_balls(table, goal)

        pots = pot_geometry.all_pot_options(
            table, goal.targets, self.physics.pockets, self.physics.table, self.windows)
        pots = pots[: self.settings.pot_options_to_try]
        if goal.combination_onto is not None and self.settings.combinations_to_try:
            combos = pot_geometry.all_combination_options(
                table, goal.targets, goal.combination_onto(table), self.physics.pockets, self.physics.table
            )
            pots += combos[: self.settings.combinations_to_try]
        pots += self._cushion_shots(table, goal, have_direct_pot=bool(pots) and not wide)

        candidates = self._shots_that_pot(table, pots, goal)
        if openness_now < self.settings.tied_up_below and self._tied_up:
            candidates += self._split_shots(table, pots[: self.settings.split_search_pots], goal)
        tried = tuple(self._tried(c) for c in candidates)
        self.last_search = PlanSearch(table, tuple(sorted(goal.targets)), tried, (), ())
        if not candidates:
            return None

        s = self.settings
        replays = 0 if s.trust_simulation else None
        # Re-tune each finalist's aim first, and judge (two ahead too) the re-tuned shot: that is
        # the shot played, and a slightly different direction can leave the cue ball elsewhere.
        landings = self._best_landings(table, candidates, goal)
        self._tune_ahead([(table, c.pot, c.shot) for c in landings])
        finalists_c = [self._retune(table, c, goal) for c in landings]
        self._replay_ahead(table, [c.shot for c in finalists_c], rng, s.stress_test_replays if replays is None else replays)
        tested = [(self._stress_test(table, c, goal, rng, replays, retune=False), c) for c in finalists_c]
        tested.sort(key=lambda pair: pair[0].score, reverse=True)
        two_ahead: dict[int, float] = {}  # id(candidate) -> its look-two-ahead value
        to_confirm = tested[: s.confirm_top]
        if self._looks_two_ahead(goal):
            look_at = s.trust_two_ahead_finalists if s.trust_simulation else s.two_ahead_finalists
            top = tested[: max(look_at, s.confirm_top)]
            if self._looks_three_ahead():
                two_ahead = self._look_three_ahead(table, top, goal)
                top = [pair for pair in top if id(pair[1]) in two_ahead]
            else:
                self._next_shots_ahead([(c.table_after, goal.next_goal(c.result, c.table_after)) for _, c in top])
                for _, c in top:
                    two_ahead[id(c)] = self._two_ahead(c, goal)
            if s.trust_simulation and all(two_ahead[id(c)] <= 0 for _, c in top):
                # No shot leaves a direct pot of the next ball: plan the next shot for real
                # (banks, kicks, combinations too) and keep the shots that leave one at all.
                for _, c in top[: s.trust_rescue_finalists]:
                    two_ahead[id(c)] = self._real_next_value(c.table_after, goal.next_goal(c.result, c.table_after))
            by_two = sorted(top, key=lambda pair: self._rescore(pair[0], two_ahead[id(pair[1])]).score, reverse=True)
            # Confirm the best few either way (by one ball ahead, and by two).
            to_confirm += [pair for pair in by_two[: s.confirm_top] if all(pair[1] is not c for _, c in to_confirm)]
        finalists = tuple(self._rescore(p, two_ahead.get(id(c))) for p, c in tested)
        confirmed: tuple[PlannedShot, ...] = ()
        if s.trust_simulation:  # nothing to confirm: every shot looked at is a candidate
            confirmed = tuple(sorted(finalists, key=lambda p: p.score, reverse=True))
            candidate_of = {id(p): c for p, (_, c) in zip(finalists, tested)}
        elif s.confirm_top and s.confirm_replays and s.stress_test_replays:
            replays = s.confirm_replays
            if s.hard_shot_replays and max((p.score for p in finalists), default=0.0) < s.hard_below:
                replays = s.hard_shot_replays
                known = {id(c) for _, c in to_confirm}
                by_score = sorted(zip(finalists, tested), key=lambda pair: pair[0].score, reverse=True)
                to_confirm += [pair for _, pair in by_score if id(pair[1]) not in known][
                    : max(0, s.hard_confirm_top - len(to_confirm))]
            self._replay_ahead(table, [c.shot for _, c in to_confirm], rng, replays)
            tested = [(self._stress_test(table, c, goal, rng, replays, retune=False), c)
                      for _, c in to_confirm]
            if s.no_real_next_shot_factor < 1.0:
                tested = [(self._check_next_shot(p, c, goal), c) for p, c in tested]
            tested.sort(key=lambda pair: pair[0].score, reverse=True)
            confirmed = tuple(self._rescore(p, two_ahead.get(id(c))) for p, c in tested)
        else:
            confirmed = finalists[:1]
        if s.trust_simulation and s.trust_order_check:
            # Drop knife-edge shots: ones whose outcome changes when the simulator merely lists
            # the balls in another order (it then settles near-simultaneous collisions in a
            # cluster differently). The real table won't follow such a shot either.
            steady = tuple(p for p in confirmed if self._same_in_any_order(table, p, goal))
            confirmed = steady or confirmed
        choice = self._choose(confirmed)
        play_out = goal.shots_left is not None and 2 <= goal.shots_left <= s.trust_play_out_last
        if (s.trust_simulation and choice is not None and choice.two_ahead is not None
                and (play_out or choice.two_ahead < s.trust_verify_below)):
            choice = self._verify(confirmed, choice, candidate_of, goal, goal.shots_left - 1 if play_out else 2)
        if choice is not None and s.centre_aim_replays and not s.trust_simulation:
            candidate = next((c for p, c in tested if p.shot == choice.shot), None)
            if candidate is not None:
                centred = self._centre_aim(table, choice, candidate, goal)
                confirmed = tuple(centred if p is choice else p for p in confirmed)
                choice = centred
        if choice is not None and confirmed:
            confirmed = (choice,) + tuple(p for p in confirmed if p is not choice)
        self.last_search = PlanSearch(table, tuple(sorted(goal.targets)), tried, finalists, confirmed)
        return choice

    def _centre_aim(self, table: TableState, plan: PlannedShot, candidate: "_Candidate", goal: ShotGoal) -> PlannedShot:
        """The same shot with its aim moved a little to where it works most often.

        The aim is tuned to send the ball at the middle of the pocket with a perfect hit. With
        today's arm the best aim can be to one side: a jaw or a blocking ball close to one edge,
        or a cue ball that scratches when it goes a little wide. Every aim gets the same errors,
        and is judged together with its neighbours, so that luck doesn't pick it.
        """
        s = self.settings
        if plan.chance_of_potting >= 0.99:
            return plan
        shots = [replace(candidate.shot, direction_deg=candidate.shot.direction_deg + d) for d in s.centre_aim_offsets]
        self._replay_ahead(table, shots, None, s.centre_aim_replays)
        plans = [self._stress_test(table, replace(candidate, shot=shot), goal, random.Random(s.random_seed),
                                   s.centre_aim_replays, retune=False) for shot in shots]

        def smooth(i: int) -> float:
            around = [plans[i].score] + [p.score for p in plans[max(0, i - 1): i + 2]]  # itself counts double
            return sum(around) / len(around)

        middle = min(range(len(shots)), key=lambda i: abs(s.centre_aim_offsets[i]))
        best = max(range(len(shots)), key=lambda i: (smooth(i), -abs(i - middle)))
        if smooth(best) <= smooth(middle):
            return plan
        return self._rescore(replace(plan, shot=shots[best], chance_of_potting=plans[best].chance_of_potting,
                                     position_quality=plans[best].position_quality, score=plans[best].score),
                             plan.two_ahead)

    def _same_in_any_order(self, table: TableState, plan: PlannedShot, goal: ShotGoal) -> bool:
        """Does the shot still do its job, and leave the cue ball about where planned, when the
        balls are handed to the simulator in a different order?"""
        cue = self.physics.table.cue_ball
        items = list(table.positions.items())
        for order in (items[::-1], items[1:] + items[:1]):
            try:
                result = self.physics.simulate(TableState(dict(order)), plan.shot)
            except ValueError:
                return False
            if result.unreliable or not goal.is_success(result, plan.pocket) \
                    or plan.potted_ball not in result.potted_ball_ids:
                return False
            stops = result.final_table.positions.get(cue)
            if stops is None or pot_geometry.distance(stops, plan.cue_ball_stops_at) > 0.05:
                return False
        return True

    def _choose(self, shots: tuple[PlannedShot, ...]) -> PlannedShot | None:
        """The best by the one-ball-ahead score, unless looking two ahead prefers another
        shot that is (almost) as likely to go in: position never buys a harder pot."""
        if not shots:
            return None
        s = self.settings
        if s.trust_simulation:  # every shot goes in: pick on position, looked two ahead where we could
            return max(shots, key=lambda p: (p.two_ahead is not None, p.score))
        one_ahead = shots[0]  # sorted by the one-ball-ahead score
        if one_ahead.two_ahead is None:
            return one_ahead
        allowed = [p for p in shots if p.two_ahead is not None
                   and p.chance_of_potting >= one_ahead.chance_of_potting - s.two_ahead_max_chance_drop]
        return max(allowed, key=lambda p: self._rescore(p, p.two_ahead).score)

    # ---- step 5: look two balls ahead ---------------------------------------------------

    def _looks_two_ahead(self, goal: ShotGoal) -> bool:
        s = self.settings
        return (s.two_ahead_weight > 0 and s.two_ahead_finalists > 0 and goal.next_goal is not None
                and self.windows is not None and s.position_from_chance)

    def _looks_three_ahead(self) -> bool:
        return self.settings.three_ahead_landings > 0 and not self.settings.trust_simulation

    def _look_three_ahead(self, table: TableState, top: list[tuple[PlannedShot, "_Candidate"]],
                          goal: ShotGoal) -> dict[int, float]:
        """_three_ahead() for these shots (best first), by id(candidate). Leaves out the ones that
        could not come among the best `confirm_top` even if the balls after them were certain."""
        values: dict[int, float] = {}
        scores: list[float] = []
        for plan, c in top:
            enough = self.settings.confirm_top
            if enough and len(scores) >= enough and self._rescore(plan, 1.0).score <= sorted(scores)[-enough]:
                continue
            values[id(c)] = self._three_ahead(table, c, goal)
            scores.append(self._rescore(plan, values[id(c)]).score)
        return values

    def _three_ahead(self, table: TableState, c: "_Candidate", goal: ShotGoal) -> float:
        """The chance of potting the next three balls after this shot, averaged over where the
        cue ball lands with arm error. Balls after the last one count as potted."""
        s = self.settings
        luck = random.Random(s.random_seed)  # the same errors for every shot compared
        lucks = [random.Random(luck.random()) for _ in range(s.three_ahead_landings)]
        tries = [self._replays(table, c.shot, rng, 1)[0] for rng in lucks]
        self.physics.work_ahead(tries)
        places = []
        for rng, one_try in zip(lucks, tries):
            landed = self._after(self._simulate(*one_try), c.pot, goal)
            if landed is not None:  # a miss is already in the chance of potting
                places.append((*landed, rng))
        return sum(self._run_on(places)) / len(places) if places else 0.0

    def _run_on(self, places: list[tuple[TableState, ShotGoal | None, random.Random]]) -> list[float]:
        """From each of these tables: plan the next shot quickly, play it with arm error, and look
        at the two balls after it. The chance of potting all three."""
        good_enough = self.settings.three_ahead_good_enough
        values = [1.0 if goal is None else 0.0 for _, goal, _ in places]
        self._next_shots_ahead([(table, goal) for table, goal, _ in places])
        then = []  # (which place, the chance of the next shot, the table after it, the goal there)
        for i, (table, goal, rng) in enumerate(places):
            found = self._find_next_shot(table, goal, good_enough) if goal is not None else None
            if found is None:
                continue
            value, chance, shot, pot = found
            values[i] = 0.5 * value  # stays so if geometry likes it but the simulator keeps missing it
            for _ in range(3):  # its misses are in `chance`: carry on from a try that went in
                landed = self._after(self._simulate(*self._replays(table, shot, rng, 1)[0]), pot, goal)
                if landed is not None:
                    then.append((i, chance, *landed))
                    break
        self._next_shots_ahead([(table, goal) for _, _, table, goal in then])
        for i, chance, table, goal in then:
            found = self._find_next_shot(table, goal, good_enough) if goal is not None else None
            values[i] = chance * (1.0 if goal is None else found[0] if found else 0.0)
        return values

    @staticmethod
    def _after(result: ShotResult | None, pot: PotOption, goal: ShotGoal) -> tuple[TableState, ShotGoal | None] | None:
        """(the table after this pot, the goal there), or None if it didn't go in as planned."""
        if result is None or not goal.is_success(result, pot.pocket) \
                or not goal.as_called(result, pot.potted_ball, pot.pocket):
            return None
        table = goal.respot(result.final_table, result)
        return table, goal.next_goal(result, table)

    def _two_ahead(self, c: "_Candidate", goal: ShotGoal) -> float:
        """From where this shot leaves the cue ball: the best next shot's
        (chance it goes in, with today's arm error) x (chance of potting the ball after it).

        1.0 when this shot ends the game. The next shot is searched like a small version
        of steps 1-3 (direct pots only, a few speeds and spins, one perfect simulation each).
        """
        next_goal = goal.next_goal(c.result, c.table_after)
        if next_goal is None:
            return 1.0
        return self.best_next_shot(c.table_after, next_goal)

    def _verify(self, shots: tuple[PlannedShot, ...], choice: PlannedShot, candidate_of: dict,
                goal: ShotGoal, depth: int = 2) -> PlannedShot:
        """Perfect arm, shaky position or the last few shots: play the next `depth` shots for real
        (each planned in full, banks and kicks too) after the best few shots, and keep the one
        that gets furthest."""
        s = self.settings
        ranked = sorted((p for p in shots if p.two_ahead is not None), key=lambda p: p.score, reverse=True)
        ranked = [choice] + [p for p in ranked if p is not choice][: s.trust_rescue_finalists - 1]
        best, best_value = choice, -1.0
        for p in ranked:
            steps: list[tuple[TableState, PlannedShot]] = []
            c = candidate_of.get(id(p))
            if c is None:
                continue
            value = self._shots_that_follow(c.table_after, goal.next_goal(c.result, c.table_after), depth, steps)
            if value > best_value + 1e-9:
                best, best_value = p, value
            if value >= 2.0:  # all those shots follow (or the game is won): good enough
                if goal.shots_left is not None and depth >= goal.shots_left - 1:
                    self._known_finish += steps
                break
        self._verified = best_value
        return best

    def _shots_that_follow(self, table: TableState, goal: ShotGoal | None, depth: int = 2,
                           steps: list[tuple[TableState, PlannedShot]] | None = None) -> float:
        """How many of the next `depth` shots can really be played from here, scaled so that all
        of them (or the end of the game) is 2, plus a little for how good the first of them is.
        `steps`, if given, collects each table met and the shot played from it."""
        if goal is None:
            return 2.0
        nested = ShotPlanner(self.physics, replace(
            self.settings, wide_search_when_stuck=False, trust_verify_below=0.0, trust_play_out_last=0,
            trust_rescue_finalists=0))
        played, first_score = 0, 0.0
        while played < depth:
            plan = nested.plan_for(table, goal)
            if plan is None:
                break
            if steps is not None:
                steps.append((table, plan))
            first_score = first_score or plan.score
            played += 1
            if played == depth:
                break
            result = self.physics.simulate(table, plan.shot)
            table = goal.respot(result.final_table, result)
            goal = goal.next_goal(result, table) if goal.next_goal is not None else None
            if goal is None:
                return 2.0
        return 2.0 / depth * (played + 0.5 * first_score) if played else 0.0

    def _real_next_value(self, table: TableState, goal: ShotGoal | None) -> float:
        """Plan the next shot for real (any kind) from this table: 0 if nothing pots,
        else 0.2 + 0.8 x that plan's score (a real bank beats no shot at all)."""
        if goal is None:
            return 1.0
        s = self.settings
        nested = ShotPlanner(self.physics, replace(
            s, two_ahead_weight=0.0, wide_search_when_stuck=False,
            trust_simulation=s.trust_simulation or not s.push_out_wide))
        plan = nested.plan_for(table, goal)
        return 0.0 if plan is None else 0.2 + 0.8 * plan.score

    def best_next_shot(self, table: TableState, goal: ShotGoal) -> float:
        """Quick search for the shot `goal` asks for, from this table: the best
        (chance it goes in, with today's arm error) x (chance of potting the ball after).

        Direct pots only (banks and combinations count as 0 here), one perfect simulation each.
        """
        found = self._find_next_shot(table, goal)
        return found[0] if found else 0.0

    def _find_next_shot(self, table: TableState, goal: ShotGoal, good_enough: float = math.inf,
                        ) -> tuple[float, float, Shot, PotOption] | None:
        """best_next_shot's search: (its value, the chance the shot goes in, the shot, the pot).
        Stops at the first shot worth `good_enough`. None if nothing pots and leaves a pot."""
        s, game, u = self.settings, self.physics.table, self.settings.uncertainty
        pots = pot_geometry.all_pot_options(table, goal.targets, self.physics.pockets, game, self.windows)
        best, found = 0.0, None
        for pot in pots[: s.two_ahead_pots]:
            for speed in s.two_ahead_speeds or s.speeds:
                chance = pot_geometry.pot_option_chance(
                    pot, table, game, u.cue_arm.direction_deg, u.camera_error_m, self._at_speed(speed))
                if chance <= best:  # can't beat what we have, whatever position it leaves
                    continue
                direction = self._tune_aim(table, pot, Shot(pot.aim_direction_deg, speed))
                if direction is None:
                    continue
                for height in s.two_ahead_heights or s.heights:
                    try:
                        result = self.physics.simulate(table, Shot(direction, speed, height=height))
                    except ValueError:  # a rare numerical failure inside pooltool
                        continue
                    if result.unreliable or not goal.is_success(result, pot.pocket) \
                            or pot.potted_ball not in result.potted_ball_ids:
                        continue
                    if not goal.as_called(result, pot.potted_ball, pot.pocket):
                        continue
                    after = goal.respot(result.final_table, result)
                    then = self._next_position(after, goal.next_targets(result, after))
                    if chance * then > best:
                        best, found = chance * then, (chance * then, chance, Shot(direction, speed, height=height), pot)
                        if best >= good_enough:
                            return found
        return found

    def _next_shots_ahead(self, places: list[tuple[TableState, ShotGoal | None]]) -> None:
        """Let the simulator's helpers work through best_next_shot() for these tables first."""
        s, u = self.settings, self.settings.uncertainty
        aims = []
        for table, goal in places:
            if goal is None:
                continue
            pots = pot_geometry.all_pot_options(table, goal.targets, self.physics.pockets, self.physics.table, self.windows)
            for pot in pots[: s.two_ahead_pots]:
                if pot_geometry.pot_option_chance(pot, table, self.physics.table, u.cue_arm.direction_deg, u.camera_error_m) > 0:
                    aims += [(table, pot, Shot(pot.aim_direction_deg, speed)) for speed in s.two_ahead_speeds or s.speeds]
        self.physics.work_ahead_running(
            _tune_and_spin, [(s, *aim, s.two_ahead_heights or s.heights) for aim in aims])

    def _replays(self, table: TableState, shot: Shot, rng: random.Random, n: int) -> list[tuple[TableState, Shot]]:
        """`shot` played n times with today's error: (where the balls really were, what the arm really did)."""
        u = self.settings.uncertainty
        return [(u.add_camera_error(table, rng), u.cue_arm.add_to(shot, rng)) for _ in range(n)]

    def _replay_ahead(self, table: TableState, shots: list[Shot], rng: random.Random | None, n: int) -> None:
        """Let the simulator's helpers work through the replays of these shots first. rng: the one the
        stress tests are going to use, one after the other (left as it is); None: a fresh one each."""
        same_luck = random.Random()
        if rng is not None:
            same_luck.setstate(rng.getstate())
        jobs = []
        for shot in shots:
            jobs += self._replays(table, shot, random.Random(self.settings.random_seed) if rng is None else same_luck, n)
        self.physics.work_ahead(jobs)

    def _rescore(self, plan: "PlannedShot", two_ahead: float | None) -> "PlannedShot":
        """The score again, with the look-two-ahead value mixed into the position part."""
        if two_ahead is None:
            return plan
        s = self.settings
        ahead = s.three_ahead_weight if self._looks_three_ahead() else s.two_ahead_weight
        position = (1 - ahead) * plan.position_quality + ahead * two_ahead
        w = self._openness_weight
        position_value = (1 - w) * position + w * plan.table_openness
        score = plan.chance_of_potting * plan.chance_break_continues * (
            (1 - s.position_weight) + s.position_weight * position_value)
        return replace(plan, score=score, two_ahead=two_ahead)

    def _cushion_shots(self, table: TableState, goal: ShotGoal, have_direct_pot: bool) -> list[PotOption]:
        s, pockets, game = self.settings, self.physics.pockets, self.physics.table
        shots: list[PotOption] = []
        if s.banks_to_try:
            shots += pot_geometry.all_bank_options(table, goal.targets, pockets, game)[: s.banks_to_try]
        if s.kicks_to_try and not have_direct_pot:
            shots += pot_geometry.all_kick_options(table, goal.targets, pockets, game)[: s.kicks_to_try]
        if s.multi_cushion_shots_to_try and not have_direct_pot:
            shots += pot_geometry.all_multi_cushion_options(
                table, goal.targets, pockets, game, s.multi_cushion_max)[: s.multi_cushion_shots_to_try]
        return shots

    # ---- escaping a snooker -------------------------------------------------------------

    def plan_escape(self, table: TableState, goal: ShotGoal) -> PlannedShot | None:
        """No pot: just hit the ball on legally, off as many cushions as it takes (up to three).

        Routes come from the mirror method (escape_routes.py), easiest first. Each one is
        corrected in the simulator at every escape speed, then the shots that hit are
        replayed with arm and camera error. The choice is the one that hits the ball on
        most often; on a tie, fewer cushions, then the slower shot. None if no route hits.
        """
        s, game = self.settings, self.physics.table
        if not s.escapes_to_try:
            return None
        rng = random.Random(s.random_seed)
        fair = goal.is_fair_hit or self._default_fair_hit(goal)
        options = escape_routes.all_escape_options(
            table, sorted(goal.targets), self.physics.pockets, game, s.escape_max_cushions)[: s.escapes_to_try]

        best: tuple[tuple, PlannedShot] | None = None
        for option in options:
            for speed in s.escape_speeds:
                direction = self._tune_escape_aim(table, option, Shot(option.aim_direction_deg, speed))
                if direction is None:
                    continue
                shot = Shot(direction, speed)
                result = self._simulate(table, shot)
                if result is None or not fair(result):
                    continue
                chance = self._fair_hit_chance(table, shot, fair, rng)
                cue = game.cue_ball
                plan = PlannedShot(
                    shot=shot, target=result.first_ball_hit, pocket=-1, chance_of_potting=0.0,
                    position_quality=0.0, score=chance,
                    cue_ball_stops_at=result.final_table.positions.get(cue, result.cue_ball_path[-1]),
                    cue_ball_path=result.cue_ball_path, predicted_table=goal.respot(result.final_table, result),
                    kind="escape", cushion_points=option.cushion_points, chance_of_fair_hit=chance,
                )
                rank = (chance, -option.number_of_cushions, -speed)
                if best is None or rank > best[0]:
                    best = (rank, plan)
        return None if best is None else best[1]

    def _default_fair_hit(self, goal: ShotGoal):
        cue = self.physics.table.cue_ball

        def fair(result: ShotResult) -> bool:
            return (result.first_ball_hit in goal.targets
                    and cue in result.final_table.positions
                    and all(b in goal.targets for b in result.potted_ball_ids))
        return fair

    def _simulate(self, table: TableState, shot: Shot) -> ShotResult | None:
        try:
            return self.physics.simulate(table, shot)
        except ValueError:  # a rare numerical failure inside pooltool (see plan_push_out)
            return None

    def _tune_escape_aim(self, table: TableState, option: EscapeOption, shot: Shot) -> float | None:
        """Correct the mirror aim until the cue ball meets the target full ball."""
        return self._tune_cue_ball_onto(table, table.positions[option.target], option.target, shot)

    def _tune_cue_ball_onto(self, table: TableState, target: Position, ball: str, shot: Shot) -> float | None:
        """Correct the aim until the cue ball arrives at `target` and touches `ball` (secant method).

        `target` is the ball's centre (an escape: full ball) or a ghost ball (a kick).
        The error is how far to the side of `target` the cue ball arrives
        (escape_routes.cue_ball_miss_m), so it is measured on misses too. Returns the
        best direction found, or None if no simulation could be read.
        """
        s, d = self.settings, self.physics.table.ball_diameter
        tried_directions: list[float] = []
        errors: list[float] = []
        direction = shot.direction_deg
        for _ in range(s.escape_aim_tuning_attempts):
            result = self._simulate(table, replace(shot, direction_deg=direction))
            if result is None:
                break
            hit_at = table.positions.get(result.first_ball_hit) if result.first_ball_hit else None
            error = escape_routes.cue_ball_miss_m(result.cue_ball_path, target, hit_at, d)
            if error is None:
                break
            tried_directions.append(direction)
            errors.append(error)
            if abs(error) < s.escape_aim_good_enough_m and result.first_ball_hit == ball:
                break
            if len(errors) < 2 or errors[-1] == errors[-2]:
                direction += 0.1  # small nudge to learn how the error responds
            else:
                per_degree = (errors[-1] - errors[-2]) / (tried_directions[-1] - tried_directions[-2])
                step = -errors[-1] / per_degree
                direction += max(-3.0, min(3.0, step))  # a wild step usually means another route was found
        if not tried_directions:
            return None
        best = min(range(len(errors)), key=lambda i: abs(errors[i]))
        return tried_directions[best]

    def _fair_hit_chance(self, table: TableState, shot: Shot, fair, rng: random.Random) -> float:
        """Share of replays, with arm and camera error, that still hit the ball on legally."""
        s = self.settings
        replays = s.stress_test_replays
        if replays == 0:
            return 1.0
        hits = 0
        for _ in range(replays):
            result = self._simulate(s.uncertainty.add_camera_error(table, rng), s.uncertainty.cue_arm.add_to(shot, rng))
            hits += result is not None and fair(result)
        return hits / replays

    def plan_push_out(self, table: TableState, goal: ShotGoal) -> PlannedShot | None:
        """9-ball push out: roll the cue ball, touching nothing, to where the ball on is easiest.

        Tries directions all round and a few soft speeds; keeps the spot with the
        easiest pot of a target ball, if there is one. The plan's position_quality
        (and score) is how easy that pot is: its chance with today's arm error when
        position_from_chance is on, times the chance of potting the ball after it when
        looking two ahead.
        """
        s, cue = self.settings, self.physics.table.cue_ball
        wide = s.trust_simulation or s.push_out_wide
        # The wide search may also roll into balls (legal in a push out) and tries more
        # directions and speeds. With a perfect arm the simulation says exactly where all stop.
        directions = 48 if wide else 24
        speeds = (0.5, 0.8, 1.2, 1.7, 2.4, 3.2) if wide else (0.5, 0.8, 1.2, 1.7)
        spots: list[tuple[float, Shot, ShotResult]] = []
        no_pot_spots: list[tuple[float, Shot, ShotResult]] = []
        shots = [[Shot(360.0 / directions * k + 0.37, speed) for speed in speeds]  # off the exact axes: pooltool's solver can fail there
                 for k in range(directions)]
        self.physics.work_ahead([(table, shot) for group in shots for shot in group])
        for group in shots:
            for shot in group:
                try:
                    result = self.physics.simulate(table, shot)
                except ValueError:  # a rare numerical failure inside pooltool: skip this one
                    continue
                if result.potted_ball_ids or cue not in result.final_table.positions:
                    continue
                if result.cue_ball_hits and not wide:
                    continue
                ease = self._next_position(result.final_table, goal.targets)
                if ease > 0:
                    spots.append((ease, shot, result))
                else:
                    no_pot_spots.append((self._openness(result.final_table, goal), shot, result))
        spots.sort(key=lambda spot: spot[0], reverse=True)
        best_ease = 0.0
        if spots:
            best_ease, shot, result = spots[0]
            if self._looks_two_ahead(goal):
                # The easiest pot is no use if it leaves nothing on the ball after: look two
                # ahead from the best few spots, as for a pot.
                look_at = s.trust_two_ahead_finalists if s.trust_simulation else s.two_ahead_finalists
                self._next_shots_ahead([(r.final_table, goal) for _, _, r in spots[:look_at]])
                if wide and not s.trust_simulation:
                    self._replay_ahead(table, [sh for _, sh, _ in spots[:look_at]], None, PUSH_OUT_REPLAYS)
                looked = [(self.best_next_shot(r.final_table, goal) * self._push_out_holds_up(table, sh, ease, goal), sh, r)
                          for ease, sh, r in spots[:look_at]]
                best_ease, shot, result = max(looked, key=lambda spot: spot[0])
        if best_ease <= 0 and wide:
            # No spot leaves a direct pot with a ball after it: plan the shot for real (any
            # kind: pots, banks, kicks, combinations) from the best few spots, those with a
            # direct pot first, then those that leave the table most open.
            no_pot_spots.sort(key=lambda spot: spot[0], reverse=True)
            looked = [(self._real_next_value(r.final_table, goal), sh, r)
                      for _, sh, r in (spots + no_pot_spots)[: s.trust_rescue_finalists]]
            if looked:
                best_ease, shot, result = max(looked, key=lambda spot: spot[0])
        if best_ease <= 0:
            return None
        stop = result.final_table.positions[cue]
        return PlannedShot(shot=shot, target=cue, pocket=0, chance_of_potting=1.0, position_quality=best_ease,
                           score=best_ease, cue_ball_stops_at=stop, cue_ball_path=result.cue_ball_path,
                           predicted_table=result.final_table, push_out=True)

    def _push_out_holds_up(self, table: TableState, shot: Shot, ease: float, goal: ShotGoal) -> float:
        """The share of the push out's promise (`ease`, the chance of the pot it leaves) that is
        left on average when it is played with arm error. 1 when that isn't looked at."""
        s, cue = self.settings, self.physics.table.cue_ball
        if s.trust_simulation or not s.push_out_wide:
            return 1.0
        total = 0.0
        for seen, played in self._replays(table, shot, random.Random(s.random_seed), PUSH_OUT_REPLAYS):
            result = self.physics.simulate(seen, played)
            if cue in result.final_table.positions:
                total += self._next_position(result.final_table, goal.targets)
        return min(1.0, total / PUSH_OUT_REPLAYS / ease)

    def push_out_gain(self, table: TableState, goal: ShotGoal) -> float | None:
        """How much better a push out leaves things than playing from here: the quick
        two-ahead estimate (best_next_shot) after the push out minus from here.

        None when there is no push out, or the planner doesn't look two ahead (then the
        two numbers aren't comparable).
        """
        if not self._looks_two_ahead(goal):
            return None
        push = self.plan_push_out(table, goal)
        if push is None:
            return None
        self._next_shots_ahead([(table, goal)])
        here = self.best_next_shot(table, goal)
        if here <= 0 and (self.settings.trust_simulation or self.settings.push_out_wide):
            # judged on the same scale as a rescue push out
            here = self._real_next_value(table, goal)
        return push.score - here

    def _check_next_shot(self, plan: "PlannedShot", c: "_Candidate", goal: ShotGoal) -> "PlannedShot":
        next_targets = goal.next_targets(c.result, c.table_after)
        if next_targets is None or self._next_shot_exists(c.table_after, list(next_targets)):
            return plan
        return replace(plan, score=plan.score * self.settings.no_real_next_shot_factor)

    def _next_shot_exists(self, table: TableState, targets: list[str]) -> bool:
        """Can one of `targets` really be potted from here (perfect simulation, a few tries)?"""
        cue = self.physics.table.cue_ball
        pots = pot_geometry.all_pot_options(
            table, targets, self.physics.pockets, self.physics.table, self.windows)[:4]
        for pot in pots:
            for speed in (1.0, 2.0):
                direction = self._tune_aim(table, pot, Shot(pot.aim_direction_deg, speed))
                if direction is None:
                    continue
                result = self.physics.simulate(table, Shot(direction, speed))
                if pot.target in result.potted_ball_ids and cue not in result.potted_ball_ids:
                    return True
        return False

    def _tried(self, c: "_Candidate") -> TriedShot:
        return TriedShot(
            c.pot.target,
            c.pot.pocket,
            c.shot,
            c.result.cue_ball_path,
            c.table_after.positions.get(self.physics.table.cue_ball, c.result.cue_ball_path[-1]),
            c.position_value(self._openness_weight),
            c.splits,
        )

    # ---- step 2 and 3: tune the aim, try speeds and spins ----------------------------

    def _shots_that_pot(self, table: TableState, pots: list[PotOption], goal: ShotGoal) -> list[_Candidate]:
        s = self.settings
        shots = self._aimed_shots(table, pots, s.speeds, s.heights, s.sides)
        tried = (self._try_shot(table, pot, shot, goal) for pot, shot in shots)
        return [candidate for candidate in tried if candidate is not None]

    def _aimed_shots(self, table: TableState, pots: list[PotOption], speeds, heights, sides) -> list[tuple[PotOption, Shot]]:
        """Every speed and spin for these pots, with the aim tuned (once per pot and speed)."""
        aims = [(pot, Shot(pot.aim_direction_deg, speed)) for pot in pots for speed in speeds]
        self._tune_ahead([(table, pot, shot) for pot, shot in aims])
        shots = []
        for pot, shot in aims:
            direction = self._tune_aim(table, pot, shot)
            if direction is not None:
                shots += [(pot, Shot(direction, shot.speed, side=side, height=height)) for height in heights for side in sides]
        self.physics.work_ahead([(table, shot) for _, shot in shots])
        return shots

    def _tune_ahead(self, aims: list[tuple[TableState, PotOption, Shot]]) -> None:
        """Let the simulator's helpers (if it has any) work through these _tune_aim() calls first."""
        self.physics.work_ahead_running(_tune, [(self.settings, *aim) for aim in aims])

    def _split_shots(self, table: TableState, pots: list[PotOption], goal: ShotGoal) -> list[_Candidate]:
        """Wider search on the best pots, keeping only shots whose cue ball goes into the cluster."""
        s = self.settings
        shots = self._aimed_shots(table, pots, s.split_speeds, s.split_heights, s.split_sides)
        tried = (self._try_shot(table, pot, shot, goal) for pot, shot in shots)
        return [candidate for candidate in tried if candidate is not None and candidate.splits]

    def _tied_up_balls(self, table: TableState, goal: ShotGoal) -> frozenset[str]:
        """Balls still to clear that are touching (or nearly touching) another ball."""
        if goal.balls_to_clear is None:
            return frozenset()
        game = self.physics.table
        return frozenset(
            b
            for b in goal.balls_to_clear(table)
            if b in table.positions
            and ball_is_tied_up(table.positions[b], table.positions_except(b, game.cue_ball), game)
        )

    def _tune_aim(self, table: TableState, pot: PotOption, shot: Shot) -> float | None:
        """Adjust the shot's direction until the object ball leaves straight at the pocket.

        Each attempt simulates the shot and measures how far off the object ball's
        direction is. After two attempts we know roughly how much the error changes
        per degree of aim, and jump to where the error should be zero (the secant
        method). Returns the best direction found, or None if the cue ball misses
        the target entirely.
        """
        object_ball = table.positions[pot.target]
        pocket = self.physics.pockets[pot.pocket]
        heads_to = pot.target_heads_to or pocket
        wanted = pot_geometry.direction_deg(object_ball, heads_to)

        mouth = pot_geometry.pocket_mouth(pocket, self.physics.table)
        multi = len(pot.cushion_points) > 1
        route_length = sum(pot_geometry.distance(a, b) for a, b in
                           zip((object_ball, *pot.cushion_points), (*pot.cushion_points, mouth)))

        def aim_error(result: ShotResult) -> float | None:
            if result.first_ball_hit != pot.target or result.first_ball_hit_direction_deg is None:
                return None
            if pot.kind == "bank" and multi:
                # Off several cushions: how far to the side of the pocket's mouth the object
                # ball went, as an angle seen over the length of its route.
                miss = pot_geometry.path_miss_m([p for _, p, _ in result.first_ball_path], mouth)
                return None if miss is None else math.degrees(miss / max(route_length, 0.1))
            if pot.kind == "bank":  # judge the bounce, not the line to the mirror guess
                return pot_geometry.bank_aim_error_deg(result.first_ball_path, mouth)
            return pot_geometry.angle_between_deg(wanted, result.first_ball_hit_direction_deg)

        direction = shot.direction_deg
        if pot.kind == "kick" and multi:
            # The mirror guess off two or three cushions often misses the object ball
            # altogether, so first steer the cue ball onto the ghost ball, then fine-tune the cut.
            ghost = pot_geometry.ghost_ball_position(object_ball, heads_to, self.physics.table.ball_diameter)
            direction = self._tune_cue_ball_onto(table, ghost, pot.target, shot)
            if direction is None:
                return None

        tried_directions: list[float] = []
        errors: list[float] = []
        # A cushion between the cue and the pocket makes the first guess rougher: allow more tries.
        attempts = self.settings.aim_tuning_attempts + (3 if pot.kind in ("bank", "kick") else 0) + (3 if multi else 0)
        for _ in range(attempts):
            result = self.physics.simulate(table, replace(shot, direction_deg=direction))
            error = aim_error(result)
            if error is None:
                break
            tried_directions.append(direction)
            errors.append(error)
            if abs(error) < self.settings.aim_good_enough_deg:
                break

            if len(errors) < 2 or errors[-1] == errors[-2]:
                direction += 0.05  # small nudge to learn how the error responds
            else:
                error_per_degree = (errors[-1] - errors[-2]) / (tried_directions[-1] - tried_directions[-2])
                direction -= errors[-1] / error_per_degree

        if not tried_directions:
            return None
        best = min(range(len(errors)), key=lambda i: abs(errors[i]))
        return tried_directions[best]

    def _try_shot(self, table: TableState, pot: PotOption, shot: Shot, goal: ShotGoal) -> _Candidate | None:
        """Simulate the shot. If it does its job, score where the cue ball ends up."""
        result = self.physics.simulate(table, shot)
        if result.unreliable:  # works only through a simulator glitch
            return None
        if not goal.is_success(result, pot.pocket):
            return None
        if pot.potted_ball not in result.potted_ball_ids:
            return None  # a fluke on another ball: legal, but not the shot we are planning
        if not goal.as_called(result, pot.potted_ball, pot.pocket):
            return None

        table_after = goal.respot(result.final_table, result)
        next_targets = goal.next_targets(result, table_after)
        position = self._next_position(table_after, next_targets)
        splits = any(b in self._tied_up for b in result.cue_ball_hits[1:])
        return _Candidate(pot, shot, result, table_after, position, self._openness(table_after, goal), splits)

    def _next_position(self, table_after: TableState, next_targets) -> float:
        """How good the cue ball's position is for the next pot: its chance, or the rough ease score."""
        if self.windows is not None and self.settings.position_from_chance:
            u = self.settings.uncertainty
            return pot_geometry.next_pot_chance(table_after, next_targets, self.physics.pockets, self.physics.table,
                                                self.windows, u.cue_arm.direction_deg, u.camera_error_m,
                                                self._at_speed(SOFT_SPEED))
        return pot_geometry.next_pot_ease(table_after, next_targets, self.physics.pockets, self.physics.table,
                                          self.windows)

    def _at_speed(self, speed: float) -> float | None:
        """The cue speed to judge a pot at; None: judge it without (see PlannerSettings.full_pot_chance)."""
        return speed if self.settings.full_pot_chance else None

    def _openness(self, table_after: TableState, goal: ShotGoal) -> float:
        if goal.balls_to_clear is None:
            return 1.0
        return table_openness(table_after, goal.balls_to_clear(table_after), self.physics.pockets, self.physics.table)

    # ---- step 4 and 5: stress test the best and choose ---------------------------------

    def _pick_finalists(self, candidates: list[_Candidate], per_pot_option: int | None = None) -> list[_Candidate]:
        """The best-position shots of *every* pot option.

        Picking per pot option means a safe pot isn't dropped just because another
        pocket gives slightly better position.
        """
        w = self._openness_weight
        by_position = sorted(candidates, key=lambda c: c.position_value(w), reverse=True)
        picked: dict[tuple, int] = {}
        finalists = []
        for candidate in by_position:
            key = (candidate.pot.target, candidate.pot.combination_onto, candidate.pot.pocket, candidate.pot.kind,
                   candidate.pot.cushion_points or candidate.pot.cushion_point, candidate.splits)
            limit = (
                self.settings.split_finalists_per_pot_option
                if candidate.splits
                else per_pot_option or self.settings.stress_tests_per_pot_option
            )
            if picked.get(key, 0) < limit:
                picked[key] = picked.get(key, 0) + 1
                finalists.append(candidate)
        return finalists

    def _best_landings(self, table: TableState, candidates: list[_Candidate], goal: ShotGoal) -> list[_Candidate]:
        """The shots to stress test: those whose whole landing area is good (see landing_replays)."""
        s = self.settings
        if not s.landing_replays or s.trust_simulation:
            return self._pick_finalists(candidates)
        shortlist = self._pick_finalists(candidates, s.landing_per_pot_option)
        value = {id(c): c.position_value(self._openness_weight) * self._quick_chance(table, c.pot) for c in shortlist}
        shortlist = sorted(shortlist, key=lambda c: value[id(c)], reverse=True)[: s.landing_shortlist]
        # The same errors for every shot, so that luck doesn't decide between them.
        self._replay_ahead(table, [c.shot for c in shortlist], None, s.landing_replays)
        landed = [(self._stress_test(table, c, goal, random.Random(s.random_seed), s.landing_replays, retune=False).score, c)
                  for c in shortlist]
        landed.sort(key=lambda pair: pair[0], reverse=True)
        if s.refine_shots:
            landed = self._refine(table, landed, goal)
        return [c for _, c in landed[: s.landing_finalists]]

    def _refine(self, table: TableState, landed: list[tuple[float, _Candidate]], goal: ShotGoal,
                ) -> list[tuple[float, _Candidate]]:
        """Fine-tune the best few shots (see refine_shots). Returns `landed` with these replaced."""
        s = self.settings
        best = landed[: s.refine_shots]
        for round_number in range(s.refine_rounds):
            d_speed, d_height, d_side = (step / 2 ** round_number for step in s.refine_steps)
            tries = []
            for i, (_, c) in enumerate(best):
                shot = c.shot
                around = [replace(shot, speed=shot.speed * f) for f in (1 - d_speed, 1 / (1 - d_speed))]
                around += [replace(shot, height=shot.height + d) for d in (-d_height, d_height)]
                around += [replace(shot, side=shot.side + d) for d in (-d_side, d_side)]
                tries += [(i, c.pot, near) for near in around if math.hypot(near.height, near.side) <= 0.6]
            self._tune_ahead([(table, pot, near) for _, pot, near in tries])
            found = []
            for i, pot, near in tries:
                direction = self._tune_aim(table, pot, near)
                c = None if direction is None else self._try_shot(table, pot, replace(near, direction_deg=direction), goal)
                if c is not None:
                    found.append((i, c))
            self._replay_ahead(table, [c.shot for _, c in found], None, s.landing_replays)
            for i, c in found:
                score = self._stress_test(
                    table, c, goal, random.Random(s.random_seed), s.landing_replays, retune=False).score
                if score > best[i][0]:
                    best[i] = (score, c)
        return sorted(best + landed[s.refine_shots:], key=lambda pair: pair[0], reverse=True)

    def _quick_chance(self, table: TableState, pot: PotOption) -> float:
        """The chance of a direct pot from geometry alone (1 for kinds geometry can't judge)."""
        if pot.window_half_width_deg is None:
            return 1.0
        u = self.settings.uncertainty
        return pot_geometry.pot_option_chance(pot, table, self.physics.table, u.cue_arm.direction_deg, u.camera_error_m)

    def _retune(self, table: TableState, candidate: _Candidate, goal: ShotGoal) -> _Candidate:
        """Re-tune the aim for this exact speed and spin (spin changes the throw a little)."""
        direction = self._tune_aim(table, candidate.pot, candidate.shot)
        if direction is not None:
            retuned = self._try_shot(table, candidate.pot, replace(candidate.shot, direction_deg=direction), goal)
            candidate = retuned or candidate
        return candidate

    def _stress_test(
        self, table: TableState, candidate: _Candidate, goal: ShotGoal, rng: random.Random, replays: int | None = None,
        retune: bool = True,
    ) -> PlannedShot:
        s = self.settings
        replays = s.stress_test_replays if replays is None else replays
        if retune:
            candidate = self._retune(table, candidate, goal)

        # Replay with errors, and for every replay that goes in, look one shot ahead:
        # is there a next ball, how easy is it, how open is the table? Averaging over
        # the replays is what makes a pack split judgeable at all.
        went_in = 0
        next_ease_when_in: list[float] = []
        openness_when_in: list[float] = []
        continues = 0
        landings: list[tuple[Position, bool]] = []
        for table_as_seen, shot_as_played in self._replays(table, candidate.shot, rng, replays):
            result = self.physics.simulate(table_as_seen, shot_as_played)
            did_its_job = (goal.is_success(result, candidate.pot.pocket)
                           and goal.as_called(result, candidate.pot.potted_ball, candidate.pot.pocket))
            stop = result.final_table.positions.get(self.physics.table.cue_ball)
            if stop is not None:
                landings.append((stop, did_its_job))
            if not did_its_job:
                continue
            went_in += 1
            table_after = goal.respot(result.final_table, result)
            next_targets = goal.next_targets(result, table_after)
            ease = self._next_position(table_after, next_targets)
            continues += ease > 0
            next_ease_when_in.append(ease)
            openness_when_in.append(self._openness(table_after, goal))

        if replays == 0:  # no stress test: trust the one perfect simulation
            chance, carries_on = 1.0, float(candidate.position_quality > 0)
            position, openness = candidate.position_quality, candidate.openness
        elif went_in == 0:
            chance, carries_on, position, openness = 0.0, 0.0, 0.0, candidate.openness
        else:
            chance = went_in / replays
            carries_on = continues / went_in
            position = sum(next_ease_when_in) / went_in
            openness = sum(openness_when_in) / went_in

        w = self._openness_weight
        position_value = (1 - w) * position + w * openness
        score = chance * carries_on * ((1 - s.position_weight) + s.position_weight * position_value)
        return PlannedShot(
            shot=candidate.shot,
            target=candidate.pot.target,
            pocket=candidate.pot.pocket,
            chance_of_potting=chance,
            position_quality=position,
            score=score,
            cue_ball_stops_at=candidate.table_after.positions[self.physics.table.cue_ball],
            cue_ball_path=candidate.result.cue_ball_path,
            predicted_table=candidate.table_after,
            table_openness=openness,
            chance_break_continues=carries_on,
            splits_the_pack=candidate.splits,
            combination_onto=candidate.pot.combination_onto,
            kind=candidate.pot.kind,
            cushion_point=candidate.pot.cushion_point,
            drops_in=self._drops_in(candidate),
            potted_ball_path=self._potted_ball_path(table, candidate),
            landings=tuple(landings),
            cushion_points=candidate.pot.cushion_points,
        )

    def _drops_in(self, candidate: _Candidate) -> int:
        result = candidate.result
        return dict(zip(result.potted_ball_ids, result.pockets_entered))[candidate.pot.potted_ball]

    def _potted_ball_path(self, table: TableState, candidate: _Candidate) -> tuple[Position, ...]:
        ball = candidate.pot.potted_ball
        bounces = [where for what, where, _ in candidate.result.first_ball_path[1:] if what in ("cushion", "ball")]
        if candidate.result.first_ball_hit != ball:
            bounces = []  # a combination: only the first ball's bounces are known
        return (table.positions[ball], *bounces, self.physics.pockets[self._drops_in(candidate)])

