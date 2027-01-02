"""Watch the robot break and run out a pool rack on the simulated table.

    uv run python -m mr147.pool.play --game nine --seed 0
    uv run python -m mr147.pool.play --game eight --seed 3 --perfect-hardware
    uv run python -m mr147.pool.play --game ten --seed 0       # 10-ball, called shots, the 10 last
    uv run python -m mr147.pool.play --game chinese --seed 0   # Chinese 8-ball, on a Chinese table

Each game plays on its own kind of table (American 9-ball, 10-ball and 8-ball: wide pockets
with angled jaws; Chinese 8-ball: tight pockets with rounded jaws). --table picks another,
--pockets 85,90 sets measured pocket openings (mm).
    uv run python -m mr147.pool.play --racks 10          # summary over 10 racks
    uv run python -m mr147.pool.play --seed 0 --show-plans outputs/pool-plans.html
                                    # a web page with every shot considered, rack by rack

The whole robot, seeing like a person (head camera, no camera above the table), with a
replay page of the rack (table from above + what the camera saw, shot by shot):

    uv run python -m mr147.pool.play --seed 0 --camera rendered --replay outputs/rack0.html
    uv run python -m mr147.pool.play --seed 0 --camera models/pool.pt --reader models/pool-reader.pt --replay outputs/rack0.html

--camera simple    (default) balls reported straight from the simulator, a little off
--camera rendered  the head camera renders the table, a stand-in finder reads the boxes,
                   and the real vision code works out where the balls are
--camera FILE.pt   the same with your trained YOLO finder (needs `uv sync --extra train`)
"""

import argparse
from collections import Counter
import logging
import random
import time
from pathlib import Path

from mr147.physics import PhysicsSimulator, SimulatorWithHelpers
from mr147.physics.helpers import usual_helpers
from mr147.pool.break_repeat import RACK_ORDER_SEED
from mr147.pool.break_shot import GAMES as RULES
from mr147.pool.break_shot import LOOSEST_MIDDLE_POCKET_RACK, TEMPLATE_GAP, BreakPlanner, BreakSettings
from mr147.pool.chinese_eight_ball import BREAK_POINTS_NEEDED, break_points
from mr147.pool.robot import PoolRobot
from mr147.pool.simulated_table import SimulatedPoolTable
from mr147.pool.table import TABLES, with_pockets
from mr147.shot_planner import CueArmError, PlannerSettings, ShotPlanner, Uncertainty

# game -> (name for people, rules the robot plays by, the table it is played on)
GAMES = {
    "nine": ("9-ball", "nine", "american"),
    "ten": ("10-ball", "ten", "american"),
    "eight": ("8-ball", "eight", "american"),
    "chinese": ("Chinese 8-ball", "chinese", "chinese"),
}
# Games that play with PlannerSettings.forgiving when the arm is a little off. The standard
# test (mr147.benchmark.pool_suite) uses this too, so it always scores what the robot plays.
FORGIVING_GAMES = ("nine",)

NAMES = {"nine": range(1, 10), "ten": range(1, 11)}  # the balls a game uses, if not all 15


def wrong_ball_first(table: SimulatedPoolTable, shot_list: list[str]) -> str | None:
    """9-ball and 10-ball: did a shot really hit another ball than the lowest one first?

    The robot goes by what its camera saw. This checks its run against the simulator, so that
    a misread ball can't pass as a cleared rack. Push outs may hit anything.
    """
    for n, (lowest, hit) in enumerate(table.first_hits[1:]):  # [0] is the break
        if n < len(shot_list) and shot_list[n] != "push" and hit != lowest:
            return f"shot {n + 2} hit the {hit or 'cushion'} first, but the {lowest} was still on the table"
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", choices=tuple(GAMES), default="nine",
                        help="nine (American 9-ball), ten (10-ball), eight (American 8-ball) or chinese (Chinese 8-ball)")
    parser.add_argument("--table", choices=tuple(TABLES), help="table kind; default: the game's own")
    parser.add_argument("--pockets", metavar="CORNER,MIDDLE",
                        help="pocket openings in mm (gap between the jaws), e.g. 85,90 for a measured hall table; "
                             "default: the table kind's own")
    parser.add_argument("--seed", type=int, default=0, help="which rack to play (first one, with --racks)")
    parser.add_argument("--racks", type=int, default=1, help="play this many racks and print a summary")
    parser.add_argument("--aim-error-deg", type=float, default=0.03, help="cue arm aim error (1 sd)")
    parser.add_argument("--speed-error-pct", type=float, default=2.0, help="cue arm speed error (1 sd)")
    parser.add_argument("--camera-error-mm", type=float, default=None,
                        help="ball position error (1 sd); default 0.5, or 2.5 for the head camera with "
                             "--no-sharp (what each really gets in simulation), so the planner allows for it")
    parser.add_argument("--perfect-hardware", action="store_true", help="no arm or camera error at all")
    parser.add_argument("--trust-simulation", action=argparse.BooleanOptionalAction, default=True,
                        help="with --perfect-hardware: the planner knows its shots come true exactly, so it skips the "
                             "stress test and looks two ahead from many more shots; positions are still graded with "
                             "today's arm error (default on; --no-trust-simulation: plan as if error were zero)")
    parser.add_argument("--check-next-shot", action=argparse.BooleanOptionalAction, default=False,
                        help="check in the simulator that the next ball can really be potted (off: no gain seen in 24 racks)")
    parser.add_argument("--position-weight", type=float, default=None,
                        help="0..1: how much where the cue ball stops counts against the chance of potting")
    parser.add_argument("--forgiving", action=argparse.BooleanOptionalAction, default=None,
                        help="with arm error: pick shots whose whole landing area leaves an easy next pot, from more "
                             "speeds and side spins (default: on for 9-ball, the only game it was measured on; "
                             "never used with --perfect-hardware)")
    parser.add_argument("--helpers", type=int,
                        help="programs that help to simulate shots, for faster planning with the same choices "
                             "(default: one per core but one; 0 = none, e.g. when several of these run at once)")
    parser.add_argument("--quick", action="store_true", help="smaller search: faster but weaker")
    parser.add_argument("--camera", help="simple (default), rendered (default with --live), or a YOLO finder (.pt)")
    parser.add_argument("--reader", help="close-up number reader (.pt), with --camera FILE.pt")
    parser.add_argument("--ball-set", choices=("modern", "traditional"), default="modern", help="the hall's ball colours")
    parser.add_argument("--replay", type=Path, help="write a replay page of the rack (.html; one per rack with --racks)")
    parser.add_argument("--live", action="store_true",
                        help="watch the robot play as it happens, in your browser, with a button for a new rack; "
                             "includes --body and --keep-going-after-break")
    parser.add_argument("--body", action="store_true",
                        help="with --replay: the simulated two-armed robot swings the cue wherever it can reach, and the "
                             "page shows it in 3D (needs `uv sync --extra robot`)")
    parser.add_argument("--combinations", action=argparse.BooleanOptionalAction, default=True,
                        help="9-ball and 10-ball: also plan combination shots (default on)")
    parser.add_argument("--banks", action=argparse.BooleanOptionalAction, default=True,
                        help="also plan bank shots, and kicks when there is no direct pot (default on)")
    parser.add_argument("--aim-through-mouth", action=argparse.BooleanOptionalAction, default=True,
                        help="send object balls through the middle of the pocket opening (default on)")
    parser.add_argument("--position-from-chance", action=argparse.BooleanOptionalAction, default=True,
                        help="judge position by the chance of potting the next ball (default on)")
    parser.add_argument("--two-ahead-weight", type=float, default=None,
                        help="0..1: how much the ball after next counts when judging where the cue ball stops "
                             "(default 0.5; 0 = look one ball ahead only)")
    parser.add_argument("--push-out-if-better-by", type=float, default=0.1,
                        help="9-ball and 10-ball: right after the break, push out instead of a pot when the push out leaves a "
                             "pot this much likelier (default 0.1; a negative number: only when there is no pot)")
    parser.add_argument("--keep-going-after-break", action="store_true",
                        help="carry on whatever the break does (nothing drops, or a scratch: cue ball behind "
                             "the head string), to measure the run-out on its own")
    parser.add_argument("--safe-break", action="store_true",
                        help="choose the break that keeps the cue ball up and leaves a shot, dropped ball or not")
    parser.add_argument("--in-order", action="store_true",
                        help="9-ball and 10-ball: run every ball in order (only the ball on may drop, so no early 9 off a "
                             "combination; the break itself is not limited)")
    parser.add_argument("--side-rail-break", action="store_true",
                        help="break from beside a long rail to drop the wing ball (drops a ball about half "
                             "the time on a hand rack; the centre break about 62%%)")
    parser.add_argument("--middle-pocket-break", action=argparse.BooleanOptionalAction, default=None,
                        help="9-ball and 10-ball: break from the side to send the 1 into the middle pocket on the other "
                             "side (9-ball racks with the 9 on the foot spot). Needs a tight rack, so it is the default "
                             "unless --rack-gap is over 0.00005 or another break is asked for. The cue ball is put down "
                             "a little off (--place-error-mm) and the robot looks and re-aims. --no-middle-pocket-break: "
                             "a hand rack and the break for loose racks")
    parser.add_argument("--place-error-mm", type=float, default=None,
                        help="how far off the cue ball is put down for the break (1 sd); the robot then re-aims. "
                             "Default 2 with the middle pocket break, else 0")
    parser.add_argument("--display-break", action="store_true",
                        help="display mode: the rack is set up in the same order every time and the robot plays "
                             "the same break (break_shot.DISPLAY_BREAK) with no search, which only repeats with "
                             "--rack-gap 0.00003 (every ball touching); prints whether racks were "
                             "cleared with the same shots")
    parser.add_argument("--rack-gap", type=float, default=None,
                        help="metres between racked balls (0.00003 = balls touching, the default with the middle pocket break; "
                             "0.0005 = a hand rack, the default otherwise)")
    parser.add_argument("--show-plans", type=Path,
                        help="write a web page of every shot considered (.html; one page per rack with --racks)")
    parser.add_argument("--sharp", action=argparse.BooleanOptionalAction, default=True,
                        help="head camera: one look, then pictures while getting down, positions read off the "
                             "picture's edges (default); --no-sharp: looks from both ends, positions from the boxes")
    args = parser.parse_args(argv)
    if args.live:
        if args.replay or args.show_plans or args.racks > 1:
            parser.error("--live plays rack after rack by itself: leave out --replay, --show-plans and --racks")
        args.body = args.keep_going_after_break = True
    args.camera = args.camera or ("rendered" if args.live else "simple")
    if args.body and not args.live and (not args.replay or args.show_plans):
        parser.error("--body needs --replay or --live, and can't be combined with --show-plans")
    if args.side_rail_break and args.game != "nine":
        parser.error("--side-rail-break is a 9-ball break")
    other_break = args.side_rail_break or args.display_break or args.safe_break
    if args.middle_pocket_break and args.game not in ("nine", "ten"):
        parser.error("--middle-pocket-break is for 9-ball and 10-ball")
    if args.middle_pocket_break and other_break:
        parser.error("--middle-pocket-break is already a choice of break: drop the other break option")
    if args.middle_pocket_break is None:
        args.middle_pocket_break = (args.game in ("nine", "ten") and not other_break
                                    and (args.rack_gap is None or args.rack_gap <= LOOSEST_MIDDLE_POCKET_RACK))
    if args.rack_gap is None:
        args.rack_gap = TEMPLATE_GAP if args.middle_pocket_break else 0.0005
    logging.basicConfig(level=logging.INFO if args.racks == 1 else logging.WARNING, format="%(message)s")

    place_error_mm = args.place_error_mm
    if place_error_mm is None:
        place_error_mm = 2.0 if args.middle_pocket_break and not args.perfect_hardware else 0.0
    todays_arm = CueArmError(direction_deg=args.aim_error_deg, speed_fraction=args.speed_error_pct / 100, tip_offset=0.01)
    usual_camera_mm = 0.5 if args.camera == "simple" or args.sharp else 2.5
    camera_mm = args.camera_error_mm if args.camera_error_mm is not None else usual_camera_mm
    trust = args.perfect_hardware and args.trust_simulation
    if args.perfect_hardware:
        arm, camera_m = None, 0.0
    else:
        arm, camera_m = todays_arm, camera_mm / 1000
    # What the planner allows for: the real error, or with a perfect arm that it trusts,
    # today's error only to grade positions (it skips the stress test).
    plan_arm, plan_camera_m = (todays_arm, camera_mm / 1000) if trust else (arm or CueArmError(0, 0, 0), camera_m)

    name, rules, own_table = GAMES[args.game]
    game_table = TABLES[args.table or own_table]
    if args.pockets:
        corner_mm, middle_mm = (float(v) for v in args.pockets.split(","))
        game_table = with_pockets(game_table, corner_mm / 1000, middle_mm / 1000)
        name += f" ({corner_mm:g} mm corners, {middle_mm:g} mm middles)"
    helpers = usual_helpers() if args.helpers is None else args.helpers
    physics = SimulatorWithHelpers(game_table, helpers) if helpers > 0 else PhysicsSimulator(game_table)
    if args.table and args.table != own_table:
        name += f" on a {args.table} table"
    rack = RULES[rules][1]
    last_ball = {"nine": "9", "ten": "10"}.get(rules)
    results = []
    real_rules = 0  # Chinese 8-ball: cleared, and the break itself kept the turn
    renderer = None
    show, seeds = None, range(args.seed, args.seed + args.racks)
    if args.live:
        import webbrowser

        from mr147.pool.live import LiveShow, NewRackAsked, serve

        show = LiveShow(racks_before=int(time.time()))
        seeds = show.racks(args.seed)
        address = f"http://127.0.0.1:{serve(show).server_address[1]}/"
        print(f"live at {address}  (Ctrl+C to stop)")
        webbrowser.open(address)
    for seed in seeds:
        forgiving = args.game in FORGIVING_GAMES if args.forgiving is None else args.forgiving
        make_settings = PlannerSettings.forgiving if forgiving and not args.perfect_hardware else PlannerSettings
        settings = make_settings(
            uncertainty=Uncertainty(cue_arm=plan_arm, camera_error_m=plan_camera_m), random_seed=seed,
            trust_simulation=trust,
        )
        if args.quick:
            settings.pot_options_to_try, settings.speeds, settings.heights = 3, (1.0, 2.0), (-0.4, 0.0, 0.4)
            settings.stress_test_replays = 8
        if args.check_next_shot:
            settings.no_real_next_shot_factor = 0.3
        if args.position_weight is not None:
            settings.position_weight = args.position_weight
        if args.two_ahead_weight is not None:
            settings.two_ahead_weight = args.two_ahead_weight
        if not args.combinations:
            settings.combinations_to_try = 0
        settings.aim_through_mouth = args.aim_through_mouth
        settings.position_from_chance = args.position_from_chance
        if not args.banks:
            settings.banks_to_try = settings.kicks_to_try = 0
        order = random.Random(RACK_ORDER_SEED) if args.display_break and rules == "nine" else None
        rack_options = {"order": order} if order else {"nine_on_spot": True} if args.middle_pocket_break and rules == "nine" else {}
        start = rack(random.Random(seed), args.rack_gap, **rack_options)
        table = SimulatedPoolTable(
            start, physics, cue_arm_error=arm, camera_error_m=camera_m, random_seed=seed,
            break_place_error_m=place_error_mm / 1000,
        )
        planner, cue_arm, recorder = ShotPlanner(physics, settings), table, None
        vision, hand = table, table
        if args.camera != "simple":
            from mr147.pool.eyes import robot_eyes

            if renderer is None:  # one 3D renderer for all racks (Panda3D allows only one)
                from mr147.vision.scene import Renderer

                renderer = Renderer(1280, 720, seed=seed)
            vision = robot_eyes(table, args.camera, args.reader, args.ball_set, seed=seed, renderer=renderer,
                                game_table=physics.table, sharp=args.sharp, names_in_game=NAMES.get(rules))
        if args.show_plans:
            from mr147.shot_planner.plan_viewer import PlanRecorder

            recorder = PlanRecorder(physics, f"{name}, rack {seed}")
            planner, cue_arm = recorder.watch_planner(planner), recorder.watch_cue_arm(table)
        timeline = None
        if args.replay or show:
            from mr147.pool.replay import Timeline

            camera = "head camera" if args.camera != "simple" else "simple camera"
            timeline = Timeline(physics, f"Mr. 147 plays {name}: rack {seed}, {camera}", args.ball_set)
            planner, vision = timeline.watch_planner(planner), timeline.watch_eyes(vision)
            cue_arm = hand = timeline.watch_table(table) if cue_arm is table else cue_arm
            if args.body:
                body_arm = cue_arm = timeline.with_body(cue_arm, lambda table=table: table.true_table)
            if show:
                show.start(timeline)
        if rules == "chinese":  # one fixed break, legal under the heyball rules
            break_settings = BreakSettings(style="chinese", rack_gap=args.rack_gap)
        elif args.display_break:
            break_settings = BreakSettings(style="display")
        elif args.middle_pocket_break:
            nine = rules == "nine"
            break_settings = BreakSettings(aim_for="drop", style="middle_pocket" if nine else "ten_middle_pocket",
                                           nine_on_spot=nine, rack_gap=args.rack_gap)
        elif args.side_rail_break:
            break_settings = BreakSettings(aim_for="drop", style="side_rail")
        elif rules in ("nine", "ten") and not args.safe_break:
            break_settings = BreakSettings(style=f"{rules}_ball", rack_gap=args.rack_gap)
        else:
            break_settings = BreakSettings(aim_for="safe" if args.safe_break else "pot")
        break_planner = BreakPlanner(physics, rules, break_settings, cue_arm=arm)
        if timeline is not None:
            break_planner = timeline.watch_break_planner(break_planner)
        robot = PoolRobot(vision, cue_arm, hand, planner, rules, break_planner,
                          line_up=args.camera != "simple", keep_going_after_break=args.keep_going_after_break,
                          push_out_if_better_by=None if args.push_out_if_better_by < 0 else args.push_out_if_better_by,
                          in_order=args.in_order, re_aim_break=place_error_mm > 0)
        started = time.time()
        try:
            report = robot.run_rack(rng=random.Random(seed))
        except Exception as stop:
            if show and isinstance(stop, NewRackAsked):
                continue
            raise
        finally:
            if recorder is not None:
                page = args.show_plans
                if args.racks > 1:
                    page = page.with_name(f"{page.stem}-rack{seed}{page.suffix or '.html'}")
                print(f"shot plans: {recorder.write(page)}")
        if report.won and last_ball in table.true_table.positions:  # never let a vision mistake pass as a cleared rack
            report.won, report.note = False, f"robot thought the {last_ball} dropped, but it is still on the table"
        if report.won and rules in NAMES:
            foul = wrong_ball_first(table, report.shot_list)
            if foul:
                report.won, report.note = False, f"foul the robot didn't notice: {foul}"
        if timeline is not None:
            page = args.replay
            if page and args.racks > 1:
                page = page.with_name(f"{page.stem}-rack{seed}{page.suffix or '.html'}")
            summary = (f"Cleared: {report.balls_potted} balls in {report.shots} shots" if report.won
                       else f"Stopped after {report.balls_potted} balls in {report.shots} shots ({report.note})")
            if args.body:
                print(f"the robot's motors played {body_arm.reached} of {body_arm.shots} shots, and it acted out {body_arm.acted} more")
            if show:
                show.finish(summary)
            else:
                print(f"replay: {timeline.write(page, summary)}")
        results.append(report)
        points = break_points(table.first_result)
        real_rules += report.won and report.break_result == "potted" and points >= BREAK_POINTS_NEEDED
        print(
            f"rack {seed}: {'CLEARED' if report.won else 'stopped'}  {report.balls_potted} balls in "
            f"{report.shots} shots ({report.note}, {time.time() - started:.0f}s)  "
            f"break: {report.break_result}, {report.balls_on_break} down"
            + (f", {points} points{'' if points >= BREAK_POINTS_NEEDED else ' (illegal)'}" if rules == "chinese" else "")
            + (f"  shots: {' '.join(report.shot_list)}" if args.display_break else "")
        )
    if args.racks > 1:
        cleared = sum(r.won for r in results)
        print(f"\n{cleared} of {len(results)} racks cleared, {sum(r.balls_potted for r in results)} balls potted")
        breaks = Counter(r.break_result for r in results)
        print("breaks: " + ", ".join(f"{k} {v}" for k, v in sorted(breaks.items())))
        for kind in sorted(breaks):
            group = [r for r in results if r.break_result == kind]
            print(f"  after a {kind} break: {sum(r.won for r in group)} of {len(group)} cleared")
        if rules == "chinese":
            print(f"break and run under match rules (legal break that drops a ball, then cleared): {real_rules}")
        if args.display_break:
            ways = Counter(tuple(r.shot_list) for r in results if r.won)
            print(f"cleared in {len(ways)} different ways (shot orders); most common used {ways.most_common(1)[0][1] if ways else 0} times")
            for way, n in ways.most_common(5):
                print(f"  {n} x  {' '.join(way)}")


if __name__ == "__main__":
    main()
