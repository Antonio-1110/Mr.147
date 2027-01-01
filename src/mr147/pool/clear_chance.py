"""How likely is the robot to clear a rack? A finer measure than counting cleared racks.

    uv run python -m mr147.pool.clear_chance --seed 300 --racks 60 --workers 4
    uv run python -m mr147.pool.clear_chance --racks 60 --aim-error-deg 0.044 --no-forgiving

Counting cleared racks is very noisy: 60 racks can move by 3 or 4 on luck alone, and a rack
that ends on its second shot says nothing about the other seven. So here every rack is played
to the end. Each time the robot has chosen a shot, that shot is replayed many times to see how
often it does its job, and the rack carries on from one of the replays that did. Each replay
has fresh arm error, and puts the balls a camera error away from where the robot saw them
(where they could really be, as far as it can tell). Multiplying those shares gives the chance of clearing the whole rack. On average it
equals the share of racks the robot clears playing normally, with far less luck in it.

The break is left out (as with play --keep-going-after-break), and is the same for the same
seed whatever the planner does, so two planners can be compared rack by rack.
"""

import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from mr147.game_table import GameTable
from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator, ShotResult
from mr147.pool.break_shot import BreakPlanner, BreakSettings
from mr147.pool.layouts import nine_ball_rack
from mr147.pool.robot import PoolRobot
from mr147.pool.simulated_table import SimulatedPoolTable
from mr147.pool.table import POOL_TABLE, with_pockets
from mr147.shot_planner import CueArmError, PlannerSettings, ShotPlanner, Uncertainty


@dataclass(frozen=True)
class ShotChance:
    what: str  # "pot", "bank", "kick", "combination" or "push"
    chance: float  # share of the replays that did the job
    expected: float  # what the planner thought it would be
    thinking: float = 0.0  # seconds spent choosing it


@dataclass(frozen=True)
class RackChance:
    seed: int
    clears: float  # chance of clearing the rack from after the break
    note: str
    shots: list[ShotChance] = field(default_factory=list)
    seconds: float = 0.0


class ReplayedTable(SimulatedPoolTable):
    """A simulated table on which a shot only goes wrong if it always does.

    `play` tries the shot `replays` times around the table the robot saw, notes how often it
    did its job, and leaves the table as one of the good tries did. The break is played once.
    """

    def __init__(self, *args, replays: int = 100, **kwargs):
        super().__init__(*args, **kwargs)
        self.replays = replays
        self.shots: list[ShotChance] = []
        self._last_shot_ended = time.time()
        self._did_its_job: dict[Shot, tuple] = {}  # shot -> (plan, table seen, test of a result)

    def watch_planner(self, planner: ShotPlanner) -> ShotPlanner:
        """Remember what each planned shot was meant to do."""
        plan_for, plan_push_out = planner.plan_for, planner.plan_push_out

        def watched_plan_for(table, goal):
            plan = plan_for(table, goal)
            if plan is not None:
                self._did_its_job[plan.shot] = plan, table, lambda r: goal.is_success(r, plan.pocket) and goal.as_called(
                    r, plan.potted_ball, plan.pocket)
            return plan

        def watched_push_out(table, goal):
            plan = plan_push_out(table, goal)
            if plan is not None:
                self._did_its_job[plan.shot] = plan, table, lambda r: "white" not in r.potted_ball_ids
            return plan

        planner.plan_for, planner.plan_push_out = watched_plan_for, watched_push_out
        return planner

    def play(self, shot: Shot) -> None:
        if shot not in self._did_its_job:  # the break
            super().play(shot)
            self._last_shot_ended = time.time()
            return
        thinking = time.time() - self._last_shot_ended
        plan, seen, did_its_job = self._did_its_job[shot]
        arm = self.cue_arm_error or CueArmError(0, 0, 0)
        camera = Uncertainty(arm, self.camera_error_m)
        results: list[ShotResult] = [
            self.physics.simulate(camera.add_camera_error(seen, self.rng), arm.add_to(shot, self.rng))
            for _ in range(self.replays)]
        good = [r for r in results if did_its_job(r)]
        self.shots.append(ShotChance("push" if plan.push_out else plan.kind, len(good) / len(results),
                                     plan.chance_of_potting, thinking))
        self.last_result = self.rng.choice(good or results)
        self.true_table = self.last_result.final_table
        self.shots_played += 1
        self._last_shot_ended = time.time()


def rack_chance(seed: int, settings: PlannerSettings, replays: int = 100, game_table: GameTable = POOL_TABLE) -> RackChance:
    """The chance of clearing 9-ball rack `seed` from after the break, with the error in `settings`."""
    started = time.time()
    physics = PhysicsSimulator(game_table)
    arm = settings.uncertainty.cue_arm
    table = ReplayedTable(nine_ball_rack(random.Random(seed)), physics, cue_arm_error=arm,
                          camera_error_m=settings.uncertainty.camera_error_m, random_seed=seed, replays=replays)
    planner = table.watch_planner(ShotPlanner(physics, settings))
    breaks = BreakPlanner(physics, "nine", BreakSettings(style="nine_ball"), cue_arm=arm)
    robot = PoolRobot(table, table, table, planner, "nine", breaks, keep_going_after_break=True)
    report = robot.run_rack(rng=random.Random(seed))
    chance = math.prod(s.chance for s in table.shots) if report.won else 0.0
    return RackChance(seed, chance, report.note, table.shots, time.time() - started)


def _setting(text: str) -> tuple[str, object]:
    name, _, value = text.partition("=")
    if name not in PlannerSettings.__dataclass_fields__ or not value:
        raise argparse.ArgumentTypeError(f"{text!r} is not a planner setting, e.g. position_weight=1.0")
    return name, json.loads(value) if value[0] != "[" else tuple(json.loads(value))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="first rack")
    parser.add_argument("--racks", type=int, default=12)
    parser.add_argument("--replays", type=int, default=100, help="times each chosen shot is replayed")
    parser.add_argument("--aim-error-deg", type=float, default=0.03)
    parser.add_argument("--speed-error-pct", type=float, default=2.0)
    parser.add_argument("--camera-error-mm", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=1, help="racks played at the same time")
    parser.add_argument("--forgiving", action=argparse.BooleanOptionalAction, default=True,
                        help="PlannerSettings.forgiving, what 9-ball plays with (default), or the plain settings")
    parser.add_argument("--set", type=_setting, action="append", default=[], metavar="NAME=VALUE",
                        help="change a PlannerSettings value, e.g. position_weight=1.0 or speeds=[0.8,1.3]")
    parser.add_argument("--out", type=Path, help="also write every rack and shot here, one JSON line per rack")
    parser.add_argument("--pockets", type=lambda text: tuple(float(mm) / 1000 for mm in text.split(",")), metavar="C,M",
                        help="corner and middle pocket openings in mm, e.g. 101.6,114.3 for the pros' 4-inch tables")
    args = parser.parse_args(argv)

    error = Uncertainty(CueArmError(args.aim_error_deg, args.speed_error_pct / 100, 0.01), args.camera_error_mm / 1000)
    make_settings = PlannerSettings.forgiving if args.forgiving else PlannerSettings
    game_table = with_pockets(POOL_TABLE, *args.pockets) if args.pockets else POOL_TABLE
    racks: list[RackChance] = []
    with ProcessPoolExecutor(args.workers) as pool:
        waiting = [pool.submit(rack_chance, seed, make_settings(uncertainty=error, random_seed=seed, **dict(args.set)),
                               args.replays, game_table) for seed in range(args.seed, args.seed + args.racks)]
        for job in waiting:
            rack = job.result()
            racks.append(rack)
            print(f"rack {rack.seed}: {100 * rack.clears:3.0f}%  ({rack.note}, {rack.seconds:.0f}s)  "
                  + " ".join(f"{'' if s.what == 'pot' else s.what + ' '}{100 * s.chance:.0f}" for s in rack.shots), flush=True)
            if args.out:
                with args.out.open("a") as f:
                    f.write(json.dumps(asdict(rack)) + "\n")
    print(summary(racks))


def summary(racks: list[RackChance]) -> str:
    n = len(racks)
    mean = sum(r.clears for r in racks) / n
    spread = math.sqrt(sum((r.clears - mean) ** 2 for r in racks) / max(n - 1, 1) / n)
    shots = [s for r in racks for s in r.shots if s.what != "push"]
    easy = sum(s.chance >= 0.95 for s in shots) / max(len(shots), 1)
    hard = sum(s.chance < 0.8 for s in shots) / max(len(shots), 1)
    thinking = sorted(s.thinking for r in racks for s in r.shots) or [0.0]
    return (f"\nchance of clearing a rack: {100 * mean:.1f}% (+-{100 * spread:.1f}) over {n} racks\n"
            f"shots: average {100 * sum(s.chance for s in shots) / max(len(shots), 1):.1f}%, "
            f"{100 * easy:.0f}% of them at least 95% to do their job, {100 * hard:.0f}% under 80%\n"
            f"thinking time a shot: average {sum(thinking) / len(thinking):.1f} s, "
            f"9 in 10 within {thinking[int(0.9 * (len(thinking) - 1))]:.1f} s, longest {thinking[-1]:.1f} s")


if __name__ == "__main__":
    main()
