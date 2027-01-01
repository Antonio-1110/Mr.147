"""Play the benchmark: each starting table through the real robot loop, until the break ends.

The loop is the one the robot uses (SnookerRobot: look, plan, shoot, check) on the
simulated table, with the arm and camera error of the chosen level. Everything is
seeded by the table's seed, so two runs of the same code give the same numbers,
and two versions of the planner meet exactly the same tables and the same luck
until their choices differ.
"""

import json
import logging
import os
import platform
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

from mr147.benchmark.suite import ERROR_LEVELS, SUITES, Position, build_table, planner_settings
from mr147.snooker.balls import CUE_BALL, Colour

RESULTS_VERSION = 1


@dataclass
class ShotRecord:
    number: int
    ball_on: str
    kind: str  # "pot", "bank", "kick", "combination", ... (anything but "pot" is a fallback)
    cushions: int  # cushions on the planned route (0 for a plain pot)
    predicted_chance: float  # the planner's own chance of potting it
    predicted_position: float  # the planner's 0..1 position quality
    potted: bool  # exactly the ball on went in (the break carries on)
    position_error_mm: float | None  # planned vs real cue ball stop, when the shot potted
    plan_seconds: float


@dataclass
class FrameResult:
    position: str
    kind: str
    seed: int
    level: str
    score: int
    best_possible: int  # the score of a perfect clearance from this table
    cleared: bool
    ending: str  # "cleared", "missed", "wrong ball", "cue ball potted", "no plan", "max shots", "error: ..."
    seconds: float
    shots: list[ShotRecord] = field(default_factory=list)


class _TimedPlanner:
    """Wraps the planner: times each plan and keeps it, so the frame can be scored."""

    def __init__(self, planner):
        self.planner = planner
        self.last_plan = None
        self.last_seconds = 0.0

    def start_shot(self) -> None:
        self.last_plan, self.last_seconds = None, 0.0

    def plan(self, *args, **kwargs):  # what robots asked for before plan_for
        return self._timed(self.planner.plan, *args, **kwargs)

    def plan_for(self, *args, **kwargs):  # may be asked more than once for one shot
        return self._timed(self.planner.plan_for, *args, **kwargs)

    def _timed(self, ask, *args, **kwargs):
        started = time.perf_counter()
        self.last_plan = ask(*args, **kwargs)
        self.last_seconds += time.perf_counter() - started
        return self.last_plan

    def __getattr__(self, name):
        return getattr(self.planner, name)


def _cushions(plan) -> int:
    points = getattr(plan, "cushion_points", None)  # several-cushion routes (newer planners)
    if points:
        return len(points)
    return 1 if getattr(plan, "cushion_point", None) is not None else 0


def _distance_mm(a, b) -> float:
    return 1000 * ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def play_frame(position: Position, level_name: str, preset: str = "default", max_shots: int = 40,
               physics=None, start_table=None, planner=None) -> FrameResult:
    """Play one starting table until the break ends. Never raises: a crash is an ending too.

    `start_table` and `planner` replace the position's table and the preset's planner (for tests).
    """
    from mr147.physics import PhysicsSimulator
    from mr147.shot_planner import ShotPlanner
    from mr147.snooker.robot import NeedsHumanHelp, SnookerRobot
    from mr147.snooker.simulated_table import SimulatedTable

    physics = physics or PhysicsSimulator()
    level = ERROR_LEVELS[level_name]
    started = time.perf_counter()
    frame = FrameResult(position.name, position.kind, position.seed, level_name, 0, 0, False, "", 0.0)
    try:
        start_table = start_table or build_table(position, physics)
        table = SimulatedTable(start_table, physics, cue_arm_error=level.cue_arm,
                               camera_error_m=level.camera_mm / 1000, random_seed=position.seed)
        planner = _TimedPlanner(planner or ShotPlanner(physics, planner_settings(preset, level, position.seed)))
        robot = SnookerRobot(vision=table, cue_arm=table, planner=planner)
        # The robot may ask for several plans and play one of them: keep the one it plays.
        robot.on_plan = lambda _, plan: setattr(planner, "last_plan", plan)
        robot.look_at_table()
        frame.best_possible = robot.rules.best_possible_score()
        for number in range(1, max_shots + 1):
            ball_on = robot.rules.ball_on()
            planner.start_shot()
            table.last_result = None
            try:
                report = robot.play_one_shot()
            except NeedsHumanHelp:
                # The robot can't find the cue ball after the shot: it went in off.
                if planner.last_plan is None or table.last_result is None:
                    raise
                frame.shots.append(_record(number, ball_on, planner, potted=False, stop=None))
                frame.ending = _why_missed(table.last_result, ball_on)
                break
            plan = planner.last_plan
            if plan is None:
                frame.ending = "no plan" if report.plan is None and ball_on is not None else "cleared"
                break
            potted = not robot.rules.is_over or robot.rules.why_failed is None
            stop = table.last_result.final_table.positions.get(CUE_BALL.value)
            frame.shots.append(_record(number, ball_on, planner, potted, stop))
            if robot.rules.is_over:
                frame.ending = "cleared" if potted else _why_missed(table.last_result, ball_on)
                break
        else:
            frame.ending = "max shots"
        frame.score = robot.rules.score
        frame.cleared = frame.ending == "cleared"
    except Exception as e:  # noqa: BLE001 - a crash must not stop the whole benchmark
        frame.ending = f"error: {type(e).__name__}: {e}"[:200]
        frame.score = frame.score or 0
    frame.seconds = round(time.perf_counter() - started, 2)
    return frame


def _record(number: int, ball_on, planner: _TimedPlanner, potted: bool, stop) -> ShotRecord:
    plan = planner.last_plan
    return ShotRecord(
        number=number,
        ball_on=str(ball_on),
        kind=getattr(plan, "kind", "pot"),
        cushions=_cushions(plan),
        predicted_chance=round(plan.chance_of_potting, 4),
        predicted_position=round(plan.position_quality, 4),
        potted=potted,
        position_error_mm=round(_distance_mm(stop, plan.cue_ball_stops_at), 1) if potted and stop else None,
        plan_seconds=round(planner.last_seconds, 3),
    )


def _why_missed(result, ball_on: Colour) -> str:
    from mr147.snooker.balls import colour_of

    potted = [colour_of(b) for b in result.potted_ball_ids]
    if CUE_BALL in potted:
        return "cue ball potted"
    if not potted:
        return "missed"
    return "wrong ball"


# ---- a whole suite -----------------------------------------------------------------------

_worker_physics = None


def _work(job):
    global _worker_physics
    logging.disable(logging.CRITICAL)  # the robot's shot-by-shot log would drown the progress line
    if _worker_physics is None:
        from mr147.physics import PhysicsSimulator

        _worker_physics = PhysicsSimulator()
    position, level, preset, max_shots = job
    return play_frame(position, level, preset, max_shots, physics=_worker_physics)


def jobs_for(suite: str, levels: Iterable[str] | None = None,
             positions: Iterable[Position] | None = None) -> list[tuple[Position, str]]:
    spec = SUITES[suite]
    levels = tuple(levels) if levels else tuple(spec["levels"])
    positions = tuple(spec["positions"] if positions is None else positions)
    return [(p, lvl) for lvl in levels for p in positions]


def run(jobs: list[tuple[Position, str]], preset: str = "default", workers: int = 1, max_shots: int = 40,
        on_frame: Callable[[FrameResult, int, int], None] | None = None) -> list[FrameResult]:
    """Play every (position, level). Longest-looking frames first, so the workers finish together."""
    work = [(p, lvl, preset, max_shots) for p, lvl in jobs]
    work.sort(key=lambda j: (j[0].kind not in ("break_off", "open15"), j[1] != "perfect"))
    frames: list[FrameResult] = []
    if workers > 1:
        with Pool(workers) as pool:
            for frame in pool.imap_unordered(_work, work):
                frames.append(frame)
                if on_frame:
                    on_frame(frame, len(frames), len(work))
    else:
        for job in work:
            frames.append(_work(job))
            if on_frame:
                on_frame(frames[-1], len(frames), len(work))
    order = {(p.name, lvl): i for i, (p, lvl) in enumerate(jobs)}
    frames.sort(key=lambda f: order[(f.position, f.level)])
    return frames


# ---- results files -------------------------------------------------------------------------


def _git(*args: str) -> str:
    try:
        here = Path(__file__).resolve().parent
        return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def code_version() -> dict:
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"commit": _git("rev-parse", "--short", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "uncommitted_changes": bool(status)}


def write_results(path: Path, frames: list[FrameResult], *, suite: str, preset: str, max_shots: int,
                  wall_seconds: float, workers: int, label: str | None = None) -> dict:
    from mr147.benchmark.metrics import summarise

    try:
        from importlib.metadata import version

        pooltool_version = version("pooltool-billiards")
    except Exception:  # noqa: BLE001
        pooltool_version = "unknown"
    levels = sorted({f.level for f in frames})
    data = {
        "results_version": RESULTS_VERSION,
        "label": label or code_version()["branch"],
        "suite": suite,
        "planner_preset": preset,
        "max_shots": max_shots,
        "levels": {lvl: ERROR_LEVELS[lvl].as_dict() for lvl in levels},
        "code": code_version(),
        "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": {"python": platform.python_version(), "pooltool": pooltool_version,
                    "cpus": os.cpu_count(), "workers": workers},
        "wall_seconds": round(wall_seconds, 1),
        "summary": summarise(frames),
        "frames": [asdict(f) for f in frames],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))
    return data


def load_results(path: Path) -> dict:
    data = json.loads(Path(path).read_text())
    if data.get("results_version") != RESULTS_VERSION:
        raise ValueError(f"{path}: results version {data.get('results_version')}, expected {RESULTS_VERSION}")
    return data


def frames_from(data: dict) -> list[FrameResult]:
    frames = []
    for f in data["frames"]:
        shots = [ShotRecord(**s) for s in f["shots"]]
        frames.append(FrameResult(**{**f, "shots": shots}))
    return frames
