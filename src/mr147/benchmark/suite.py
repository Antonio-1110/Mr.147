"""What the benchmark plays: fixed starting tables, error levels and planner presets.

Every table is made from a seed, so the same name always gives the same table.
Never change a kind's recipe or a suite's list once results exist for it: old
results would no longer be comparable. Add a new kind or a new suite instead.

Kinds of table:

    break_off    15 reds after a simulated break-off: tied up, the real start of a 147
    open15       15 reds spread out, colours on their spots
    open6        6 reds spread out (a mid-frame table)
    break_off6   a break-off table with only 6 reds left, still in their clusters
                 and on the cushions (a harder mid-frame table)
    colours      no reds: clear the colours from their spots

Error levels (1 standard deviation; the planner is told the same numbers):

    perfect      no arm or camera error: what the planner can do in theory
    realistic    0.08 deg aim, 3% speed, 0.02 ball radii of tip, 1 mm camera
                 (the defaults of mr147.snooker.play)
    rough        twice that: how gracefully it gets worse
"""

import random
from dataclasses import asdict, dataclass

from mr147.shot_planner import pot_geometry
from mr147.shot_planner.shot_planner import PlannerSettings
from mr147.shot_planner.uncertainty import CueArmError, Uncertainty
from mr147.snooker.balls import Colour
from mr147.snooker.layouts import after_break_off, open_table
from mr147.table_memory.table_state import TableState

KINDS = ("break_off", "open15", "open6", "break_off6", "colours")


@dataclass(frozen=True)
class Position:
    kind: str
    seed: int

    @property
    def name(self) -> str:
        return f"{self.kind}-{self.seed}"


def build_table(position: Position, physics) -> TableState:
    """The starting table for `position`. Same position, same table, every time."""
    kind, seed = position.kind, position.seed
    if kind == "break_off":
        return after_break_off(random.Random(seed), physics)
    if kind == "open15":
        return open_table(random.Random(seed), 15)
    if kind == "open6":
        return open_table(random.Random(seed), 6)
    if kind == "colours":
        return open_table(random.Random(seed), 0)
    if kind == "break_off6":
        return _thinned_break_off(seed, physics, reds_left=6)
    raise ValueError(f"unknown kind of table: {kind!r} (known: {', '.join(KINDS)})")


def _thinned_break_off(seed: int, physics, reds_left: int) -> TableState:
    """A break-off table with most reds taken away; at least one red left can be potted."""
    table = after_break_off(random.Random(seed), physics)
    reds = table.ball_ids(Colour.RED)
    rng = random.Random(seed + 7_919)
    for _ in range(200):
        keep = set(rng.sample(reds, reds_left))
        thinned = TableState({b: p for b, p in table.positions.items() if b in keep or not b.startswith("red")})
        if pot_geometry.all_pot_options(thinned, Colour.RED, physics.pockets):
            return thinned
    raise RuntimeError(f"no pottable red left in break_off6-{seed}")


def _positions(per_kind: int, first_seed: int = 0) -> tuple[Position, ...]:
    return tuple(Position(kind, first_seed + i) for kind in KINDS for i in range(per_kind))


# Quick: 10 tables x 2 levels, after every change (about 10 minutes on 4 cores).
# Full: 30 tables x 3 levels, before merging (about 45 minutes on 4 cores).
SUITES: dict[str, dict] = {
    "quick": {"positions": _positions(2), "levels": ("perfect", "realistic")},
    "full": {"positions": _positions(6), "levels": ("perfect", "realistic", "rough")},
}


@dataclass(frozen=True)
class ErrorLevel:
    aim_deg: float
    speed_fraction: float
    tip_offset: float
    camera_mm: float

    @property
    def cue_arm(self) -> CueArmError | None:
        if self.aim_deg == self.speed_fraction == self.tip_offset == 0:
            return None
        return CueArmError(self.aim_deg, self.speed_fraction, self.tip_offset)

    @property
    def uncertainty(self) -> Uncertainty:
        return Uncertainty(self.cue_arm or CueArmError(0, 0, 0), self.camera_mm / 1000)

    def as_dict(self) -> dict:
        return asdict(self)


ERROR_LEVELS = {
    "perfect": ErrorLevel(0.0, 0.0, 0.0, 0.0),
    "realistic": ErrorLevel(0.08, 0.03, 0.02, 1.0),
    "rough": ErrorLevel(0.16, 0.06, 0.04, 2.0),
}


def planner_settings(preset: str, level: ErrorLevel, seed: int) -> PlannerSettings:
    """The planner as the robot would use it, told how precise the hardware is."""
    settings = PlannerSettings(uncertainty=level.uncertainty, random_seed=seed)
    if preset == "default":
        return settings
    if preset == "quick":  # the same as `mr147.snooker.play --quick`
        settings.pot_options_to_try = 3
        settings.speeds = (1.0, 2.0)
        settings.heights = (-0.4, 0.0, 0.4)
        settings.stress_test_replays = 8
        return settings
    if preset == "tiny":  # only for the benchmark's own tests: weak, but fast
        settings.pot_options_to_try = 2
        settings.speeds = (1.0, 2.0)
        settings.heights = (0.0,)
        settings.stress_test_replays = 0
        settings.banks_to_try = settings.kicks_to_try = 0
        return settings
    raise ValueError(f"unknown planner preset: {preset!r} (known: {', '.join(PLANNER_PRESETS)})")


PLANNER_PRESETS = ("default", "quick", "tiny")
