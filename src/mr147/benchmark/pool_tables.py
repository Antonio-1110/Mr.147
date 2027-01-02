"""The fixed tables of the pool test: how the balls lie after the break, for each game.

They are kept in pool_tables.json instead of being made from a seed each time. The break is so
sensitive that a new break, a changed simulator or just another computer would give other
tables, and then old and new scores could not be compared. Here a table stays the same table.

Two sets per game, 60 tables each:

    test      for the score. Don't tune a planner on these, or the score flatters it.
    practice  for trying things out while working on the planner.

How they were made (`python -m mr147.benchmark.pool_tables NEW_FILE`): the game's usual break with
today's arm error on a hand rack, whatever the break did. After a scratch the cue ball goes
behind the head string, as in `pool.play --keep-going-after-break`. Racks that the break itself won
(the 9 dropped) are left out, and so are those with a ball left standing inside a pocket. Never change the file once scores exist for it: make a new
version next to it and give the test a new name (pool_suite.STANDARD).
"""

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from mr147.game_table import GameTable
from mr147.physics import PhysicsSimulator
from mr147.pool.balls import ball_id
from mr147.pool.break_shot import GAMES as RULES
from mr147.pool.break_shot import BreakPlanner, BreakSettings
from mr147.pool.shot_goals import outcome_of
from mr147.pool.table import AMERICAN_TABLE, BALL_DIAMETER, CHINESE_TABLE, HEAD_SPOT, distance, is_on_table, respot_position
from mr147.shot_planner import CueArmError
from mr147.table_memory.table_state import TableState

FILE = Path(__file__).with_name("pool_tables.json")
SETS = ("test", "practice")
TABLES_PER_SET = 60
FIRST_SEED = {"test": 9000, "practice": 9500}  # racks no planner work had used (2027-01-01)
BREAK_ARM = CueArmError(0.03, 0.02, 0.01)

# game -> (name for people, its table, its usual break: BreakSettings.style)
POOL_GAMES: dict[str, tuple[str, GameTable, str]] = {
    "nine": ("9-ball", AMERICAN_TABLE, "nine_ball"),
    "ten": ("10-ball", AMERICAN_TABLE, "ten_ball"),
    "chinese": ("Chinese 8-ball", CHINESE_TABLE, "chinese"),
}


@dataclass(frozen=True)
class StartTable:
    game: str
    seed: int  # the rack it came from; also seeds the planner and the arm error
    scratched: bool  # cue ball in hand behind the head string
    table: TableState

    @property
    def name(self) -> str:
        return f"{self.game}-{self.seed}"


@cache
def _file() -> dict:
    return json.loads(FILE.read_text())


def start_tables(game: str, which: str = "test", count: int | None = None) -> list[StartTable]:
    """The first `count` fixed tables of a game (all of them by default)."""
    return [StartTable(game, t["seed"], t["scratched"], TableState({b: tuple(p) for b, p in t["balls"].items()}))
            for t in _file()[game][which][:count]]


def table_after_break(game: str, seed: int, physics: PhysicsSimulator) -> StartTable | None:
    """Rack, break once, and take the table as it lies. None if the break ended the game,
    or left a ball standing inside a pocket (the simulator can, on the Chinese table; a real one drops)."""
    rng = random.Random(seed)
    rack = RULES[game][1](rng, 0.0005)
    plan = BreakPlanner(physics, game, BreakSettings(style=POOL_GAMES[game][2]), cue_arm=BREAK_ARM).plan(rng)
    result = physics.simulate(rack.with_ball_at("white", plan.cue_ball), BREAK_ARM.add_to(plan.shot, rng))
    rules = RULES[game][0]()
    rules.play(outcome_of(result))
    if rules.is_over or result.unreliable:
        return None
    table = result.final_table
    if not all(is_on_table(p, slack=0.01) for p in table.positions.values()):
        return None
    for ball in rules.respot:
        table = table.with_ball_at(ball_id(ball), respot_position(list(table.positions.values())))
    scratched = "white" not in table.positions
    if scratched:  # somewhere free behind the head string; the robot then picks its own spot there
        x, y = HEAD_SPOT
        while any(distance((x, y), p) < 1.1 * BALL_DIAMETER for p in table.positions.values()):
            x -= 0.01
        table = table.with_ball_at("white", (x - 0.001, y))
    return StartTable(game, seed, scratched, table)


def _as_json(job: tuple[str, int]) -> dict | None:
    game, seed = job
    start = table_after_break(game, seed, PhysicsSimulator(POOL_GAMES[game][1]))
    if start is None:
        return None
    balls = {b: [round(v, 7) for v in p] for b, p in start.table.positions.items()}
    return {"seed": seed, "scratched": start.scratched, "balls": balls}


def make_tables(game: str, which: str, count: int = TABLES_PER_SET) -> list[dict]:
    first = FIRST_SEED[which]
    with ProcessPoolExecutor() as pool:  # a few racks to spare, for breaks that end the game
        made = pool.map(_as_json, [(game, seed) for seed in range(first, first + count + count // 4 + 2)])
        tables = [t for t in made if t is not None][:count]
    if len(tables) < count:
        raise RuntimeError(f"only {len(tables)} usable {game} tables")
    return tables


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path, help="where to write the new tables; must not exist yet")
    args = parser.parse_args(argv)
    if args.file.exists():
        parser.error(f"{args.file} exists: scores depend on it, so write a new file instead")
    games = {game: {which: make_tables(game, which) for which in SETS} for game in POOL_GAMES}
    lines = [f' "{g}": {{\n' + ",\n".join(f'  "{w}": [\n' + ",\n".join("   " + json.dumps(t) for t in tables) + "\n  ]"
                                           for w, tables in sets.items()) + "\n }" for g, sets in games.items()]
    args.file.write_text("{\n" + ",\n".join(lines) + "\n}\n")


if __name__ == "__main__":
    main()
