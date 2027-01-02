"""The same simulator, with helper programs that work ahead on the computer's other cores.

The planner simulates about a thousand shots for every shot it plays, one after the other. Most
of them are known in advance ("this pot, at 6 speeds and 9 spins"), so before it goes through
them it hands the whole list to the helpers. simulate() then finds the answers ready.

    physics = SimulatorWithHelpers(POOL_TABLE, helpers=5)
    physics.work_ahead([(table, shot), ...])     # optional: answers these on all cores
    physics.simulate(table, shot)                # always right, asked for ahead or not

The answers are the same as without helpers, whatever is or isn't asked for ahead: a shot that
wasn't is simply simulated on the spot. A plain PhysicsSimulator ignores work_ahead().
"""

import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

from mr147.game_table import GameTable
from mr147.interfaces.cue_arm import Shot
from mr147.physics.pooltool_adapter import PhysicsSimulator, ShotResult
from mr147.table_memory.table_state import TableState

MOST_ANSWERS_KEPT = 30_000  # about 60 MB
_simulator: PhysicsSimulator | None = None  # in a helper program: its own simulator


def usual_helpers() -> int:
    """One for each real core but one (each core counts double in os.cpu_count())."""
    return max(1, (os.cpu_count() or 2) // 2 - 1)


def _start_helper(table: GameTable) -> None:
    global _simulator
    _simulator = PhysicsSimulator(table)
    half = table.length / 4
    _simulator.simulate(TableState({table.cue_ball: (-half, 0.0), "1": (half, 0.0)}), Shot(0.5, 1.0))  # loads compiled code


class _Recorder:
    """A simulator that keeps every answer it gives."""

    def __init__(self, physics: PhysicsSimulator):
        self._physics, self.answers = physics, {}

    def __getattr__(self, name):
        return getattr(self._physics, name)

    def simulate(self, table: TableState, shot: Shot) -> ShotResult:
        try:
            answer = self._physics.simulate(table, shot)
        except ValueError as failure:  # a rare numerical failure inside pooltool
            self.answers[_key(table, shot)] = failure
            raise
        self.answers[_key(table, shot)] = answer
        return answer


def _key(table: TableState, shot: Shot) -> tuple:
    return tuple(table.positions.items()), shot  # the order of the balls can matter


def _simulate_all(jobs) -> dict:
    recorder = _Recorder(_simulator)
    for table, shot in jobs:
        try:
            recorder.simulate(table, shot)
        except ValueError:
            pass
    return recorder.answers


def _run_all(job) -> dict:
    function, list_of_arguments = job
    recorder = _Recorder(_simulator)
    for arguments in list_of_arguments:
        try:
            function(recorder, *arguments)
        except ValueError:
            pass
    return recorder.answers


class SimulatorWithHelpers(PhysicsSimulator):
    def __init__(self, table: GameTable, helpers: int | None = None):
        super().__init__(table)
        self.helpers = usual_helpers() if helpers is None else helpers
        self._answers: dict[tuple, ShotResult | ValueError] = {}
        self._pool: ProcessPoolExecutor | None = None
        self._start()

    def _start(self) -> None:
        """They start in the background; the first work_ahead() waits until they are up."""
        if self.helpers > 0:
            self._pool = ProcessPoolExecutor(
                self.helpers, multiprocessing.get_context("spawn"), _start_helper, (self.table,))
            self._pool.submit(os.getpid)  # the first job starts them all

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None

    def simulate(self, table: TableState, shot: Shot) -> ShotResult:
        answer = self._answers.get(_key(table, shot)) if self._answers else None
        if answer is None:
            return super().simulate(table, shot)
        if isinstance(answer, ValueError):
            raise answer
        return answer

    def work_ahead(self, jobs) -> None:
        """Simulate these (table, shot) pairs on all cores, ready for simulate()."""
        if self._pool is None:
            return
        fresh = {key: job for job in jobs if (key := _key(*job)) not in self._answers}
        self._collect(_simulate_all, list(fresh.values()), lambda part: part)

    def work_ahead_running(self, function, list_of_arguments) -> None:
        """Run function(simulator, *arguments) for each on all cores, and keep every shot simulated
        on the way. Then running it here takes no time. (function: importable by name.)"""
        if self._pool is None:
            return
        self._collect(_run_all, list(list_of_arguments), lambda part: (function, part))

    def _collect(self, work, jobs: list, pack) -> None:
        if len(jobs) < 4:  # not worth sending round
            return
        if len(self._answers) > MOST_ANSWERS_KEPT:
            self._answers.clear()
        # Small parts, so that no helper is left with all the long shots; this program waits.
        size = max(1, len(jobs) // (4 * self.helpers))
        parts = [pack(jobs[i:i + size]) for i in range(0, len(jobs), size)]
        try:
            for done in as_completed([self._pool.submit(work, part) for part in parts]):
                self._answers.update(done.result())
        except BrokenProcessPool:
            # One was killed, most likely because the computer ran out of memory. What is missing
            # is simulated on the spot; fewer helpers next time.
            self.close()
            self.helpers //= 2
            logging.warning("a helper program was killed: carrying on with %d", self.helpers)
            self._start()
