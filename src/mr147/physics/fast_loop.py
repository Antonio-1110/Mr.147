"""pooltool's simulation loop, made faster: the same physics and the same results, about 3x quicker.

pooltool works out when each ball will next hit a cushion, a jaw, a pocket or another ball
one Python call at a time, and walks its whole list of saved times after every event. Here
that work is done in compiled code, a ball at a time, using pooltool's own formulas. What a
collision does to the balls is still pooltool's own code.

The one thing left out is each ball's history, which only animations need
(PhysicsSimulator.simulate_motion uses pooltool's own loop for those).
tests/test_fast_loop.py checks that both loops agree exactly.
"""

import numpy as np
import pooltool as pt
from numba import jit
from pooltool import constants as const
from pooltool.evolution.event_based import simulate as pt_loop
from pooltool.evolution.event_based import solve
from pooltool.evolution.event_based.cache import _next_transition
from pooltool.objects.ball.datatypes import BallState
from pooltool.physics.evolve import evolve_ball_motion
from pooltool.ptmath.roots.quartic import _solve


class TableShape:
    """A pooltool table's cushions and pockets as plain arrays."""

    def __init__(self, table: "pt.Table"):
        self.circular = list(table.cushion_segments.circular.values())
        self.linear = list(table.cushion_segments.linear.values())
        self.pockets = list(table.pockets.values())
        self.arcs = np.array([[c.a, c.b, c.radius] for c in self.circular], dtype=np.float64).reshape(-1, 3)
        self.holes = np.array([[p.a, p.b, p.radius] for p in self.pockets], dtype=np.float64).reshape(-1, 3)
        self.lines = np.array([[s.lx, s.ly, s.l0] for s in self.linear], dtype=np.float64).reshape(-1, 3)
        self.line_ends = np.array([[s.p1, s.p2] for s in self.linear], dtype=np.float64).reshape(-1, 2, 3)
        self.line_sides = np.array([int(s.direction) for s in self.linear], dtype=np.int64)


@jit(nopython=True, cache=True)
def _moves(s: int) -> bool:
    return s == const.sliding or s == const.rolling


@jit(nopython=True, cache=True)
def _first_real_root(coeffs) -> float:
    """The smallest real root >= 0 (inf if none), judged as pooltool's get_real_positive_smallest_roots."""
    p = np.empty(5, dtype=np.complex128)
    for i in range(5):
        p[i] = coeffs[i]
    best = np.inf
    for root in _solve(p)[0]:
        real, imag = root.real, abs(root.imag)
        if not real >= 0.0:
            continue
        if real > 1e-3:
            is_real = imag < 1e-9
        elif real > 0:
            is_real = imag / real < 1e-3
        else:
            is_real = imag == 0
        if is_real and real < best:
            best = real
    return best


@jit(nopython=True, cache=True)
def _next_hits(rvw, s, now, mu, m, g, R, arcs, lines, line_ends, line_sides, holes, times, which):
    """When one ball next meets a jaw (0), a cushion (1) and a pocket (2), and which one."""
    times[:] = np.inf
    which[:] = 0
    if not _moves(s):
        return
    for k in range(len(arcs)):
        t = now + _first_real_root(solve.ball_circular_cushion_collision_coeffs(
            rvw, s, arcs[k, 0], arcs[k, 1], arcs[k, 2], mu, m, g, R))
        if t < times[0]:
            times[0], which[0] = t, k
    for k in range(len(lines)):
        t = now + solve.ball_linear_cushion_collision_time(
            rvw, s, lines[k, 0], lines[k, 1], lines[k, 2], line_ends[k, 0], line_ends[k, 1], line_sides[k], mu, m, g, R)
        if t < times[1]:
            times[1], which[1] = t, k
    for k in range(len(holes)):
        t = now + _first_real_root(solve.ball_pocket_collision_coeffs(
            rvw, s, holes[k, 0], holes[k, 1], holes[k, 2], mu, m, g, R))
        if t < times[2]:
            times[2], which[2] = t, k


@jit(nopython=True, cache=True)
def _next_meetings(i, rvws, states, now, u_s, u_r, m, g, R, meet):
    """When ball `i` next meets each other ball (kept in meet[low, high])."""
    for j in range(len(states)):
        if j == i:
            continue
        a, b = min(i, j), max(i, j)
        sa, sb = states[a], states[b]
        meet[a, b] = np.inf
        if sa == const.pocketed or sb == const.pocketed or not (_moves(sa) or _moves(sb)):
            continue
        gap = rvws[a, 0] - rvws[b, 0]
        if np.sqrt(gap[0] ** 2 + gap[1] ** 2 + gap[2] ** 2) < R + R:
            continue  # already touching: pooltool ignores the pair until one of them changes
        meet[a, b] = now + _first_real_root(solve.ball_ball_collision_coeffs(
            rvws[a], rvws[b], sa, sb, u_s if sa == const.sliding else u_r, u_s if sb == const.sliding else u_r,
            m, m, g, g, R))


@jit(nopython=True, cache=True)
def _roll_on(rvws, states, dt, R, m, u_s, u_sp, u_r, g):
    for i in range(len(states)):
        s = states[i]
        if s != const.stationary and s != const.pocketed:
            rvws[i] = evolve_ball_motion(s, rvws[i].copy(), R, m, u_s, u_sp, u_r, g, dt)[0]


def _first(times: np.ndarray) -> tuple[float, int]:
    k = int(times.argmin())
    return float(times.flat[k]), k


def simulate(system: "pt.System", shape: TableShape, max_events: int) -> None:
    """pt.simulate(system, inplace=True, max_events=max_events), without the ball histories.

    Every ball must have the same size, weight and friction.
    """
    engine = pt_loop.DEFAULT_ENGINE
    balls = list(system.balls.values())
    index = {ball.id: i for i, ball in enumerate(balls)}
    p = balls[0].params
    R, m, u_s, u_sp, u_r, g = (float(v) for v in (p.R, p.m, p.u_s, p.u_sp, p.u_r, p.g))
    system.reset_history()
    system.events.append(pt.events.null_event(time=0))
    strike = pt.events.stick_ball_collision(
        stick=system.cue, ball=system.balls[system.cue.cue_ball_id], time=0, set_initial=True)
    engine.resolver.resolve(system, strike)
    system.events.append(strike)

    n = len(balls)
    rvws = np.array([b.state.rvw for b in balls], dtype=np.float64)
    states = np.array([b.state.s for b in balls], dtype=np.int64)
    changes = [_next_transition(b) for b in balls]  # sliding -> rolling -> ... -> stopped
    change_at = np.array([c.time for c in changes], dtype=np.float64)
    hits, hit_what = np.full((n, 3), np.inf), np.zeros((n, 3), dtype=np.int64)
    meet = np.full((n, n), np.inf)
    now, touched = 0.0, range(n)
    steps = 0
    while True:
        for i in touched:
            mu = u_s if states[i] == const.sliding else u_r
            _next_hits(rvws[i], states[i], now, mu, m, g, R, shape.arcs, shape.lines, shape.line_ends, shape.line_sides,
                       shape.holes, hits[i], hit_what[i])
            _next_meetings(i, rvws, states, now, u_s, u_r, m, g, R, meet)

        # The earliest event; on a tie the first kind in pooltool's own order.
        kind, (time, k) = "change", _first(change_at)
        for other, times in (("ball", meet), ("jaw", hits[:, 0]), ("cushion", hits[:, 1]), ("pocket", hits[:, 2])):
            t, at = _first(times)
            if t < time:
                kind, time, k = other, t, at
        if time == np.inf:
            system.events.append(pt.events.null_event(time=now))
            break
        if kind == "change":
            touched, event = (k,), changes[k]
        elif kind == "ball":
            touched = divmod(k, n)
            event = pt.events.ball_ball_collision(balls[touched[0]], balls[touched[1]], time)
        else:
            touched = (k,)
            if kind == "jaw":
                event = pt.events.ball_circular_cushion_collision(balls[k], shape.circular[hit_what[k, 0]], time)
            elif kind == "cushion":
                event = pt.events.ball_linear_cushion_collision(balls[k], shape.linear[hit_what[k, 1]], time)
            else:
                event = pt.events.ball_pocket_collision(balls[k], shape.pockets[hit_what[k, 2]], time)

        _roll_on(rvws, states, time - now, R, m, u_s, u_sp, u_r, g)
        now = time
        for i in touched:
            balls[i].state = BallState(rvws[i].copy(), states[i], now)
        engine.resolver.resolve(system, event)
        for i in touched:
            rvws[i], states[i] = balls[i].state.rvw, balls[i].state.s
            changes[i] = _next_transition(balls[i])
            change_at[i] = changes[i].time
        system.events.append(event)
        if max_events > 0 and steps > max_events:
            for i, ball in enumerate(balls):
                ball.state = BallState(rvws[i].copy(), states[i], now)
            system.t = now
            system.stop_balls()
            return
        steps += 1

    for i, ball in enumerate(balls):
        ball.state = BallState(rvws[i].copy(), states[i], now)
    system.t = now
