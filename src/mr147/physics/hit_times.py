"""When does a ball reach something? The first time pooltool's quartic hits zero, never missed.

pooltool finds when a ball meets another ball, a rounded cushion end or a pocket by solving a
quartic (distance squared minus reach squared, against time) with a closed-form formula in
complex numbers. Rounding sometimes gives a real answer a tiny imaginary part, about 1e-7;
pooltool then takes it for "they never meet", and the ball rolls straight through.

Here the same quartic is solved in ordinary real numbers, where a meeting is simply a change
of sign, so there is nothing to misjudge. Importing this module also puts the solver into
pooltool's own loop, which plays the breaks and the animations.
"""

import numpy as np
from numba import jit
from pooltool.evolution.event_based import simulate as pt_loop

LONGEST = 1000.0  # seconds; no ball rolls anywhere near this long


@jit(nopython=True, cache=True)
def _value(p, degree, t):
    v = 0.0
    for i in range(degree + 1):
        v = v * t + p[i]
    return v


@jit(nopython=True, cache=True)
def _crossing(p, slope, degree, lo, hi):
    """Where p changes sign between lo and hi: Newton steps, halving when one would leave the gap."""
    below = _value(p, degree, lo) < 0
    t = 0.5 * (lo + hi)
    for _ in range(200):
        v = _value(p, degree, t)
        if (v < 0) == below:
            lo = t
        else:
            hi = t
        grade = _value(slope, degree - 1, t)
        step = t - v / grade if grade != 0 else lo
        if abs(step - t) <= 1e-15 * t:
            return t
        if not lo < step < hi:
            step = 0.5 * (lo + hi)
            if step <= lo or step >= hi:
                return hi
        t = step
    return t


@jit(nopython=True, cache=True)
def first_real_root(coeffs) -> float:
    """The smallest real root >= 0 of a quartic (highest power first), inf if there is none.

    A polynomial only turns round where its slope is zero, so between two such points it
    crosses zero once or not at all. Start from the straight line and work up to the quartic.
    """
    if not np.isfinite(coeffs[4]):
        return np.inf  # pooltool's way of saying the ball isn't moving
    if coeffs[4] == 0:
        return 0.0
    slopes = np.zeros((5, 5))  # slopes[n]: the polynomial of degree n
    for i in range(5):
        slopes[4, i] = coeffs[i]
    for n in range(4, 1, -1):
        for i in range(n):
            slopes[n - 1, i] = slopes[n, i] * (n - i)
    turns, found = np.zeros(6), np.zeros(6)
    turns[1] = LONGEST
    count = 2
    for n in range(1, 5):
        k = 1
        lo_below = _value(slopes[n], n, 0.0) < 0
        for i in range(1, count):
            hi_below = _value(slopes[n], n, turns[i]) < 0
            if lo_below != hi_below:
                if n == 1:
                    found[k] = -slopes[1, 1] / slopes[1, 0]
                else:
                    found[k] = _crossing(slopes[n], slopes[n - 1], n, turns[i - 1], turns[i])
                if n == 4:
                    return found[k]
                k += 1
            lo_below = hi_below
        found[k] = LONGEST
        turns, found = found, turns
        turns[0] = 0.0
        count = k + 1
    return np.inf


@jit(nopython=True, cache=True)
def _first_real_roots(ps):
    times = np.empty(len(ps))
    for i in range(len(ps)):
        times[i] = first_real_root(ps[i])
    return times


def solve_quartics(ps, solver=None):
    """Stands in for pooltool.ptmath.roots.quartic.solve_quartics."""
    return _first_real_roots(np.asarray(ps, dtype=np.float64))


pt_loop.solve_quartics = solve_quartics
