"""The first few thousandths of a second of a break: all the racked balls pushing on each other at once.

pooltool settles collisions one pair at a time, each in zero time. That is right for
two balls, but wrong for a rack. Two pool balls stay in contact for about 0.2 ms and
squash by up to a millimetre at break speed, which is more than the gaps in a rack, so on
a real break the push goes through many balls at the same time. One pair at a time
spreads a rack wrongly: on American tables, 8-ball breaks that drop a ball without a
scratch came out near 30% whatever the pocket size, where professionals get 37-47% on 4
inch corners and about 50-57% on 4.25 inch ones with a triangle rack
(drdavepoolinfo.com/faq/break/stats). With this model: 47% and 52%, with nothing tuned.

So the balls are elastic spheres here (Hertz contact) and Newton's equations are stepped
through in tiny time steps until they have let go of each other. pooltool plays the rest.

  force along the line of centres   k x squash^1.5, plus damping set so that two balls
                                    bounce with pooltool's own restitution (e_b)
  friction between the balls        pooltool's own speed-dependent friction (Alciatore)
  cloth friction                    left out: it changes speeds by under 1 cm/s in 4 ms
"""

import math
from functools import lru_cache

import numpy as np
from numba import njit

# Phenolic resin balls. The result hardly depends on the stiffness (0.3x and 3x: same pot rate).
YOUNGS_MODULUS = 5.84e9  # Pa
POISSON_RATIO = 0.34

TIME_STEP = 2e-6  # seconds; a contact lasts about 100 of these
SHORTEST = 4e-3  # follow the balls at least this long, then until none touch
LONGEST = 50e-3


def push_apart(positions, velocities, spins, radius: float, mass: float, restitution: float,
               half_length: float, half_width: float, centre: tuple[float, float]) -> float:
    """Move the balls (arrays of n x 3, changed in place) from first contact until they let go.

    Positions are in pooltool's coordinates: x across the table, y along it; `centre` is the
    middle of the table. Stops early if a ball reaches a cushion. Returns the time taken.
    """
    stiffness = 4 / 3 * YOUNGS_MODULUS / (2 * (1 - POISSON_RATIO**2)) * math.sqrt(radius / 2)
    damping = _damping(restitution, radius, mass)
    limits = np.array([half_width - radius, half_length - radius])
    return _step(positions, velocities, spins, radius, mass, stiffness, damping, limits, np.array(centre),
                 SHORTEST, LONGEST)


@lru_cache
def _damping(restitution: float, radius: float, mass: float) -> float:
    """The damping that makes two balls bounce with this restitution (found by bisection)."""
    stiffness = 4 / 3 * YOUNGS_MODULUS / (2 * (1 - POISSON_RATIO**2)) * math.sqrt(radius / 2)
    low, high = 0.0, 0.5
    far = np.array([10.0, 10.0])
    for _ in range(25):
        middle = (low + high) / 2
        positions = np.array([[0.0, 0.0, 0.0], [2 * radius + 1e-6, 0.0, 0.0]])
        velocities = np.array([[3.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        _step(positions, velocities, np.zeros((2, 3)), radius, mass, stiffness, middle, far, np.zeros(2), 1e-5, LONGEST)
        if (velocities[1, 0] - velocities[0, 0]) / 3.0 > restitution:
            low = middle
        else:
            high = middle
    return (low + high) / 2


@njit
def _step(P, V, W, R, m, k, damping, limits, centre, shortest, longest):
    n = len(P)
    c = damping * math.sqrt(m / 2 * k)
    inertia = 0.4 * m * R * R
    force, torque = np.zeros((n, 3)), np.zeros((n, 3))
    t = 0.0
    while t < longest:
        force[:] = 0.0
        torque[:] = 0.0
        touching = False
        for i in range(n):
            for j in range(i + 1, n):
                dx, dy = P[j, 0] - P[i, 0], P[j, 1] - P[i, 1]
                d2 = dx * dx + dy * dy
                if d2 >= 4 * R * R:
                    continue
                touching = True
                d = math.sqrt(d2)
                nx, ny, squash = dx / d, dy / d, 2 * R - d
                vx, vy = V[i, 0] - V[j, 0], V[i, 1] - V[j, 1]
                vn = vx * nx + vy * ny
                push = max(0.0, k * squash**1.5 + c * squash**0.25 * vn)
                # How the two surfaces slide past each other where they touch.
                sx, sy, sz = W[i, 0] + W[j, 0], W[i, 1] + W[j, 1], W[i, 2] + W[j, 2]
                ux, uy = vx - vn * nx - R * sz * ny, vy - vn * ny + R * sz * nx
                uz = R * (sx * ny - sy * nx)
                u = math.sqrt(ux * ux + uy * uy + uz * uz)
                fx = fy = fz = 0.0
                if u > 1e-12:
                    mu = 0.009951 + 0.108 * math.exp(-1.088 * u)
                    f = mu * push * min(1.0, u / 0.01)  # fades out as the sliding stops
                    fx, fy, fz = -f * ux / u, -f * uy / u, -f * uz / u
                force[i, 0] += fx - push * nx
                force[i, 1] += fy - push * ny
                force[j, 0] -= fx - push * nx
                force[j, 1] -= fy - push * ny
                tx, ty, tz = R * ny * fz, -R * nx * fz, R * (nx * fy - ny * fx)  # the same on both balls
                for b in (i, j):
                    torque[b, 0] += tx
                    torque[b, 1] += ty
                    torque[b, 2] += tz
        at_cushion = False
        for i in range(n):
            for a in range(2):
                V[i, a] += force[i, a] / m * TIME_STEP
                P[i, a] += V[i, a] * TIME_STEP
                off = P[i, a] - centre[a]
                at_cushion |= abs(off) > limits[a] and off * V[i, a] > 0
            for a in range(3):
                W[i, a] += torque[i, a] / inertia * TIME_STEP
        t += TIME_STEP
        if at_cushion or (t > shortest and not touching):
            break
    return t
