"""Where exactly are the camera and the balls? Read it off the pictures' edges.

The finder's boxes are good to a pixel or two. That is plenty to say which ball is where,
but at 2.5 m a pixel is several millimetres of table, and it is much the same mistake in every
picture from that spot, so taking more pictures does not average it away. The edges in the
picture itself can be read to about a tenth of a pixel. So the boxes are only a first guess,
and `line_up` then moves the drawn table until it lies on the pictures:

  * the rails, where the cushion's cloth meets the wood, and the diamonds (they say where the
    camera is: thousands of pixels instead of a few pocket boxes)
  * each ball's outline. Its size is known and it lies on the cloth, so there are only two
    numbers to find (x and y); a shadow, a stripe or a ball in front that pulls some of the
    outline away is outvoted by the rest.

All pictures taken while the balls lie still are lined up together: every ball must be in the
same place in all of them. So a low look down the line of the shot, which may see only one
corner of the table, still knows where it is from the balls that a standing look placed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .locate import BodySense, PinholeCamera
from .table import TableSpec

STEP = 0.25  # pixels between samples along a search line
DIAMOND_R = 0.007  # metres
DOT_WEIGHT = 5.0
# How far one edge reading is trusted (1 sd, pixels). Readings scatter by 0.05 to 0.2 px, but
# neighbouring ones are wrong together (blur, light), so each counts for less than that.
READING_SD = 0.35
# A ball's rim mirrors the cloth and blurs into it, so the whole outline can read a little too
# small or too big. Each outline may be off by this much (1 sd, pixels) all the way round.
OUTLINE_SD = 0.1
MIN_CONTRAST = 12  # grey levels; less than this is noise, not an edge
FAIR_CONTRAST = 40  # an edge fainter than this (a blue ball on blue cloth) counts for less


# --------------------------------------------------------------------------- finding an edge


def _edge_offsets(image: np.ndarray, points: np.ndarray, normals: np.ndarray, reach: float,
                  spread: float = 0.0, outermost: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """How far along each normal the picture's edge is from each point: (pixels, contrast).

    spread: average this many pixels to both sides along the edge (straight edges only).
    outermost: take the last clear edge along the normal, not the strongest one (a stripe or a
    shine inside the ball can be stronger than the ball's own edge).
    NaN where there is no clear edge, or where the search leaves the picture.
    """
    h, w = image.shape[:2]
    s = np.arange(-reach - 2, reach + 2 + STEP / 2, STEP)
    along = np.stack([-normals[:, 1], normals[:, 0]], 1)
    sides = np.arange(-spread, spread + 0.5) if spread else np.zeros(1)
    at = points[:, None, None] + s[None, :, None, None] * normals[:, None, None] + (
        sides[None, None, :, None] * along[:, None, None])
    inside = ((at[..., 0] > 1) & (at[..., 0] < w - 1) & (at[..., 1] > 1) & (at[..., 1] < h - 1)).all((1, 2))
    # Pixel i covers i to i + 1 in our coordinates; cv2 counts from its middle, hence - 0.5.
    xy = (at - 0.5).reshape(len(points), -1, 2).astype(np.float32)
    colour = cv2.remap(image, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    colour = colour.reshape(len(points), len(s), len(sides), 3).astype(np.float32).mean(2)
    k = round(1.0 / STEP)  # compare colours 2 px apart
    change = colour[:, 2 * k:] - colour[:, :-2 * k]
    size = np.linalg.norm(change, axis=2)
    middle = s[k:-k]
    searched = np.abs(middle) <= reach
    best = np.where(searched, size, -1).argmax(1)
    rows = np.arange(len(points))
    if outermost:
        peak = np.zeros(size.shape, bool)
        peak[:, 1:-1] = (size[:, 1:-1] >= size[:, :-2]) & (size[:, 1:-1] > size[:, 2:]) & searched[1:-1]
        clear = peak & (size >= 0.5 * size[rows, best][:, None])
        best = np.where(clear.any(1), size.shape[1] - 1 - clear[:, ::-1].argmax(1), best)
    contrast = size[rows, best]
    # Between pixels: the middle of the colour change, measured in the edge's own direction of
    # change (so noise in other colours drops out).
    direction = change[rows, best] / np.maximum(contrast, 1e-6)[:, None]
    strength = np.clip(np.einsum("ijk,ik->ij", change, direction), 0, None)
    near = np.abs(middle[None] - middle[best][:, None]) <= 1.5
    strength = strength * near
    offset = (strength * middle).sum(1) / np.maximum(strength.sum(1), 1e-6)
    offset[~inside | (np.abs(offset) > reach)] = np.nan
    return offset, contrast


# --------------------------------------------------------------------------- the camera


def _rail_points(cam: PinholeCamera, spec: TableSpec, gap: float = 0.02) -> list[tuple[np.ndarray, np.ndarray]]:
    """Points along the four lines where the cushion's cloth meets the wooden rail.

    Looking across a far rail, the cloth ends at the back of the cushion's top. Over a near
    rail, the wood stands in front, so it ends at the wood's top edge, a little higher.
    Returns (points, direction of the line) per rail. The pockets are left out.
    """
    hl, hw, back = spec.length / 2, spec.width / 2, spec.cushion_w
    corner, middle = 2.2 * spec.corner_pocket_r, 2.2 * spec.middle_pocket_r
    eye = cam.position
    out = []
    for sign in (-1, 1):
        for along_x in (True, False):
            across = sign * ((hw if along_x else hl) + back)
            near = sign * eye[1 if along_x else 0] > abs(across)
            z = spec.rail_h if near else spec.cushion_h
            half = (hl if along_x else hw) - corner
            t = np.arange(-half, half, gap)
            if along_x:
                t = t[np.abs(t) > middle]
            fixed, height = np.full(len(t), across), np.full(len(t), z)
            points = np.stack([t, fixed, height] if along_x else [fixed, t, height], 1)
            out.append((points, np.array([1.0, 0, 0] if along_x else [0, 1.0, 0])))
    return out


def _dot_offset(image: np.ndarray, at: np.ndarray, reach: float, radius_px: float) -> np.ndarray | None:
    """From a predicted diamond to the bright dot in the picture, in pixels (None if there is none)."""
    h, w = image.shape[:2]
    m = int(math.ceil(reach + 2 * radius_px + 2))
    cx, cy = int(at[0]), int(at[1])
    if not (m < cx < w - m - 1 and m < cy < h - m - 1):
        return None
    patch = image[cy - m:cy + m + 1, cx - m:cx + m + 1].astype(np.float32).min(2)  # white is bright in every colour
    bright = patch - np.median(patch)
    top = float(bright.max())
    if top < 40:
        return None
    count, label, stats, _ = cv2.connectedComponentsWithStats((bright > 0.35 * top).astype(np.uint8))
    if count != 2:  # one dot and nothing else (a glint or a piece of chalk would be a second)
        return None
    x, y, bw, bh, _ = stats[1]
    if x == 0 or y == 0 or x + bw > 2 * m or y + bh > 2 * m or max(bw, bh) > 2.6 * radius_px + 4:
        return None
    weight = np.clip(bright, 0, None) * cv2.dilate((label == 1).astype(np.uint8), np.ones((3, 3), np.uint8))
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1]
    dot = np.array([(weight * xx).sum(), (weight * yy).sum()]) / weight.sum() + [cx + 0.5, cy + 0.5]
    off = dot - at
    return off if np.linalg.norm(off) <= reach else None


def _behind_a_ball(cam: PinholeCamera, points: np.ndarray, balls: Sequence, r: float) -> np.ndarray:
    """Which of these points on the table are hidden by (or right next to) a ball."""
    eye = cam.position
    hidden = np.zeros(len(points), bool)
    d = points - eye
    length = np.linalg.norm(d, axis=1)
    d = d / length[:, None]
    for x, y in balls:
        c = np.array([x, y, r]) - eye
        t = d @ c
        hidden |= (t < length) & (np.linalg.norm(c - t[:, None] * d, axis=1) < 1.25 * r)
    return hidden


def _diamonds(image, cam: PinholeCamera, spec: TableSpec, balls: Sequence, reach: float) -> list:
    """The diamonds that can be seen: (table point, where we expect it, how far off it is)."""
    if not spec.diamonds:
        return []
    world = np.array(spec.diamonds)
    px, depth = cam.project(world), cam.to_camera(world)[:, 2]
    clear = np.isfinite(px).all(1) & ~_behind_a_ball(cam, world, balls, spec.ball_r)
    out = []
    for p, at, z in zip(world[clear], px[clear], depth[clear]):
        off = _dot_offset(image, at, reach, DIAMOND_R * cam.fx / z)
        if off is not None:
            out.append((p, at, off))
    return out


# --------------------------------------------------------------------------- lining up


@dataclass(frozen=True)
class Picture:
    """One picture of the table, all with the balls in the same places."""

    image: np.ndarray
    camera: PinholeCamera  # best guess so far (within about 10 pixels)
    body: PinholeCamera  # where the robot's body thinks the camera is


@dataclass(frozen=True)
class SharpBall:
    xy: tuple[float, float]
    sd: float  # how far off it may be, in its worst direction (1 sd, metres)
    pictures: int  # how many pictures its outline was read in (0: not sharpened, xy as given)


@dataclass(frozen=True)
class LinedUp:
    cameras: list[PinholeCamera]
    camera_sd: list[float]  # metres, worst direction
    balls: list[SharpBall]


@dataclass
class _Readings:
    """Edge readings of one thing (the rails, one ball) in one picture."""

    offset: np.ndarray  # n: how far the edge in the picture is from the drawn one (pixels)
    by_camera: np.ndarray  # n x 6: how the drawn edge moves with the camera
    by_ball: np.ndarray | None  # n x 2: ... and with the ball
    weight: np.ndarray
    picture: int
    ball: int = -1
    rim_weight: np.ndarray | None = None  # which readings agree on how big the outline reads


def _moved(cam: PinholeCamera, x: np.ndarray) -> PinholeCamera:
    """The camera after a small turn (its own axes) and a small shift (table axes)."""
    R = Rotation.from_rotvec(x[:3]).as_matrix() @ cam.R
    return replace(cam, R=R, t=-R @ (cam.position + x[3:]))


_NUDGE = 1e-5
_NUDGES = _NUDGE * np.eye(6)


def _read_rails(pic: int, image: np.ndarray, cam: PinholeCamera, spec: TableSpec, balls: Sequence,
                reach: float) -> _Readings | None:
    world, ends = [], []
    for rail, direction in _rail_points(cam, spec):
        keep = ~_behind_a_ball(cam, rail, balls, spec.ball_r)
        world.append(rail[keep])
        ends.append(rail[keep] + 0.01 * direction)
    world, ends = np.vstack(world), np.vstack(ends)
    px, px2 = cam.project(world), cam.project(ends)
    ok = np.isfinite(px).all(1) & np.isfinite(px2).all(1) & (px > 0).all(1)
    ok &= (px[:, 0] < cam.width) & (px[:, 1] < cam.height)
    world, px, px2 = world[ok], px[ok], px2[ok]
    if len(world):
        line = px2 - px
        line /= np.maximum(np.linalg.norm(line, axis=1), 1e-9)[:, None]
        normal = np.stack([-line[:, 1], line[:, 0]], 1)
        offset, contrast = _edge_offsets(image, px, normal, reach, spread=3)
        ok = np.isfinite(offset) & (contrast > MIN_CONTRAST)
        world, px, normal, offset = world[ok], px[ok], normal[ok], offset[ok]
    else:
        normal, offset = np.zeros((0, 2)), np.zeros(0)
    weight = np.ones(len(offset))
    for dot, at, off in _diamonds(image, cam, spec, balls, reach):  # a diamond counts across and up/down
        world, px = np.vstack([world, dot, dot]), np.vstack([px, at, at])
        normal, offset = np.vstack([normal, np.eye(2)]), np.concatenate([offset, off])
        weight = np.concatenate([weight, [DOT_WEIGHT] * 2])
    if len(offset) < 10:
        return None
    J = np.stack([((_moved(cam, e).project(world) - px) * normal).sum(1) / _NUDGE for e in _NUDGES], 1)
    return _Readings(offset, J, None, weight, pic)


def _read_ball(pic: int, image: np.ndarray, cam: PinholeCamera, spec: TableSpec, balls: Sequence, i: int,
               reach: float, spokes: int) -> _Readings | None:
    r = spec.ball_r
    x, y = balls[i]
    px = cam.sphere_outline((x, y, r), r, spokes)
    if px is None or np.ptp(px[:, 0]) < 10 or not ((px.max(0) > 0).all() and (px.min(0) < (cam.width, cam.height)).all()):
        return None
    reach = min(reach, 0.2 * float(np.ptp(px[:, 0])) + 1)
    tangent = np.roll(px, -1, 0) - np.roll(px, 1, 0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], 1)
    normal *= np.sign(((px - px.mean(0)) * normal).sum(1))[:, None]
    offset, contrast = _edge_offsets(image, px, normal, reach, outermost=True)
    # The underside sits in the ball's own shadow, where the edge is hard to tell.
    ok = np.isfinite(offset) & (contrast > MIN_CONTRAST) & (normal[:, 1] < 0.8)
    eye = cam.position[:2]
    for j, o in enumerate(balls):  # leave out the part of the outline behind another ball
        if j == i or math.dist(o, eye) > math.dist((x, y), eye) + 2 * r:
            continue
        front = cam.sphere_outline((*o, r), r, 32)
        if front is not None:
            c = front.mean(0)
            ok &= np.linalg.norm(px - c, axis=1) > np.linalg.norm(front - c, axis=1).max() + 2
    if ok.sum() < 0.3 * spokes:
        return None

    def by(c, x, y):
        return (((c.sphere_outline((x, y, r), r, spokes) - px) * normal).sum(1) / _NUDGE)[ok]

    by_camera = np.stack([by(_moved(cam, e), x, y) for e in _NUDGES], 1)
    by_ball = np.stack([by(cam, x + _NUDGE, y), by(cam, x, y + _NUDGE)], 1)
    contrast = contrast[ok]
    return _Readings(offset[ok], by_camera, by_ball, contrast**2 / (contrast**2 + FAIR_CONTRAST**2), pic, i,
                     np.ones(len(contrast)))


def line_up(pictures: Sequence[Picture], balls: Sequence[tuple[float, float]], spec: TableSpec,
            body: BodySense = BodySense(), reaches: Sequence[float] = (6, 3, 2, 1.5), spokes: int = 72) -> LinedUp:
    """Find the camera of every picture and the place of every ball that fit all the edges best."""
    cams = [p.camera for p in pictures]
    where = [np.array(b, float) for b in balls]
    P, B = len(cams), len(where)
    size = 6 * P + 2 * B
    body_info = np.diag(1 / np.array([math.radians(body.aim_deg)] * 2 + [math.radians(body.roll_deg)]
                                     + [body.floor_m] * 2 + [body.height_m]) ** 2)
    cov = np.eye(size)
    read_in = np.zeros(B, int)
    for reach in reaches:
        readings: list[_Readings] = []
        for k, p in enumerate(pictures):
            readings.append(_read_rails(k, p.image, cams[k], spec, where, reach))
            readings += [_read_ball(k, p.image, cams[k], spec, where, i, reach, spokes) for i in range(B)]
        readings = [r for r in readings if r is not None]
        # What the body says about each camera, and a ball nobody can see stays put.
        H0, g0 = 1e4 * np.eye(size), np.zeros(size)
        H0[:6 * P, :6 * P] = 0
        for k, p in enumerate(pictures):
            a = slice(6 * k, 6 * k + 6)
            turn = Rotation.from_matrix(p.body.R @ cams[k].R.T).as_rotvec()
            H0[a, a] = body_info
            g0[a] = body_info @ np.concatenate([turn, p.body.position - cams[k].position])
        step = np.zeros(size)
        for _ in range(6):  # solve, find the readings that don't fit, solve again without them
            H, g = H0.copy(), g0.copy()
            read_in[:] = 0
            for r in readings:
                a = slice(6 * r.picture, 6 * r.picture + 6)
                left = r.offset - r.by_camera @ step[a]
                if r.by_ball is not None:
                    b = slice(6 * P + 2 * r.ball, 6 * P + 2 * r.ball + 2)
                    left = left - r.by_ball @ step[b]
                if r.by_ball is not None:  # how much too big this outline reads all the way round
                    w = r.rim_weight * r.weight / READING_SD**2
                    rim = (w * left).sum() / (w.sum() + 1 / OUTLINE_SD**2)
                    left = left - rim
                scatter = max(1.4826 * float(np.median(np.abs(left))), 0.12)
                keep = np.clip(1 - (left / (4 * scatter)) ** 2, 0, None) ** 2
                w = r.weight * keep / (READING_SD**2 + (2 * scatter)**2)
                if r.by_ball is None:
                    H[a, a] += (r.by_camera * w[:, None]).T @ r.by_camera
                    g[a] += (r.by_camera * w[:, None]).T @ r.offset
                    continue
                r.rim_weight = keep
                read_in[r.ball] += scatter < 1.0
                J = np.hstack([r.by_camera, r.by_ball])
                Jw = J * w[:, None]
                # The rim is one more unknown of every outline; solved for here and left out below.
                rims = w.sum() + 1 / OUTLINE_SD**2
                h = Jw.T @ J - np.outer(Jw.sum(0), Jw.sum(0)) / rims
                gb = Jw.T @ r.offset - Jw.sum(0) * (w @ r.offset) / rims
                at = np.r_[a, b]
                H[np.ix_(at, at)] += h
                g[at] += gb
            step = np.linalg.solve(H, g)
        cams = [_moved(c, step[6 * k:6 * k + 6]) for k, c in enumerate(cams)]
        where = [w + step[6 * P + 2 * i:6 * P + 2 * i + 2] for i, w in enumerate(where)]
        cov = np.linalg.inv(H)

    def worst(i, n):
        return math.sqrt(float(np.linalg.eigvalsh(cov[i:i + n, i:i + n])[-1]))

    out = []
    for i, start in enumerate(balls):
        ok = read_in[i] > 0 and math.dist(where[i], start) < 2 * spec.ball_r
        out.append(SharpBall(tuple(map(float, where[i])), worst(6 * P + 2 * i, 2), int(read_in[i])) if ok
                   else SharpBall(tuple(start), math.inf, 0))
    return LinedUp(cams, [worst(6 * k + 3, 3) for k in range(P)], out)
