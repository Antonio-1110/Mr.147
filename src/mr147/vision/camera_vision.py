"""The robot's vision: camera + detector + geometry, speaking the vision contract.

CameraVision implements mr147.interfaces.vision.VisionSystem:

    observe()                     take a picture, find the balls, say where they are
    request_better_view(request)  walk to a better spot for the places memory is unsure
                                  about, look again, and merge both looks

It works the same with the real robot and in simulation: anything with a
`capture()` and `move_to()` is a camera (see RobotCamera), and anything with a
`detect()` is a detector (see vision/detector.py).

It works for snooker and pool (pass spec=POOL). Ball names are chosen for all
balls together, so no name is used more often than the game allows (identify.py).

Vision filters what it can decide on its own, so the robot doesn't walk round for
nothing: balls that aren't on our table (the next table over) are dropped, and
names of balls the memory says are potted are avoided.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from mr147.interfaces.vision import Detection, DetectionFrame, ViewRequest
from mr147.snooker.balls import Colour
from mr147.table_memory.ball_sets import BALL_SETS

from .detector import Detector, PixelDetection
from .identify import assign_names, name_for_memory, name_limits
from .locate import PinholeCamera, PoseFit, ball_position, refine_pose, sight_weight
from .scene import CameraPose
from .sharpen import Picture, line_up
from .table import SNOOKER, TableSpec


class RobotCamera(Protocol):
    """The robot's head camera."""

    def capture(self) -> tuple[np.ndarray, CameraPose]:
        """An RGB picture, and where the robot's body thinks the camera is (roughly)."""
        ...

    def move_to(self, pose: CameraPose) -> None:
        """Walk / turn the head so the camera ends up at this pose."""
        ...

    @property
    def size(self) -> tuple[int, int]:
        """Picture width and height in pixels."""
        ...


@dataclass
class VisionSettings:
    min_pockets_for_pose: int = 3  # fewer pockets than this: trust the robot's own pose
    most_body_error: float = 0.12  # metres; the body's sense of where the head is isn't further off than this
    no_pose_fix_penalty: float = 0.6  # confidence multiplier when the pose couldn't be checked
    far_distance: float = 3.0  # metres; balls further away get a little less confidence
    same_ball_distance: float = 0.045  # metres; two looks this close are the same ball
    # (two different balls can never be closer than one ball width, 52.5 mm)
    standing_eye_height: float = 1.6
    crouched_eye_height: float = 1.15
    step_back: float = 0.35  # how far from the rail the robot stands when looking closer
    # When a ball isn't clear the robot may bend over the table for a closer look: its head comes
    # this far in past the table's outer edge, this high above the cloth. The simulated robot
    # gets there by bending 40 degrees at the waist, standing right at the rail.
    lean_over: bool = True
    lean_in: float = 0.25
    leaning_eye_height: float = 0.47
    # Each observe() looks from this many sides of the table and merges them, so a
    # ball hidden behind another from one side is still found.
    views_per_observe: int = 2
    # A ball whose centre is further than this outside the cushions isn't on our
    # table (positions are good to ~1 cm, so 4 cm is safely beyond any error).
    off_table_margin: float = 0.04
    # Read positions off the picture's edges (sharpen.py) instead of trusting the finder's
    # boxes. A ball whose place the edges can't settle this well keeps its box position.
    sharpen: bool = False
    sharp_enough: float = 0.004  # metres (1 sd)
    # Getting down on the shot: how far behind the cue ball the head is, and how high above
    # the cloth, at the first and the last picture. No extra steps: the robot goes there anyway.
    # A ball seen within this distance (metres) of where one lay before the shot hasn't moved:
    # it is the same ball, so what was read about it before still counts (see BallHistory).
    not_moved: float = 0.015
    getting_down: tuple[tuple[float, float], ...] = ((0.95, 0.75), (0.85, 0.575), (0.75, 0.40))


@dataclass
class Look:
    """Everything from one picture, kept for debugging and for drawing."""

    image: np.ndarray
    pixel_detections: list[PixelDetection]
    pose_fit: PoseFit
    frame: DetectionFrame
    pinned: bool  # are the positions tied to the table (pockets, or lined up with a look that was)?
    body: PinholeCamera | None = None  # where the robot's body thought the camera was
    found_here: tuple[Detection, ...] = ()  # the balls in this picture alone (frame may be merged)
    leaning: bool = False  # bent over the table: says which ball is which, not where


class BallHistory:
    """What was read about each ball in earlier looks, for as long as it lies still.

    Most balls don't move from one shot to the next. Like a person, the robot then doesn't start
    guessing again what each one is: earlier readings (their average, so that repeating one weak
    guess doesn't make it a sure one) are weighed together with the new one. They never rule a
    name out: a clear new answer still wins, for the rare ball that stops where another one was.
    """

    FLOOR = 0.02  # weight left for a name the earlier looks didn't give

    def __init__(self, not_moved: float):
        self.not_moved = not_moved
        self.balls: list[tuple[tuple[float, float], dict[str, float], int]] = []  # place, average scores, looks

    def _at(self, xy) -> int | None:
        near = [(math.dist(xy, b[0]), i) for i, b in enumerate(self.balls)]
        d, i = min(near, default=(math.inf, None))
        return i if d <= self.not_moved else None

    def new_turn(self, frame: DetectionFrame) -> None:
        """Learn from the last frame before the next shot; balls not in it are forgotten."""
        balls = []
        for d in frame.detections:
            i = self._at(d.position)
            old, n = (self.balls[i][1], self.balls[i][2]) if i is not None else ({}, 0)
            balls.append((d.position, _average(old, n, _scores(d)), n + 1))
        self.balls = balls

    def add(self, frame: DetectionFrame) -> None:
        """One more picture of the same still table (no new balls)."""
        for d in frame.detections:
            i = self._at(d.position)
            if i is not None:
                xy, old, n = self.balls[i]
                self.balls[i] = (xy, _average(old, n, _scores(d)), n + 1)

    def weigh(self, xy, scores: dict[str, float], names) -> dict[str, float]:
        """The new scores and the earlier ones for the ball at this place, taken together."""
        i = self._at(xy)
        if i is None:
            return scores
        now, before = _share_doubt(scores, names), _share_doubt(self.balls[i][1], names)
        both = {n: now[n] * max(before[n], self.FLOOR) for n in now}
        total = sum(both.values())
        return {n: v / total for n, v in both.items()}


def _average(old: dict, n: int, new: dict) -> dict:
    return {k: (old.get(k, 0.0) * n + new.get(k, 0.0)) / (n + 1) for k in old.keys() | new.keys()}


def _share_doubt(scores: dict, names) -> dict:
    """Scores for every possible name; what the reader left open is shared out evenly."""
    kept = {n: scores.get(n, 0.0) for n in names}
    doubt = max(0.0, 1.0 - sum(kept.values())) / len(kept)
    return {n: v + doubt for n, v in kept.items()}


class CameraVision:
    def __init__(self, camera: RobotCamera, detector: Detector, spec: TableSpec = SNOOKER,
                 settings: VisionSettings | None = None):
        self.camera = camera
        self.detector = detector
        self.spec = spec
        self.settings = settings or VisionSettings()
        self.last_look: Look | None = None
        self.clock = 0.0
        self._last_pose: CameraPose | None = None
        self.looks: list[Look] = []
        self.in_play: Counter | None = None  # what the memory says is still on the table
        # Names that exist in this game (9-ball: no 14). None = every ball of the set.
        self.names_in_game: frozenset[str] | None = None
        self.history = BallHistory(self.settings.not_moved)
        self._history_is_current = False
        self.dropped_off_table = 0  # balls ignored in the last look because they weren't on our table

    # ---- VisionSystem ----------------------------------------------------------------

    def observe(self, in_play: Sequence[str] | None = None) -> DetectionFrame:
        self.in_play = Counter(map(str, in_play)) if in_play is not None else None
        if self.last_look is not None and not self._history_is_current:
            self.history.new_turn(self.last_look.frame)
        self._history_is_current = False
        self.last_look = None  # a new observation starts fresh
        look = self._look("main")
        self.looks = [look]
        frame = look.frame
        for k in range(1, self.settings.views_per_observe):
            # Walk round: the same view from the other side of the table, then merge.
            angle = 2 * math.pi * k / self.settings.views_per_observe
            frame = self._look_again(_walk_round(self.camera_pose, angle), "other side")
        return self._sharpened(frame)

    def request_better_view(self, request: ViewRequest) -> DetectionFrame:
        if request.in_play is not None:
            self.in_play = Counter(map(str, request.in_play))
        previous = self.last_look
        known = [d.position for d in previous.frame.detections] if previous else []
        stood = [look.pose_fit.camera.position for look in self.looks]
        # Which ball is it? Lean over it, one ball at a time (once each). Anything else, such as
        # "did it drop?", needs a wide view.
        spec, r = self.spec, self.spec.ball_r
        leaned = [look.pose_fit.camera for look in self.looks if look.leaning]
        unread = [p for p in request.unclear if not any(cam.sees((*p, r), margin=-40) for cam in leaned)]
        if unread and self.settings.lean_over:
            pose = choose_view(unread[:1], known, spec, self.settings, stood=stood, which_ball=True)
        else:
            pose = choose_view(request.look_closer, known, spec, replace(self.settings, lean_over=False), stood=stood)
        return self._sharpened(self._look_again(pose, "closer look", leaning=is_leaning(pose.pos, spec)))

    def hidden_places(self, step: float = 0.12, looks_needed: int = 2) -> tuple[tuple[float, float], ...]:
        """Spots on the cloth where a ball could lie without the looks so far having settled it:
        outside the pictures (often the corner nearest the robot) or behind another ball in all but
        fewer than `looks_needed` of them. One look isn't enough: the finder can miss a ball,
        above all a far one in the jaws of a pocket."""
        if self.last_look is None:
            return ()
        r = self.spec.ball_r
        balls = [np.array([*d.position, r]) for d in self.last_look.frame.detections]
        half_l, half_w = self.spec.length / 2 - r, self.spec.width / 2 - r
        places = [np.array([x, y, r]) for x in np.linspace(-half_l, half_l, round(2 * half_l / step) + 1)
                  for y in np.linspace(-half_w, half_w, round(2 * half_w / step) + 1)]
        cameras = [look.pose_fit.camera for look in self.looks if look.pinned]
        return tuple((float(p[0]), float(p[1])) for p in places
                     if all(np.linalg.norm(p - b) > 2 * r for b in balls)
                     and sum(cam.sees(p, margin=-20) and not _line_blocked(cam.position, p, balls, r)
                             for cam in cameras) < looks_needed)

    def _times_seen(self, xy) -> int:
        """In how many pictures since the balls stopped was a ball found here?"""
        return sum(look.pinned and any(math.dist(xy, d.position) < self.settings.same_ball_distance
                                       for d in look.found_here) for look in self.looks)

    def look_while_getting_down(self, cue_ball, direction_deg: float) -> DetectionFrame:
        """A few pictures while the head goes down behind the cue ball, to place the balls exactly.

        Which ball is which was settled by the looks before; this only sharpens where they are.
        """
        previous = self.last_look
        aim = np.array([math.cos(math.radians(direction_deg)), math.sin(math.radians(direction_deg))])
        cue = np.asarray(cue_ball, float)
        look_at = (*(cue + 0.6 * aim), 0.0)
        fov = self.camera_pose.fov_h
        for behind, height in self.settings.getting_down:
            self.camera.move_to(CameraPose((*(cue - behind * aim), height), look_at, fov))
            self.looks.append(self._look("getting down", previous.frame, min_landmarks=2))
        self.last_look = previous
        frame = self._sharpened(previous.frame)
        # These pictures are the closest of all, so they also help to name the balls next time.
        self.history.new_turn(frame)
        for look in self.looks[-len(self.settings.getting_down):]:
            if look.pinned:
                self.history.add(look.frame)
        self._history_is_current = True
        return frame

    def _sharpened(self, frame: DetectionFrame) -> DetectionFrame:
        """The same balls, placed by the edges in every picture since the balls stopped."""
        s = self.settings
        if not s.sharpen or not frame.detections:
            return frame
        # A picture that shows hardly any pockets or known balls starts centimetres off, too far
        # for the edges to be told apart: leave it out.
        looks = [look for look in self.looks if look.pose_fit.landmarks_used >= 2 and not look.leaning]
        if not looks:
            return frame
        pictures = [Picture(look.image, look.pose_fit.camera, look.body) for look in looks]
        found = line_up(pictures, [d.position for d in frame.detections], self.spec)
        for look, camera in zip(looks, found.cameras):
            look.pose_fit = replace(look.pose_fit, camera=camera)
        on_table = BALL_SETS[self.spec.game].is_on_table
        balls = tuple(
            replace(d, x=b.xy[0], y=b.xy[1]) if b.sd < s.sharp_enough and on_table(b.xy) else d
            for d, b in zip(frame.detections, found.balls))
        frame = replace(frame, detections=balls)
        self.last_look = replace(self.last_look, frame=frame, pose_fit=looks[-1].pose_fit)
        return frame

    @property
    def camera_pose(self) -> CameraPose:
        return getattr(self.camera, "pose", None) or self._last_pose

    def _look_again(self, pose: CameraPose, name: str, leaning: bool = False) -> DetectionFrame:
        previous = self.last_look
        self.camera.move_to(pose)
        # The balls haven't moved since the last look, so the ones we already placed
        # help pin down where the camera is now, even if few pockets are in view.
        reference = previous.frame if previous is not None and previous.pinned else None
        look = self._look(name, reference, 2 if leaning else 3, leaning)
        self.looks.append(look)
        if previous is None:
            return look.frame
        if look.leaning or (previous.pinned and not look.pinned):
            # This picture couldn't pin down where the camera was (too few pockets or
            # known balls in view), so its positions may be centimetres off. Don't let
            # it spoil a good look: keep the places, only learn from what it shows of each ball.
            frame = read_again(previous.frame, look.frame, self.spec, self.in_play, self.names_in_game, self.history)
            self.last_look = replace(previous, frame=frame)
            return frame
        merged = merge_frames(previous.frame, previous.pose_fit.camera, look.frame,
                              look.pose_fit.camera, self.spec, self.settings, self.in_play, self.names_in_game,
                              self.history, times_seen=self._times_seen)
        self.last_look = Look(look.image, look.pixel_detections, look.pose_fit, merged,
                              pinned=previous.pinned or look.pinned, body=look.body)
        return merged

    # ---- one picture -----------------------------------------------------------------

    def _look(self, name: str, reference: DetectionFrame | None = None, min_landmarks: int = 3,
              leaning: bool = False) -> Look:
        image, rough_pose = self.camera.capture()
        self._last_pose = rough_pose
        w, h = image.shape[1], image.shape[0]
        found = (getattr(self.detector, "detect_near", self.detector.detect) if leaning else self.detector.detect)(image)
        rough = PinholeCamera.from_pose(rough_pose, w, h)
        known = match_known_balls(rough, found, reference, self.spec) if reference else []
        fit = refine_pose(rough, [d.box for d in found if d.name == "pocket"], self.spec, known_balls=known,
                          min_landmarks=min_landmarks)
        pinned = fit.landmarks_used >= self.settings.min_pockets_for_pose
        frame = self.to_frame(found, fit, name, pinned)
        lost = np.linalg.norm(fit.camera.position - rough.position) > self.settings.most_body_error
        if self.dropped_off_table > 1 or (leaning and lost):
            # It would put several balls beside the table (say, one pocket taken for another): once
            # that made five balls "vanish". A poor fit alone is no reason: it still beats the body's sense.
            fits_worse = self.dropped_off_table
            by_body = PoseFit(rough, 0, math.nan, {})
            unpinned = self.to_frame(found, by_body, name, False)
            if lost or self.dropped_off_table < fits_worse:  # (else they really are off this table)
                fit, pinned, frame = by_body, False, unpinned
        if leaning:  # too little of the table in view to place balls by: only says which ball is which
            pinned = False
        self.clock += 1.0
        look = Look(image, found, fit, frame, pinned=pinned, body=rough, found_here=frame.detections,
                    leaning=leaning)
        self.last_look = look
        return look

    def to_frame(self, found: list[PixelDetection], fit: PoseFit, name: str = "",
                 pose_ok: bool = True) -> DetectionFrame:
        s = self.settings
        cam = fit.camera
        placed = []  # (x, y, name -> score)
        on_table = BALL_SETS[self.spec.game].is_on_table
        self.dropped_off_table = 0
        for d in found:
            if d.name == "pocket":
                continue
            xy = ball_position(cam, d.box, self.spec.ball_r)
            if xy is None:
                continue
            if not on_table(xy, slack=s.off_table_margin):  # e.g. a ball on the next table
                self.dropped_off_table += 1
                continue
            conf = d.confidence * (1.0 if pose_ok else s.no_pose_fix_penalty)
            dist = float(np.linalg.norm(cam.position - np.array([xy[0], xy[1], self.spec.ball_r])))
            if dist > s.far_distance:  # far balls: a pixel covers more cloth
                conf *= max(0.8, s.far_distance / dist)
            factor = conf / d.confidence if d.confidence > 0 else 0.0
            scores = {name_for_memory(n, self.spec.game): v * factor for n, v in d.scores.items()}
            placed.append((xy[0], xy[1], scores))
        detections = name_balls(placed, self.spec.game, self.in_play, self.names_in_game, self.history)
        return DetectionFrame(tuple(detections), timestamp=self.clock, camera_view=name, game=self.spec.game)


def match_known_balls(rough: PinholeCamera, found: list[PixelDetection], reference: DetectionFrame,
                      spec: TableSpec, max_px: float | None = None) -> list:
    """Pair balls in this picture with balls already placed on the table.

    Only pairs that are clearly the same ball (same colour, the nearest by a wide
    margin) are kept, because a wrong pair would pull the camera the wrong way.
    """
    max_px = max_px or 0.06 * rough.width
    pred = []
    for d in reference.detections:
        b = rough.ball_box(d.x, d.y, spec.ball_r)
        if b is not None:
            pred.append((str(d.colour), np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), d.position))
    pairs = []
    for f in found:
        if f.name == "pocket":
            continue
        c = np.array(f.centre)
        f_name = name_for_memory(f.name, spec.game)
        dists = sorted((np.linalg.norm(c - pc), xy) for name, pc, xy in pred if name == f_name)
        if not dists or dists[0][0] > max_px:
            continue
        if len(dists) > 1 and dists[1][0] < 2.5 * dists[0][0] + 5:  # ambiguous
            continue
        pairs.append((f.box, dists[0][1]))
    return pairs


def _walk_round(pose: CameraPose, angle: float) -> CameraPose:
    """The same view, from a spot turned `angle` radians round the table centre."""
    c, s = math.cos(angle), math.sin(angle)

    def turn(p):
        return (c * p[0] - s * p[1], s * p[0] + c * p[1], p[2])

    return CameraPose(turn(pose.pos), turn(pose.look_at), pose.fov_h, pose.roll)


# --------------------------------------------------------------------------- merging


def merge_frames(old: DetectionFrame, old_cam: PinholeCamera, new: DetectionFrame,
                 new_cam: PinholeCamera, spec: TableSpec = SNOOKER,
                 settings: VisionSettings | None = None, in_play: Counter | None = None,
                 names_in_game: frozenset[str] | None = None,
                 history: BallHistory | None = None,
                 times_seen: Callable[[tuple[float, float]], int] | None = None) -> DetectionFrame:
    """Combine two looks at the same (still) table into one.

    * Seen in both: combine the two positions, trusting each look most across its
      line of sight (and the more confident look more),
      and average the two looks' scores for each name (a ball called "8" once and
      "4" once ends up unsure, so memory will ask for another look).
    * Only in the new look: keep it.
    * Only in the old look: keep it if the new camera couldn't see that spot (out of
      the picture, or behind another ball). If the new camera had a clear view and
      didn't see it, it was probably a mistake; unless two or more earlier pictures showed
      it (times_seen): then it was this picture that missed it.

    Balls are matched by position only (two balls can't be closer than a ball
    width), then all balls are named again together.
    """
    s = settings or VisionSettings()
    used_old: set[int] = set()
    out: list[tuple[float, float, dict]] = []
    for n in new.detections:
        best, best_d = None, s.same_ball_distance
        for i, o in enumerate(old.detections):
            if i in used_old:
                continue
            d = math.dist(o.position, n.position)
            if d < best_d:
                best, best_d = i, d
        if best is None:
            out.append((n.x, n.y, _scores(n)))
            continue
        used_old.add(best)
        o = old.detections[best]
        # Each look is trusted more across its line of sight than along it (see
        # locate.sight_weight), and more when it was more confident.
        Wo = max(o.confidence, 1e-3) * sight_weight(o.position, old_cam.position, spec.ball_r)
        Wn = max(n.confidence, 1e-3) * sight_weight(n.position, new_cam.position, spec.ball_r)
        x, y = np.linalg.solve(Wo + Wn, Wo @ np.array(o.position) + Wn @ np.array(n.position))
        so, sn = _scores(o), _scores(n)
        out.append((x, y, {k: (so.get(k, 0.0) + sn.get(k, 0.0)) / 2 for k in so.keys() | sn.keys()}))
    new_balls = [np.array([d.x, d.y, spec.ball_r]) for d in new.detections]
    for i, o in enumerate(old.detections):
        if i in used_old:
            continue
        p = np.array([o.x, o.y, spec.ball_r])
        in_view = new_cam.sees(p, margin=-20)
        hidden = in_view and _line_blocked(new_cam.position, p, new_balls, spec.ball_r)
        if not in_view or hidden or (times_seen is not None and times_seen(o.position) >= 2):
            out.append((o.x, o.y, _scores(o)))
    # Two balls can't be closer than a ball's width: that is one ball placed badly in one of the looks.
    out.sort(key=lambda b: -max(b[2].values(), default=0.0))
    out = [b for i, b in enumerate(out)
           if all(math.dist(b[:2], better[:2]) > 0.85 * spec.ball_d for better in out[:i])]
    game = new.game or spec.game
    return DetectionFrame(tuple(name_balls(out, game, in_play, names_in_game, history)), timestamp=new.timestamp,
                          camera_view="merged", game=game)


def read_again(known: DetectionFrame, new: DetectionFrame, spec: TableSpec, in_play: Counter | None = None,
               names_in_game: frozenset[str] | None = None, history: BallHistory | None = None) -> DetectionFrame:
    """The known balls where they are, with the readings of a picture whose own places are a few
    centimetres off. A ball in it counts for a known one when no other known ball is about as near."""
    scores = [_scores(d) for d in known.detections]
    for n in new.detections:
        near = sorted((math.dist(n.position, d.position), i) for i, d in enumerate(known.detections))
        if not near or near[0][0] > 2 * spec.ball_r or (len(near) > 1 and near[1][0] < 2.5 * near[0][0]):
            continue
        old, seen = scores[near[0][1]], _scores(n)
        # These scores were marked down because the place wasn't sure; what the ball looks like is.
        scale = max(1.0, sum(old.values()) / max(sum(seen.values()), 1e-6))
        scores[near[0][1]] = {k: (old.get(k, 0.0) + scale * seen.get(k, 0.0)) / 2 for k in old.keys() | seen.keys()}
    balls = [(d.x, d.y, sc) for d, sc in zip(known.detections, scores)]
    return replace(known, detections=tuple(name_balls(balls, new.game or spec.game, in_play, names_in_game, history)))


def _only(scores: dict, possible) -> dict:
    """The scores of the possible names, scaled up to share out what the impossible ones had."""
    kept = {n: v for n, v in scores.items() if n in possible}
    total = sum(kept.values())
    return {n: v * sum(scores.values()) / total for n, v in kept.items()} if total > 0 else {}


def _scores(d: Detection) -> dict[str, float]:
    return dict(d.alternatives) if d.alternatives else {str(d.colour): d.confidence}


def name_balls(placed: list[tuple[float, float, dict]], game: str,
               in_play: Counter | None = None, names_in_game: frozenset[str] | None = None,
               history: BallHistory | None = None) -> list[Detection]:
    """Placed balls with name scores -> Detections, each name used no more than allowed.

    in_play: what the memory believes is still on the table; other names are avoided.
    names_in_game: names the game uses at all; other names are impossible, so their scores go to
                   the possible ones (in 9-ball, a "14, or perhaps the 8" can only be the 8).
    history: earlier readings of balls that haven't moved. They count for the name and its score;
             `alternatives` keeps only what these pictures say.
    """
    limits = name_limits(game)
    if names_in_game is not None:
        cue_ball = BALL_SETS[game].cue_ball
        limits = {n: k for n, k in limits.items() if n in names_in_game or n == cue_ball}
        placed = [(x, y, _only(sc, limits)) for x, y, sc in placed]
    expected = None
    if in_play is not None:
        expected = Counter(in_play)
        expected[BALL_SETS[game].cue_ball] = 1  # the cue ball is always in play
    weighed = [history.weigh((x, y), sc, limits) if history else sc for x, y, sc in placed]
    names = assign_names(weighed, limits, expected)
    out = []
    for (x, y, sc), (name, score) in zip(placed, names):
        alternatives = tuple(sorted(((k, round(v, 3)) for k, v in sc.items()), key=lambda kv: -kv[1]))
        label = Colour(name) if game == "snooker" and name in Colour.__members__.values() else name
        out.append(Detection(label, x, y, round(score, 3), alternatives))
    return out


# --------------------------------------------------------------------------- where to stand


def candidate_views(spec: TableSpec, settings: VisionSettings) -> list[tuple[float, float]]:
    """Spots around the table where the robot can stand (every 40 cm along each side)."""
    s = settings
    half_l = spec.length / 2 + spec.cushion_w + spec.rail_w + s.step_back
    half_w = spec.width / 2 + spec.cushion_w + spec.rail_w + s.step_back
    spots = []
    for x in np.arange(-half_l + 0.2, half_l - 0.19, 0.4):
        spots += [(float(x), -half_w), (float(x), half_w)]
    for y in np.arange(-half_w + 0.2, half_w - 0.19, 0.4):
        spots += [(-half_l, float(y)), (half_l, float(y))]
    return spots


def _line_blocked(eye: np.ndarray, target: np.ndarray, balls: list[np.ndarray], r: float) -> bool:
    """Does the line of sight from the eye to the target pass through another ball?"""
    d = target - eye
    length = np.linalg.norm(d)
    d /= length
    for b in balls:
        if np.linalg.norm(b - target) < 1e-3:
            continue
        t = float(np.dot(b - eye, d))
        if 0 < t < length - r and np.linalg.norm(eye + t * d - b) < r * 1.05:
            return True
    return False


def leaning_views(spec: TableSpec, settings: VisionSettings) -> list[tuple[float, float, float]]:
    """Where the head can be when the robot stands at the rail and bends over the table."""
    if not settings.lean_over:
        return []
    inwards = settings.step_back + settings.lean_in
    hl, hw = spec.length / 2 + spec.cushion_w + spec.rail_w, spec.width / 2 + spec.cushion_w + spec.rail_w
    views = []
    for x, y in candidate_views(spec, settings):
        if abs(x) <= hl - settings.lean_in and abs(y) > hw:  # beside a long rail
            views.append((x, y - math.copysign(inwards, y), settings.leaning_eye_height))
        elif abs(y) <= hw - settings.lean_in and abs(x) > hl:
            views.append((x - math.copysign(inwards, x), y, settings.leaning_eye_height))
    return views


def _balls_in_the_way(eye: np.ndarray, targets: np.ndarray, balls: np.ndarray, r: float) -> int:
    """How many of the targets are behind a ball (_line_blocked for all of them at once)."""
    if not len(balls) or not len(targets):
        return 0
    d = targets - eye
    length = np.linalg.norm(d, axis=1, keepdims=True)
    d = d / length
    along = (balls - eye) @ d.T  # balls x targets: how far along the line of sight the ball comes nearest
    off = np.linalg.norm(eye + along[..., None] * d - balls[:, None], axis=2)
    itself = np.linalg.norm(balls[:, None] - targets, axis=2) < 1e-3
    return int(((along > 0) & (along < length[:, 0] - r) & (off < 1.05 * r) & ~itself).any(axis=0).sum())


def is_leaning(eye, spec: TableSpec) -> bool:
    """Is the head over the table (its rails included)?"""
    edge = spec.cushion_w + spec.rail_w
    return abs(eye[0]) < spec.length / 2 + edge and abs(eye[1]) < spec.width / 2 + edge


def choose_view(look_closer, known_balls, spec: TableSpec = SNOOKER,
                settings: VisionSettings | None = None, fov_h: float = 65.0, stood=(),
                which_ball: bool = False) -> CameraPose:
    """Pick where to put the head to see the uncertain spots clearly.

    Prefers being close to the places in question, with no other ball blocking the line of
    sight, and pictures that show 3 pockets: else we can't tell where the camera was. (Balls
    placed before are no substitute: spots chosen for those often could not be pinned down.)
    For that the robot may look a little past the spot. Standing, crouching beside the table, or leaning over it (the
    closest, and it looks down on the balls instead of along the cloth).

    stood: camera positions already used on this table. The same picture again says little new,
           so a spot somewhere else is preferred.
    which_ball: the question is only which ball lies there. Being close then matters more than
           knowing exactly where the camera was: the ball's place is known already.
    """
    s = settings or VisionSettings()
    r = spec.ball_r
    targets = np.array([[p[0], p[1], r] for p in look_closer] or [[0.0, 0.0, 0.0]], float)
    centre = targets.mean(axis=0)
    balls = np.array([[p[0], p[1], r] for p in known_balls], float).reshape(-1, 3)
    landmarks = np.array([[px, py, 0.0] for px, py, _ in spec.pockets])
    points = np.vstack([landmarks, targets])
    beside = [(x, y, h - spec.cloth_height) for x, y in candidate_views(spec, s)
              for h in (s.standing_eye_height, s.crouched_eye_height)]
    best, best_score = None, math.inf
    for x, y, z in beside + leaning_views(spec, s):
        eye = np.array([x, y, z])
        score = 10 * _balls_in_the_way(eye, targets, balls, r) + float(np.mean(np.linalg.norm(targets - eye, axis=1)))
        if is_leaning(eye, spec):
            score += 0.2  # bending over takes a moment
        elif z < s.standing_eye_height - spec.cloth_height:
            score += 0.5  # looking along the cloth at a low angle squashes the balls together
        score += sum(1.0 for p in stood if np.linalg.norm(eye - p) < 0.6)
        if score >= best_score:
            continue
        near = np.linalg.norm(landmarks - eye, axis=1) < 3.0
        for towards_middle in (0.0, 0.25, 0.5, 0.75):
            look_at = (1 - towards_middle) * centre
            cam = PinholeCamera.looking_at(eye, look_at, fov_h, 1280, 720)
            px = cam.project(points)
            seen = (np.isfinite(px) & (px >= 40) & (px <= (cam.width - 40, cam.height - 40))).all(axis=1)
            known = int((seen[:len(landmarks)] & near).sum())
            missed = 1 - float(seen[len(landmarks):].mean())
            total = score + (2.0 if known < 3 and not which_ball else 0.0) + 5 * missed + 0.2 * towards_middle
            if total < best_score:
                best, best_look_at, best_score = eye, look_at, total
    return CameraPose(tuple(float(v) for v in best), tuple(float(v) for v in best_look_at), fov_h)
