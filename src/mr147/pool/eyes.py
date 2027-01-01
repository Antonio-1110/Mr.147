"""The pool robot's eyes in simulation: a head camera looking at the simulated table.

    simulated table  ->  rendered picture from head height  ->  ball finder
                     ->  table positions (pockets pin the camera)  ->  table memory

Like a player, the robot stands up after its shot, goes to the nearest spot from where it
sees the whole table (an end or a corner), and looks once. When it has chosen a shot it
walks to the cue ball and takes a few more pictures while getting down; all of them together
place the balls to a fraction of a millimetre (vision/sharpen.py). It only walks round for
another look when the table memory finds something that doesn't add up. No camera above the table.

(sharp=False is the older way: two looks from both ends, and positions from the finder's boxes.)

    finder="rendered"  a stand-in finder that reads the renderer's own boxes (with a
                       little noise), to test everything else without a trained model
    finder=FILE.pt     your trained YOLO finder (needs `uv sync --extra train`);
                       reader=FILE.pt adds the close-up number reader
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from mr147.interfaces.vision import DetectionFrame, ViewRequest
from mr147.pool.simulated_table import SimulatedPoolTable


@dataclass
class LookRecord:
    """One picture the robot took, kept for the replay page."""

    image: np.ndarray  # RGB
    boxes: list  # (name, (x1, y1, x2, y2), confidence)
    eye: tuple[float, float, float]  # where the robot worked out its camera was (table coordinates)
    pockets_used: int
    why: str  # "main", "other side", "closer look", "getting down"
    facing_deg: float = 0.0  # which way the robot worked out it was looking, seen from above
    view_deg: float = 65.0  # how wide the picture is
    true_eye: tuple[float, float, float] | None = None  # where the camera really was, if known


@dataclass
class EyesLog:
    """Every look, grouped by robot turn (one observe() plus any closer looks)."""

    turns: list[list[LookRecord]] = field(default_factory=list)
    frames: list[DetectionFrame] = field(default_factory=list)  # what vision reported each turn


class WalkingEyes:
    """VisionSystem: walk to a good spot, look, report where the balls are."""

    def __init__(self, vision, camera, start_pose, keep_pictures: bool = True, picture_width: int = 640):
        self.vision = vision  # CameraVision
        self.camera = camera  # SimCamera
        self.start_pose = start_pose
        self.keep_pictures = keep_pictures
        self.picture_width = picture_width
        self.log = EyesLog()
        self._last_seen: list[tuple[float, float]] = []
        self._last_cue: tuple[float, float] | None = None
        self._standing: tuple[float, float] | None = None  # where the last picture was taken from
        if vision.settings.sharpen:  # boxes alone are no better from down there
            self.look_while_getting_down = self._look_while_getting_down

    def observe(self, in_play: Sequence[str] | None = None) -> DetectionFrame:
        if self.vision.settings.sharpen:
            pose = self._nearest_overview()
        else:
            pose = self._end_nearer_the_cue_ball()
        self.camera.move_to(pose)
        frame = self.vision.observe(in_play)
        self._record(new_turn=True)
        return frame

    def _nearest_overview(self):
        """The spot with the whole table in view that is the shortest walk from here."""
        spec, start = self.vision.spec, self.start_pose
        spots = overview_spots(spec, start.pos[2], start.fov_h, self.camera.size[0] / self.camera.size[1])
        if self._standing is None or not spots:
            return start
        return min(spots, key=lambda pose: walking_distance(self._standing, pose.pos, spec))

    def _end_nearer_the_cue_ball(self):
        # Stand behind one end of the table, at full height: from there 4 or more pockets
        # are always in view, so the camera position can be pinned down. (A spot picked
        # only to be near the balls sometimes saw 2 pockets, and every ball came out
        # several centimetres off.) With sharp=False CameraVision then walks round to the other end.
        pose = self.start_pose
        cue = self._last_cue
        if cue is not None and cue[0] > 0:  # walk to the end nearer the cue ball, like a player
            pose = _walk_round_pose(pose)
        return pose

    def request_better_view(self, request: ViewRequest) -> DetectionFrame:
        frame = self.vision.request_better_view(request)
        self._record(new_turn=False)
        return frame

    def hidden_places(self) -> tuple[tuple[float, float], ...]:
        return self.vision.hidden_places()

    def _look_while_getting_down(self, cue_ball, direction_deg: float) -> DetectionFrame:
        """A few pictures on the way down into the stance, to place the balls exactly."""
        frame = self.vision.look_while_getting_down(cue_ball, direction_deg)
        self._record(new_turn=False, why="getting down")
        return frame

    def _record(self, new_turn: bool, why: str = "closer look") -> None:
        if new_turn:  # observe(): the main look and the one from the other side
            self.log.turns.append([])
            looks = [(look, "main" if i == 0 else "other side") for i, look in enumerate(self.vision.looks)]
        else:  # a closer look at something memory wasn't sure about
            looks = [(self.vision.looks[-1], why)]
        records = [self._record_look(look, why) for look, why in looks]
        records[-1].true_eye = tuple(float(v) for v in self.camera.pose.pos)  # the camera still stands there
        self.log.turns[-1].extend(records)
        self._standing = tuple(self.camera.pose.pos[:2])
        frame = self.vision.last_look.frame
        self.log.frames.append(frame)
        self._last_seen = [d.position for d in frame.detections] or self._last_seen
        cue = [d.position for d in frame.detections if str(d.colour) == "white"]
        self._last_cue = cue[0] if cue else self._last_cue

    def _record_look(self, look, why: str) -> LookRecord:
        image = look.image
        scale = 1.0
        if self.keep_pictures and image.shape[1] > self.picture_width:
            import cv2

            scale = self.picture_width / image.shape[1]
            image = cv2.resize(image, (self.picture_width, round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        boxes = [(d.name, tuple(float(v) * scale for v in d.box), float(d.confidence)) for d in look.pixel_detections]
        eye = tuple(float(v) for v in look.pose_fit.camera.position)
        camera = look.pose_fit.camera
        ahead = camera.R[2]  # the direction the camera looks in
        return LookRecord(image if self.keep_pictures else np.zeros((1, 1, 3), np.uint8), boxes, eye,
                          int(look.pose_fit.landmarks_used), why,
                          facing_deg=float(np.degrees(np.arctan2(ahead[1], ahead[0]))),
                          view_deg=float(np.degrees(2 * np.arctan(camera.width / 2 / camera.fx))))


@lru_cache(maxsize=8)
def overview_spots(spec, eye_height: float, fov_h: float, shape: float) -> tuple:
    """Where to stand to have (nearly) all of the cloth and at least 4 pockets in one picture.

    eye_height: above the cloth; shape: picture width / height. On an American table these are
    the ends and the corners; from the middle of a long side too much is out of the picture.
    """
    from mr147.vision.camera_vision import VisionSettings, candidate_views
    from mr147.vision.locate import PinholeCamera
    from mr147.vision.scene import CameraPose

    hl, hw = spec.length / 2, spec.width / 2
    cloth = np.array([(x, y, 0.0) for x in np.linspace(-hl, hl, 12) for y in np.linspace(-hw, hw, 7)])
    pockets = np.array([(x, y, 0.0) for x, y, _ in spec.pockets])

    def seen(cam, points):
        px = cam.project(points)
        return (np.isfinite(px).all(1) & (px > 10).all(1) & (px[:, 0] < cam.width - 10) & (px[:, 1] < cam.height - 10))

    spots = []
    for x, y in candidate_views(spec, VisionSettings()):
        best, best_seen = None, (0.0, 0)
        for look_at in ((tx, ty, 0.0) for tx in np.linspace(-hl, hl, 13) for ty in np.linspace(-hw, hw, 7)):
            cam = PinholeCamera.looking_at((x, y, eye_height), look_at, fov_h, 1280, round(1280 / shape))
            in_view = float(seen(cam, cloth).mean()), int(seen(cam, pockets).sum())
            if in_view > best_seen:
                best, best_seen = look_at, in_view
        if best_seen[0] >= 0.93 and best_seen[1] >= 4:
            spots.append(CameraPose((x, y, eye_height), tuple(float(v) for v in best), fov_h))
    return tuple(spots)


def walking_distance(a, b, spec) -> float:
    """Metres from one spot to another round the table (half a metre clear of the rails)."""
    hl = spec.length / 2 + spec.cushion_w + spec.rail_w + 0.5
    hw = spec.width / 2 + spec.cushion_w + spec.rail_w + 0.5

    def along(p):  # the nearest point of the path round the table, as metres along it
        x, y = float(np.clip(p[0], -hl, hl)), float(np.clip(p[1], -hw, hw))
        return min((hw + y, hl + x), (hl - x, 2 * hl + hw + y), (hw - y, 3 * hl + 2 * hw - x),
                   (hl + x, 4 * hl + 3 * hw - y))[1]

    apart = abs(along(a) - along(b))
    return min(apart, 4 * (hl + hw) - apart)


def _walk_round_pose(pose):
    """The same spot at the other end of the table (turned half way round the centre)."""
    from mr147.vision.scene import CameraPose

    def turn(p):
        return (-p[0], -p[1], p[2])

    return CameraPose(turn(pose.pos), turn(pose.look_at), pose.fov_h, pose.roll)


def robot_eyes(table: SimulatedPoolTable, finder: str = "rendered", reader: str | None = None,
               ball_set: str = "modern", seed: int = 0, width: int = 1280, height: int = 720,
               camera_effects_on: bool = True, renderer=None, game_table=None, sharp: bool = True,
               names_in_game=None) -> WalkingEyes:
    """The real vision chain looking at the simulated pool table through a rendered head camera.

    `game_table` (mr147.pool.table's GameTable, default American) sets the size and pockets
    the camera sees, e.g. a Chinese 8-ball table. `names_in_game`: the balls this game uses
    ("1".."9" in 9-ball), so that no ball is ever read as another one."""
    from mr147.vision.camera_vision import CameraVision, VisionSettings
    from mr147.vision.pool_balls import PoolBallStyle
    from mr147.vision.scene import CameraPose, Renderer, random_look
    from mr147.vision.sim_camera import PerfectDetector, SimCamera
    from mr147.vision.table import POOL as AMERICAN, pool_spec

    POOL = pool_spec(game_table) if game_table is not None else AMERICAN
    rng = np.random.default_rng(seed)
    look = random_look(rng, POOL)
    look.pool_balls = PoolBallStyle.random(rng, ball_set=ball_set)  # the hall's set (Tony's: modern)
    renderer = renderer or Renderer(width, height, seed=seed)  # Panda3D allows only one per program
    # Standing behind the head rail, eyes ~1.6 m above the floor, looking down the table.
    start = CameraPose((-POOL.length / 2 - 0.45, -0.25, 1.6 - POOL.cloth_height), (0.25, 0.0, 0.0), 65.0)
    camera = SimCamera(renderer, lambda: table.true_table, start, spec=POOL, look=look, seed=seed,
                       camera_effects_on=camera_effects_on)
    if finder == "rendered":
        detector = PerfectDetector(camera, seed=seed)
    else:
        from mr147.vision.detector import YoloDetector

        detector = YoloDetector(finder, reader=reader, ball_set=ball_set, only_on_cloth=False)
    settings = VisionSettings(sharpen=True, views_per_observe=1) if sharp else VisionSettings()
    vision = CameraVision(camera, detector, spec=POOL, settings=settings)
    vision.names_in_game = frozenset(map(str, names_in_game)) if names_in_game is not None else None
    return WalkingEyes(vision, camera, start)
