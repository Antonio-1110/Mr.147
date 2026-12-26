"""A replay page of one rack: every look, every plan, every shot, animated.

    timeline = Timeline(physics)
    planner = timeline.watch_planner(planner)
    arm = timeline.watch_table(simulated_table)     # cue arm + hand (ball in hand)
    eyes = timeline.watch_eyes(eyes)               # pool.eyes.WalkingEyes (or the simple camera)
    PoolRobot(eyes, arm, arm, planner, ...).run_rack()
    timeline.write("outputs/rack0.html")

The page shows the table from above with the balls rolling, and next to it the
pictures the robot's head camera took before each shot, with what the ball finder
found. Below: what the robot decided and why, in plain words.

One HTML file with everything inside (pictures as JPEG), no internet needed.
"""

from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

from mr147.interfaces.cue_arm import Shot
from mr147.physics import PhysicsSimulator
from mr147.pool.balls import describe, number_of
from mr147.pool.simulated_table import SimulatedPoolTable
from mr147.pool.table import CLOTH_HEIGHT
from mr147.shot_planner.shot_planner import PlannedShot
from mr147.table_memory.table_state import TableState


MOTION_FPS = 120.0  # balls at 3 m/s move 25 mm a frame, so they visibly touch before they part

POCKET_NAMES = {  # by position, for people (x along the table, y across; the break is from x < 0)
    (-1, -1): "bottom-left corner", (0, -1): "bottom side", (1, -1): "bottom-right corner",
    (-1, 1): "top-left corner", (0, 1): "top side", (1, 1): "top-right corner",
}


def pocket_name(position) -> str:
    x, y = position
    return POCKET_NAMES[(0 if abs(x) < 0.1 else (1 if x > 0 else -1), 1 if y > 0 else -1)]


def _xy(p) -> list[int]:
    return [round(float(p[0]) * 1000), round(float(p[1]) * 1000)]  # millimetres


@dataclass
class Event:
    kind: str  # "look", "plan", "place", "body", "shot"
    data: dict = field(default_factory=dict)


class Timeline:
    def __init__(self, physics: PhysicsSimulator, title: str = "9-ball", ball_set: str = "modern"):
        self.physics = physics
        self.ball_set = ball_set
        self.title = title
        self.events: list[Event] = []
        self.on_event = lambda event: None  # told about each event as it happens (pool.live)
        self._table: SimulatedPoolTable | None = None
        self._pending_plan: PlannedShot | None = None
        self.robot: dict | None = None  # how to draw the robot body, if one plays (robot_body.rack_arm)
        self.colours: dict[str, str] = {}  # the rendered hall's cloth and rail, so the page matches the pictures

    def _add(self, event: Event) -> None:
        self.events.append(event)
        self.on_event(event)

    # ---- hooks ---------------------------------------------------------------------------

    def watch_planner(self, planner):
        timeline = self

        class _Watched:
            def __getattr__(self, name):
                return getattr(planner, name)

            def plan_push_out(self, table, goal):
                plan = planner.plan_push_out(table, goal)
                timeline._on_plan(table, plan)
                return plan

            def plan_for(self, table, goal):
                plan = planner.plan_for(table, goal)
                timeline._on_plan(table, plan)
                return plan

        return _Watched()

    def watch_table(self, table: SimulatedPoolTable):
        """The simulated table as cue arm and hand: notes each shot's motion and each ball placed."""
        if not table.motion_fps:
            table.motion_fps = MOTION_FPS
        self._table = table
        timeline = self

        class _Watched:
            def __getattr__(self, name):
                return getattr(table, name)

            def play(self, shot: Shot) -> None:
                before = table.true_table
                table.play(shot)
                timeline._on_shot(before, shot, table)

            def place_ball(self, ball, position) -> None:
                table.place_ball(ball, position)
                timeline._add(Event("place", {"ball": ball, "at": _xy(position)}))

        return _Watched()

    def watch_eyes(self, eyes):
        timeline = self
        look = getattr(getattr(eyes, "camera", None), "look", None)
        if look is not None:
            def hex_of(rgb):
                return "#" + "".join(f"{round(255 * min(1.0, max(0.0, c))):02x}" for c in rgb)

            self.colours = {"cloth": hex_of(look.cloth_rgb), "rail": hex_of(look.wood_rgb)}

        class _Watched:
            def __getattr__(self, name):
                return getattr(eyes, name)

            def observe(self, in_play=None):
                frame = eyes.observe(in_play)
                timeline._on_look(eyes, frame, new_turn=True)
                return frame

            def request_better_view(self, request):
                frame = eyes.request_better_view(request)
                timeline._on_look(eyes, frame, new_turn=False, reasons=list(request.reasons))
                return frame

        if hasattr(eyes, "look_while_getting_down"):
            def look_while_getting_down(cue_ball, direction_deg):
                frame = eyes.look_while_getting_down(cue_ball, direction_deg)
                timeline._on_look(eyes, frame, new_turn=False, reasons=["getting down on the shot"])
                return frame

            watched = _Watched()
            watched.look_while_getting_down = look_while_getting_down
            return watched
        return _Watched()

    def with_body(self, arm, true_table):
        """The robot body swings the cue where it can reach (needs the `robot` extra). Wraps a cue arm."""
        from mr147.robot_body.body import RobotBody
        from mr147.robot_body.rack_arm import BodyWhenItReaches, drawing_of

        body = RobotBody(self.physics.table)
        self.robot = drawing_of(body)
        return BodyWhenItReaches(body, true_table, arm, lambda swing: self._add(Event("body", swing)))

    # ---- recording -----------------------------------------------------------------------

    def _on_look(self, eyes, frame, new_turn: bool, reasons: list[str] | None = None) -> None:
        truth = self._table.true_table.positions if self._table else {}
        seen, errors, wrong_names = [], [], 0
        for d in frame.detections:
            name = str(d.colour)
            seen.append({"ball": name, "at": _xy(d.position), "conf": round(d.confidence, 2)})
            if name in truth:
                errors.append(1000 * math.dist(truth[name], d.position))
            else:
                wrong_names += 1
        data = {
            "seen": seen,
            "new_turn": new_turn,
            "reasons": reasons or [],
            "median_mm": round(median(errors), 1) if errors else None,
            "worst_mm": round(max(errors), 1) if errors else None,
            "missed": sorted(set(truth) - {str(d.colour) for d in frame.detections}),
            "wrong_names": wrong_names,
            "pictures": [],
        }
        log = getattr(eyes, "log", None)
        if log is not None and log.turns:
            records = log.turns[-1] if new_turn else log.turns[-1][-1:]
            data["pictures"] = [self._picture(r) for r in records]
            if reasons == ["lining up the shot"]:
                for p in data["pictures"]:
                    p["why"] = "line up"
        self._add(Event("look", data))

    @staticmethod
    def _picture(record) -> dict:
        import cv2

        ok, jpg = cv2.imencode(".jpg", record.image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 72])
        h, w = record.image.shape[:2]
        return {
            "jpg": base64.b64encode(jpg.tobytes()).decode() if ok else "",
            "w": w, "h": h,
            "boxes": [[name, [round(v) for v in box], round(conf, 2)] for name, box, conf in record.boxes],
            "eye": _xy(record.eye[:2]),
            "eye_height": round(record.eye[2] + CLOTH_HEIGHT, 2),  # above the floor
            "pockets": record.pockets_used,
            "why": record.why,
        }

    def _on_plan(self, table: TableState, plan: PlannedShot | None) -> None:
        self._pending_plan = plan
        if plan is None:
            self._add(Event("plan", {"none": True}))
            return
        if plan.push_out:
            self._add(Event("plan", {
                "what": "Push out: nothing to pot after the break, so roll the cue ball to a spot that has one",
                "target": None, "onto": None, "pocket": None, "chance": 1.0,
                "next": round(plan.position_quality, 2), "speed": round(plan.shot.speed, 2), "spin": "centre",
                "path": [_xy(p) for p in plan.cue_ball_path], "stop": _xy(plan.cue_ball_stops_at), "push_out": True,
            }))
            return
        pocket = self.physics.pockets[plan.drops_in]
        target = describe(number_of(plan.target), self.ball_set)
        if plan.combination_onto:
            what = f"Combination: hit the {target} into the {describe(number_of(plan.combination_onto), self.ball_set)}"
        elif plan.kind != "kick" and plan.off_a_cushion:
            what = f"Bank the {target} off a cushion"
        elif plan.kind == "kick":
            what = f"Kick (cue ball off a cushion first): pot the {target}"
        else:
            what = f"Pot the {target}"
        self._add(Event("plan", {
            "what": f"{what}, {pocket_name(pocket)} pocket",
            "target": plan.target,
            "onto": plan.combination_onto,
            "pocket": _xy(pocket),
            "ball_path": [_xy(p) for p in plan.potted_ball_path],
            "chance": round(plan.chance_of_potting, 2),
            "next": round(plan.chance_break_continues, 2),
            "speed": round(plan.shot.speed, 2),
            "spin": "follow" if plan.shot.height > 0.1 else ("screw (draw)" if plan.shot.height < -0.1 else "centre"),
            "path": [_xy(p) for p in plan.cue_ball_path],
            "stop": _xy(plan.cue_ball_stops_at),
        }))

    def _on_shot(self, before: TableState, shot: Shot, table: SimulatedPoolTable) -> None:
        result = table.last_result
        frames = table.last_motion
        balls = sorted(before.positions)
        # One row per frame: every ball's x, y in mm, or null once it is down.
        rows = [[_xy(f[b]) if b in f else None for b in balls] for f in frames]
        self._add(Event("shot", {
            "balls": balls,
            "frames": rows,
            "potted": list(result.potted_ball_ids),
            "first_hit": result.first_ball_hit,
            "speed": round(shot.speed, 2),
        }))

    # ---- writing -------------------------------------------------------------------------

    def to_json(self, summary: str) -> dict:
        t = self.physics.table
        return {
            "title": self.title,
            "ball_set": self.ball_set,
            "colours": self.colours,
            "summary": summary,
            "fps": self._table.motion_fps if self._table else MOTION_FPS,
            "robot": self.robot,
            "table": {"length": round(t.length * 1000), "width": round(t.width * 1000),
                      "ball_r": round(t.ball_radius * 1000, 2),
                      "pockets": [_xy(p) for p in self.physics.pockets],
                      "corner_r": round(t.corner_pocket_opening * 500), "side_r": round(t.middle_pocket_opening * 500),
                      "pocket_r": [round(r * 1000, 1) for r in self.physics.pocket_radii],
                      "cushions": [_xy(p) for p in self.physics.cushion_outline()],
                      "name": t.name},
            "events": [{"kind": e.kind, **e.data} for e in self.events],
        }

    def page(self, summary: str = "", live: int | None = None) -> str:
        """The page as HTML. live=rack number: with no events in it; it asks the live server for them."""
        from mr147.pool.replay_page import PAGE

        data = self.to_json(summary)
        if live is not None:
            data.update(events=[], live=live)
        return PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))

    def write(self, path: str | Path, summary: str = "") -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.page(summary), encoding="utf-8")
        return path
