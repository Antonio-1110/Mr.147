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
from mr147.shot_planner.shot_planner import PlannedShot, PlanSearch
from mr147.table_memory.table_state import TableState


OPTIONS_SHOWN = 5  # shots the page compares side by side
IDEAS_SHOWN = 90  # of all the shots that go in, this many are drawn as faint lines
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


def _exact(p) -> list[float]:
    return [round(float(p[0]) * 1000, 2), round(float(p[1]) * 1000, 2)]  # millimetres, to see small errors


def _strike(shot: Shot) -> dict:
    return {"speed": round(shot.speed, 2), "height": round(shot.height, 2), "side": round(shot.side, 2)}


def _turn(a: Shot, b: Shot) -> float:
    """Degrees from the direction of a to that of b."""
    return (b.direction_deg - a.direction_deg + 180) % 360 - 180


def _where(positions) -> dict[str, list[float]]:
    return {str(ball): _exact(p) for ball, p in positions.items()}


@dataclass
class Event:
    # "look"   what the camera saw            "place"  a ball put down by hand
    # "break"  the break it chose             "body"   how the robot body swings (robot_body.rack_arm)
    # "plan"   the shot it chose, the others  "shot"   what really happened
    #          it considered, and its map     "aim"    the same shot, aimed again after a closer look
    kind: str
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
        self._spots: list[tuple[tuple, PlannedShot, dict]] = []  # ball in hand: (cue ball there, plan, event)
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
                timeline._on_plan(table, plan, planner.last_search)
                return plan

            def plan_between(self, table, goals):
                plan = planner.plan_between(table, goals)
                timeline._on_plan(table, plan, planner.last_search)
                return plan

            def adjust(self, table, plan, goal):
                again = planner.adjust(table, plan, goal)
                timeline._on_aim(table, plan, again, planner.last_search)
                return again

        return _Watched()

    def watch_break_planner(self, planner):
        timeline = self

        class _Watched:
            def __getattr__(self, name):
                return getattr(planner, name)

            def plan(self, rng=None):
                plan = planner.plan(rng)
                timeline._pending_plan = None
                timeline._add(Event("break", {"keeps": round(plan.keeps_table, 2), "leaves": round(plan.leaves_a_shot, 2),
                                              **_strike(plan.shot)}))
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
                timeline._on_place(ball, position)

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
            seen.append({"ball": name, "at": _exact(d.position), "conf": round(d.confidence, 2)})
            if name in truth:
                errors.append(1000 * math.dist(truth[name], d.position))
            else:
                wrong_names += 1
        data = {
            "seen": seen,
            "truth": _where(truth),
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
            "facing": round(record.facing_deg, 1),
            "view": round(record.view_deg, 1),
            "off_mm": None if record.true_eye is None else round(1000 * math.dist(record.eye, record.true_eye), 1),
        }

    def _on_place(self, ball: str, position) -> None:
        self._add(Event("place", {"ball": ball, "at": _xy(position)}))
        if ball != self.physics.table.cue_ball:
            return
        # Ball in hand: a shot was planned from several spots. Say again which one it chose.
        here = [(plan, data) for spot, plan, data in self._spots if math.dist(spot, position) < 1e-6]
        if here and self._pending_plan is not here[-1][0]:
            self._pending_plan = here[-1][0]
            self._add(Event("plan", here[-1][1]))

    def _on_plan(self, table: TableState, plan: PlannedShot | None, search: PlanSearch | None = None) -> None:
        before = self.events[-1] if self.events and self.events[-1].kind == "plan" else None
        self._pending_plan = plan
        belief = {"map": _where(table.positions), "truth": self._truth()}
        if plan is None:
            self._add(Event("plan", {"none": True, **belief}))
            return
        if plan.push_out:
            data = {
                "what": "Push out: nothing good to pot after the break, so roll the cue ball to a spot that has one",
                "target": None, "onto": None, "pocket": None, "chance": 1.0, "next": round(plan.position_quality, 2),
                "path": [_xy(p) for p in plan.cue_ball_path], "stop": _xy(plan.cue_ball_stops_at), "push_out": True,
                **_strike(plan.shot), **belief,
            }
            if before is not None and before.data.get("options"):  # the pots it turned down for this
                data["options"] = [{**o, "played": False} for o in before.data["options"]]
                data["ideas"], data["ways"] = before.data["ideas"], before.data["ways"]
        else:
            data = {"what": self._in_words(plan), **self._shot_data(plan), **self._considered(plan, search), **belief}
        self._spots.append((table.positions.get(self.physics.table.cue_ball, (9.0, 9.0)), plan, data))
        self._add(Event("plan", data))

    def _on_aim(self, table: TableState, plan: PlannedShot, again: PlannedShot | None, search: PlanSearch | None) -> None:
        """After looking again on the way down: the same shot aimed better, or another one after all."""
        if again is None:
            return
        same = (again.target, again.pocket, again.kind, again.combination_onto, again.shot.speed, again.shot.height) == (
            plan.target, plan.pocket, plan.kind, plan.combination_onto, plan.shot.speed, plan.shot.height)
        if not same:
            self._on_plan(table, again, search)
            self.events[-1].data["changed_mind"] = True
            return
        self._pending_plan = again
        self._add(Event("aim", {**self._shot_data(again), "turned_deg": round(_turn(plan.shot, again.shot), 3),
                                "map": _where(table.positions), "truth": self._truth()}))

    def _truth(self) -> dict:
        return _where(self._table.true_table.positions) if self._table else {}

    def _in_words(self, plan: PlannedShot) -> str:
        target = describe(number_of(plan.target), self.ball_set)
        if plan.combination_onto:
            what = f"Combination: hit the {target} into the {describe(number_of(plan.combination_onto), self.ball_set)}"
        elif plan.kind != "kick" and plan.off_a_cushion:
            what = f"Bank the {target} off a cushion"
        elif plan.kind == "kick":
            what = f"Kick (cue ball off a cushion first): pot the {target}"
        else:
            what = f"Pot the {target}"
        return f"{what}, {pocket_name(self.physics.pockets[plan.drops_in])} pocket"

    def _shot_data(self, plan: PlannedShot) -> dict:
        pocket = self.physics.pockets[plan.drops_in]
        return {
            "target": plan.target,
            "onto": plan.combination_onto,
            "how": "bank" if plan.kind == "pot" and plan.off_a_cushion else plan.kind,  # pot, bank, kick, combination
            "pocket": _xy(pocket),
            "pocket_name": pocket_name(pocket),
            "ball_path": [_xy(p) for p in plan.potted_ball_path],
            "chance": round(plan.chance_of_potting, 2),
            "next": round(plan.position_quality, 2),  # the next pot's chance, averaged over where the cue ball may stop
            "score": round(plan.score, 3),
            "path": [_xy(p) for p in plan.cue_ball_path],
            "stop": _xy(plan.cue_ball_stops_at),
            "tries": [[*_xy(p), int(ok)] for p, ok in plan.landings],
            **_strike(plan.shot),
        }

    def _considered(self, plan: PlannedShot, search: PlanSearch | None) -> dict:
        """The best of the other shots it tested, and a sample of all the shots that would go in."""
        if search is None:
            return {"options": [{**self._shot_data(plan), "played": True}], "ideas": [], "ways": 0}

        def way_of(p: PlannedShot):
            return p.target, p.drops_in, p.kind, p.combination_onto

        # The last test counts: a confirmed shot's first score is dropped.
        tested = {(way_of(p), p.shot): p for p in (*search.finalists, *search.confirmed)}
        tested.pop((way_of(plan), plan.shot), None)
        rest = sorted(tested.values(), key=lambda p: p.score, reverse=True)
        best_of_way: dict = {}
        for p in rest:
            best_of_way.setdefault(way_of(p), p)
        best_of_way.pop(way_of(plan), None)
        others = list(best_of_way.values())[: OPTIONS_SHOWN - 1]  # each other pocket first, then more ways to play one
        others += [p for p in rest if all(p is not o for o in others)][: OPTIONS_SHOWN - 1 - len(others)]
        others.sort(key=lambda p: p.score, reverse=True)
        every = max(1, math.ceil(len(search.tried) / IDEAS_SHOWN))
        return {
            "options": [{**self._shot_data(p), "played": p is plan} for p in (plan, *others)],
            "ideas": [[_xy(q) for q in t.cue_ball_path] for t in search.tried[::every]],
            "ways": len(search.tried),
            "tested": len(tested) + 1,
        }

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
            "into": {b: pocket_name(self.physics.pockets[k]) for b, k in zip(result.potted_ball_ids, result.pockets_entered)},
            "speed": round(shot.speed, 2),
            "off": self._arm_error(shot, table.last_shot_played),
        }))
        self._pending_plan = None
        self._spots.clear()

    def _arm_error(self, asked: Shot, played: Shot | None) -> dict | None:
        """How far the cue really was from the shot the planner wanted (from `asked`, for the break)."""
        if played is None:
            return None
        wanted = self._pending_plan.shot if self._pending_plan is not None else asked
        return {"aim_deg": round(_turn(wanted, played), 3), "speed_pct": round(100 * (played.speed / wanted.speed - 1), 1)}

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
