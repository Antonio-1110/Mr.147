"""Pool through the vision -> memory link: ball numbers, one of each, pool checks."""

import math
from collections import Counter

import numpy as np
import pytest

from mr147.interfaces.vision import Detection, DetectionFrame
from mr147.table_memory import POOL_BALLS, TableMemory, TableState
from mr147.vision import table as T
from mr147.vision.camera_vision import CameraVision, merge_frames
from mr147.vision.detector import PixelDetection, group_boxes
from mr147.vision.identify import assign_names, name_limits
from mr147.vision.layouts import pool_scatter
from mr147.vision.locate import PinholeCamera
from mr147.vision.scene import CameraPose
from mr147.vision.sim_camera import PerfectDetector, SimCamera

# ---------------------------------------------------------------- naming the balls


def test_three_balls_called_8_get_one_8_each_number_once():
    scores = [
        {"8": 0.9},  # surely the 8
        {"8": 0.6, "4": 0.3},  # dark purple 4 mistaken for the 8
        {"8": 0.5, "15": 0.2, "12": 0.1},  # maroon stripe
    ]
    names = [n for n, _ in assign_names(scores, name_limits("pool"))]
    assert names == ["8", "4", "15"]


def test_a_ball_with_no_good_name_left_is_marked_unsure():
    scores = [{"8": 0.9}, {"8": 0.8}]  # the second has no other suggestion
    (n1, s1), (n2, s2) = assign_names(scores, name_limits("pool"))
    assert n1 == "8" and n2 != "8"
    assert s2 < 0.05  # memory will ask for a closer look at it


def test_snooker_allows_15_reds_but_one_black():
    scores = [{"red": 0.9}] * 15 + [{"black": 0.9, "red": 0.1}, {"black": 0.7, "blue": 0.2}]
    names = [n for n, _ in assign_names(scores, name_limits("snooker"))]
    assert names.count("red") == 15 and names.count("black") == 1 and names[-1] == "blue"


def test_boxes_on_the_same_ball_become_one_box_with_alternatives():
    found = [
        PixelDetection("8", (100, 100, 120, 120), 0.6),
        PixelDetection("4", (101, 100, 121, 120), 0.3),
        PixelDetection("2", (300, 100, 320, 120), 0.9),
        PixelDetection("pocket", (99, 99, 122, 121), 0.8),  # never merged with a ball
    ]
    grouped = group_boxes(found)
    by_name = {g.name: g for g in grouped}
    assert set(by_name) == {"8", "2", "pocket"}
    assert by_name["8"].alternatives == (("8", 0.6), ("4", 0.3))


# ---------------------------------------------------------------- pool table memory


def pool_frame(*balls) -> DetectionFrame:
    return DetectionFrame(tuple(Detection(name, x, y) for name, x, y in balls), game="pool")


START = [("white", -0.6, 0.0), ("1", 0.5, 0.0), ("8", 0.6, 0.2), ("3", 0.8, -0.3), ("11", -0.2, 0.4)]


def test_pool_first_look_counts_missing_balls_as_potted():
    memory = TableMemory(balls=POOL_BALLS)
    check = memory.first_look(pool_frame(*START))
    assert check.accepted
    assert set(check.table.positions) == {"white", "1", "8", "3", "11"}
    assert memory.number_potted() == 11  # 15 object balls, 4 seen


def test_pool_memory_rejects_two_8_balls_and_unknown_names():
    memory = TableMemory(balls=POOL_BALLS)
    check = memory.first_look(pool_frame(*START, ("8", -0.9, -0.4), ("red", 0.0, 0.5)))
    assert not check.accepted
    text = " ".join(check.view_request.reasons)
    assert "2 8 balls" in text and "'red' is not a pool ball" in text


def test_pool_shot_pots_the_planned_ball():
    memory = TableMemory(balls=POOL_BALLS)
    memory.first_look(pool_frame(*START))
    after = [b for b in START if b[0] != "3"]
    check = memory.after_shot(pool_frame(*after), planned_pots=["3"])
    assert check.accepted and check.potted == {"3": 1}
    # A ball can't come back.
    check = memory.after_shot(pool_frame(*START), planned_pots=[])
    assert not check.accepted


def test_merging_two_looks_that_disagree_on_the_number_leaves_it_unsure():
    cam = PinholeCamera.looking_at((-1.8, -1.1, 0.8), (0, 0, 0), 65, 1280, 720)
    old = DetectionFrame((Detection("8", 0.5, 0.1, 0.8, (("8", 0.8), ("4", 0.1))),), game="pool")
    new = DetectionFrame((Detection("4", 0.501, 0.1, 0.7, (("4", 0.7),)),), game="pool")
    merged = merge_frames(old, cam, new, cam, T.POOL)
    (d,) = merged.detections
    assert d.colour in ("8", "4") and d.confidence < 0.5  # unsure: memory will ask for another look


# ---------------------------------------------------------------- the whole chain, rendered


@pytest.fixture
def pool_table_and_vision(renderer):
    rng = np.random.default_rng(7)
    balls = pool_scatter(rng)
    while len(balls) < 8 or not any(b.name == "cue" for b in balls):
        balls = pool_scatter(rng)
    table = TableState({("white" if b.name == "cue" else b.name): (b.x, b.y) for b in balls})
    start = CameraPose((-1.75, -1.15, 0.75), (0.0, 0.0, 0.0), 65.0)
    cam = SimCamera(renderer, lambda: table, start, spec=T.POOL, seed=2)
    return table, CameraVision(cam, PerfectDetector(cam, seed=2), spec=T.POOL)


def test_rendered_pool_table_reaches_memory_with_ball_numbers(pool_table_and_vision):
    table, vision = pool_table_and_vision
    frame = vision.observe()
    assert frame.game == "pool"
    names = [str(d.colour) for d in frame.detections]
    assert len(names) == len(set(names))  # every number at most once
    assert set(names) <= set(table.positions)
    assert len(names) >= len(table.positions) - 1  # at most one ball hidden from both sides
    errors = [math.dist(d.position, table.positions[str(d.colour)]) for d in frame.detections]
    assert np.median(errors) < 0.015 and max(errors) < 0.04

    memory = TableMemory(balls=POOL_BALLS)
    check = memory.first_look(frame, trust_camera=True)
    assert check.accepted and set(check.table.positions) == set(names)


# ---------------------------------------------------------------- who filters what


def test_vision_drops_balls_on_the_next_table():
    from mr147.vision.locate import PoseFit

    cam = PinholeCamera.looking_at((-1.8, -1.2, 0.8), (0.5, 0, 0), 75, 1280, 720)
    vision = CameraVision(camera=None, detector=None, spec=T.POOL)
    ours = cam.ball_box(0.3, 0.1, T.POOL.ball_r)
    next_table = cam.ball_box(1.9, 0.3, T.POOL.ball_r)  # 0.6 m past the far cushion
    found = [PixelDetection("5", tuple(ours), 0.9), PixelDetection("9", tuple(next_table), 0.9)]
    frame = vision.to_frame(found, PoseFit(cam, 4, 0.5, {}))
    assert [str(d.colour) for d in frame.detections] == ["5"]
    assert vision.dropped_off_table == 1


def test_potted_numbers_are_avoided_unless_vision_is_sure():
    limits = name_limits("pool")
    in_play = {"white": 1, "8": 1, "12": 1}  # the 4 was potted
    names = assign_names([{"8": 0.9}, {"4": 0.5, "12": 0.3}], limits, in_play)
    assert [n for n, _ in names] == ["8", "12"]  # unsure "4" -> next-best live number
    (name, score), = assign_names([{"4": 0.98}], limits, in_play)
    assert name == "4" and score < 0.1  # a near-certain 4 stays, flagged for the memory


def test_memory_tells_vision_what_is_still_in_play():
    memory = TableMemory(balls=POOL_BALLS)
    assert memory.in_play() is None  # before the first look anything is possible
    memory.first_look(pool_frame(*START))
    after = [b for b in START if b[0] != "3"]
    memory.after_shot(pool_frame(*after), planned_pots=["3"])
    assert sorted(memory.in_play()) == sorted(["white", "1", "8", "11"])
    # A rejected frame carries the list, so vision's next look avoids potted numbers.
    check = memory.after_shot(pool_frame(*after, ("3", 0.9, 0.1)), planned_pots=[])
    assert not check.accepted and "3" not in check.view_request.in_play


def test_snooker_in_play_keeps_colours_that_get_respotted():
    from mr147.snooker.balls import Colour
    from mr147.snooker.table import SPOTS

    memory = TableMemory()
    start = [(Colour.WHITE, 0.0, 0.0), (Colour.RED, 0.5, 0.3), (Colour.RED, 0.8, -0.4),
             (Colour.BLACK, *SPOTS[Colour.BLACK])]
    memory.first_look(DetectionFrame(tuple(Detection(c, x, y) for c, x, y in start)))
    in_play = memory.in_play()
    assert in_play.count("red") == 2 and "pink" in in_play  # pink could be respotted


def test_nine_ball_never_reads_the_8_as_a_14():
    """The trained reader once called the 8 a 14 at the end of a 9-ball rack, and the robot shot at the 9."""
    from mr147.vision.camera_vision import name_balls

    placed = [(0.0, 0.0, {"14": 0.93, "8": 0.02}), (0.5, 0.0, {"9": 0.95}), (0.2, 0.2, {"white": 0.99})]
    left = Counter({"8": 1, "9": 1})
    assert name_balls(placed, "pool", left)[0].colour == "14"  # all 15 balls possible: as it was
    nine_ball = frozenset(map(str, range(1, 10)))
    named = name_balls(placed, "pool", left, nine_ball)
    assert [d.colour for d in named] == ["8", "9", "white"]
    assert named[0].confidence == pytest.approx(0.95)
    unseen = name_balls([(0.0, 0.0, {"14": 0.9})], "pool", left, nine_ball)[0]
    assert unseen.colour in left and unseen.confidence < 0.1  # no idea which: memory asks for another look


# ---------------------------------------------------------------- balls hidden in the rack, balls that didn't move


def test_a_ball_hidden_in_the_9_ball_rack_is_not_written_off():
    from mr147.table_memory import NINE_BALL_BALLS

    memory = TableMemory(balls=NINE_BALL_BALLS)
    rack = [("white", -0.6, 0.0)] + [(str(n), 0.6 + 0.06 * n, 0.0) for n in range(1, 8)]  # 8 and 9 out of sight
    check = memory.first_look(pool_frame(*rack), racked=True)
    assert check.accepted and not check.potted
    assert sorted(memory.in_play()) == [*"123456789", "white"]
    after_break = pool_frame(("white", 0.0, 0.0), *((str(n), -1.0 + 0.2 * n, 0.3) for n in (1, 2, 3, 4, 5, 6, 8, 9)))
    check = memory.after_shot(after_break, planned_pots=None)
    assert check.accepted and check.potted == Counter({"7": 1})
    assert sorted(memory.in_play()) == [*"12345689", "white"]


def reading(x, y, **scores):
    ranked = tuple(sorted(((n[1:], v) for n, v in scores.items()), key=lambda kv: -kv[1]))
    return Detection(ranked[0][0], x, y, ranked[0][1], ranked)


def test_a_ball_that_lies_still_keeps_what_was_read_before():
    from mr147.vision.camera_vision import BallHistory, name_balls

    history = BallHistory(not_moved=0.015)
    history.new_turn(DetectionFrame((reading(0.5, 0.2, _7=0.95, _1=0.04),)))
    blurred = {"1": 0.5, "7": 0.3}
    still, = name_balls([(0.503, 0.2, blurred)], "pool", history=history)
    assert still.colour == "7" and still.confidence > 0.8
    assert dict(still.alternatives) == blurred  # only what this picture says, so nothing is counted twice
    moved, = name_balls([(0.55, 0.2, blurred)], "pool", history=history)
    assert moved.colour == "1" and moved.confidence == 0.5


def test_a_clear_new_answer_beats_the_history():
    from mr147.vision.camera_vision import BallHistory, name_balls

    history = BallHistory(not_moved=0.015)
    history.new_turn(DetectionFrame((reading(0.5, 0.2, _7=0.97),)))
    other, = name_balls([(0.5, 0.2, {"3": 0.99})], "pool", history=history)
    assert other.colour == "3"


def test_repeating_a_weak_guess_does_not_make_it_sure():
    from mr147.vision.camera_vision import BallHistory, name_balls

    history = BallHistory(not_moved=0.015)
    for _ in range(10):
        history.new_turn(DetectionFrame((reading(0.5, 0.2, _3=0.5, _4=0.5),)))
    ball, = name_balls([(0.5, 0.2, {"3": 0.5, "4": 0.5})], "pool", history=history)
    assert ball.confidence < 0.55


def test_hidden_places_are_out_of_the_picture_or_behind_a_ball():
    from mr147.vision.camera_vision import Look
    from mr147.vision.locate import PoseFit

    cam = PinholeCamera.looking_at((-1.72, -0.25, 0.8), (0.25, 0, 0), 65, 1280, 720)
    vision = CameraVision(camera=None, detector=None, spec=T.POOL)
    frame = pool_frame(("white", 0.0, 0.0))
    look = Look(None, [], PoseFit(cam, 4, 0.5, {}), frame, pinned=True)
    vision.last_look, vision.looks = look, [look]
    hidden = vision.hidden_places(looks_needed=1)
    assert any(x < -1.0 and y > 0.4 for x, y in hidden)  # the corner beside the robot
    assert not any(x > 0.5 and abs(y) > 0.4 for x, y in hidden)  # the far corners are in plain view
    # One look isn't enough to call a ball gone: the finder can miss it.
    assert any(x > 0.5 and abs(y) > 0.4 for x, y in vision.hidden_places())


def test_after_the_break_the_robot_looks_where_a_missing_ball_could_hide():
    from mr147.pool.robot import PoolRobot
    from mr147.table_memory import NINE_BALL_BALLS

    asked = []

    class Eyes:
        def hidden_places(self):
            return ((-1.1, 0.5),)

        def request_better_view(self, request):
            asked.append(request)
            return pool_frame(*((str(d.colour), *d.position) for d in everything.detections))

    robot = PoolRobot.__new__(PoolRobot)
    robot.vision, robot.memory = Eyes(), TableMemory(balls=NINE_BALL_BALLS)
    everything = pool_frame(("white", -0.6, 0.0), *((str(n), -1.0 + 0.2 * n, 0.3) for n in range(1, 10)))
    robot.memory.first_look(everything)
    robot.looks_for_vanished = 2
    assert robot._check_what_vanished(everything) is everything and not asked
    without_4 = DetectionFrame(tuple(d for d in everything.detections if d.colour != "4"), game="pool")
    found = robot._check_what_vanished(without_4)
    assert {str(d.colour) for d in found.detections} >= {"4"}
    assert len(asked) == 1 and asked[0].look_closer == ((-1.1, 0.5),)  # found: no second extra look


def test_a_ball_wrongly_counted_as_potted_comes_back_when_the_picture_is_sure():
    from mr147.table_memory import NINE_BALL_BALLS

    def after(score):
        memory = TableMemory(balls=NINE_BALL_BALLS)
        places = {str(n): (-1.0 + 0.2 * n, 0.3) for n in range(1, 10)} | {"white": (0.0, 0.0)}
        frame = pool_frame(*((n, *p) for n, p in places.items()))
        memory.first_look(frame, racked=True)
        without_6 = DetectionFrame(tuple(d for d in frame.detections if d.colour != "6"), game="pool")
        assert memory.after_shot(without_6, planned_pots=None).potted == Counter({"6": 1})
        # The 6 was only out of sight. Vision marks it down (0.05) because memory says it is gone.
        six = Detection("6", *places["6"], 0.05 * score, (("6", score),))
        seen = DetectionFrame((*(d for d in without_6.detections if d.colour != "1"), six), game="pool")
        return memory, memory.after_shot(seen, planned_pots=["1"])

    memory, check = after(0.98)
    assert check.accepted and check.potted == Counter({"1": 1}) and check.came_back == Counter({"6": 1})
    assert memory.number_potted("6") == 0 and "6" in memory.in_play()
    _, check = after(0.6)  # may be another ball misread: look again
    assert not check.accepted


def test_a_ball_that_lies_still_can_be_given_its_right_name_later():
    from mr147.table_memory import NINE_BALL_BALLS

    memory = TableMemory(balls=NINE_BALL_BALLS)
    places = {str(n): (-1.0 + 0.2 * n, 0.3) for n in range(1, 10)} | {"white": (0.0, 0.0)}
    memory.first_look(pool_frame(*((n, *p) for n, p in places.items())), racked=True)
    after_break = {n: p for n, p in places.items() if n != "7"}  # really the 4 went, and this "4" is the 7
    assert memory.after_shot(pool_frame(*((n, *p) for n, p in after_break.items())), planned_pots=None).accepted

    def look(score, moved=0.0):
        rest = [d for d in pool_frame(*((n, *p) for n, p in after_break.items())).detections if d.colour not in "14"]
        x, y = places["4"]
        return DetectionFrame((*rest, Detection("7", x + moved, y, 0.05 * score, (("7", score),))), game="pool")

    assert not memory.after_shot(look(0.4), planned_pots=["1"]).accepted  # not sure enough
    assert not memory.after_shot(look(0.8, moved=0.1), planned_pots=["1"]).accepted  # another place
    check = memory.after_shot(look(0.8), planned_pots=["1"])
    assert check.accepted and check.potted == Counter({"1": 1})
    assert check.came_back == Counter({"7": 1}) and check.never_there == Counter({"4": 1})
    assert "7" in memory.in_play() and "4" not in memory.in_play() and memory.number_potted("4") == 1


def test_one_picture_that_misses_a_ball_does_not_undo_two_that_showed_it():
    cam = PinholeCamera.looking_at((-1.72, -0.25, 0.8), (0.25, 0, 0), 65, 1280, 720)
    old, new = pool_frame(("white", 0.0, 0.0), ("8", 0.4, 0.2)), pool_frame(("white", 0.0, 0.0))

    def names(times):
        return {str(d.colour) for d in merge_frames(old, cam, new, cam, T.POOL, times_seen=lambda xy: times).detections}

    assert names(1) == {"white"} and names(2) == {"white", "8"}


def test_closer_look_shows_pockets_and_does_not_repeat_itself():
    from mr147.vision.camera_vision import choose_view

    target = (-1.2, 0.58)  # beside a corner pocket
    pose = choose_view([target], [target], T.POOL)
    cam = PinholeCamera.from_pose(pose, 1280, 720)
    assert cam.sees((*target, 0.03))
    assert sum(cam.sees((x, y, 0.0)) for x, y, _ in T.POOL.pockets) >= 3
    again = choose_view([target], [target], T.POOL, stood=[np.array(pose.pos)])
    assert np.linalg.norm(np.array(again.pos) - pose.pos) > 0.5


def test_an_unclear_ball_makes_the_robot_lean_over_the_table():
    from dataclasses import replace

    from mr147.vision.camera_vision import VisionSettings, choose_view, is_leaning

    ball, others = (0.3, 0.1), [(0.9, 0.4), (-0.4, -0.3), (0.1, -0.35), (0.6, -0.1)]
    pose = choose_view([ball], [ball, *others], T.POOL, which_ball=True)
    upright = choose_view([ball], [ball, *others], T.POOL, replace(VisionSettings(), lean_over=False))
    assert is_leaning(pose.pos, T.POOL) and not is_leaning(upright.pos, T.POOL)
    big, small = (PinholeCamera.from_pose(p, 1280, 720).ball_box(*ball, T.POOL.ball_r) for p in (pose, upright))
    assert big[2] - big[0] > 1.4 * (small[2] - small[0])  # the ball really is bigger in the picture


def test_a_picture_from_an_unsure_spot_still_helps_to_name_the_balls():
    from mr147.vision.camera_vision import read_again

    known = DetectionFrame((Detection("3", 0.0, 0.0, 0.5, (("3", 0.5), ("7", 0.45))),
                            Detection("5", 0.5, 0.0, 0.9, (("5", 0.9),))), game="pool")
    # A few centimetres off, and marked down for it, but it clearly shows a 7.
    new = DetectionFrame((Detection("7", 0.03, 0.02, 0.6, (("7", 0.6),)),), game="pool")
    frame = read_again(known, new, T.POOL)
    assert [str(d.colour) for d in frame.detections] == ["7", "5"]
    assert [d.position for d in frame.detections] == [(0.0, 0.0), (0.5, 0.0)]


def test_memory_says_which_balls_are_unclear():
    from mr147.table_memory import NINE_BALL_BALLS

    memory = TableMemory(balls=NINE_BALL_BALLS)
    check = memory.first_look(DetectionFrame((Detection("white", -0.5, 0.0, 0.9), Detection("7", 0.2, 0.1, 0.4),
                                              Detection("3", 0.6, 0.1, 0.2), Detection("5", 0.9, 0.1, 0.9)), game="pool"))
    assert check.view_request.unclear == ((0.6, 0.1), (0.2, 0.1))
