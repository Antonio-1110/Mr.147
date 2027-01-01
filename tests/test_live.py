"""The live page's side of the conversation: news as it happens, one shot at a time, new racks."""

import json
import threading
import time
import urllib.request

import pytest

from mr147.pool.live import LiveShow, NewRackAsked, serve
from mr147.pool.replay import Event


class FakeTimeline:
    on_event = None

    def page(self, summary, live):
        return f"<html>rack {live}</html>"


@pytest.fixture
def show():
    show = LiveShow()
    show.seeds = show.racks(7)
    assert next(show.seeds) == 7
    show.start(FakeTimeline())
    return show


def in_background(work):
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


def test_the_robot_waits_until_its_shot_has_been_watched(show):
    robot = in_background(lambda: show._on_event(Event("shot", {"balls": []})))
    time.sleep(0.1)
    assert robot.is_alive()
    assert [e["kind"] for e in json.loads(show.news(1, 0, 1))["events"]] == ["shot"]
    show.shown(1, 1)
    robot.join(2)
    assert not robot.is_alive()


def test_only_news_the_page_has_not_had(show):
    show._on_event(Event("look", {}))
    show._on_event(Event("plan", {}))
    assert [e["kind"] for e in json.loads(show.news(1, 1, 1))["events"]] == ["plan"]
    assert json.loads(show.news(1, 2, 0.01))["events"] == []
    show.finish("Cleared")
    assert json.loads(show.news(1, 2, 1))["summary"] == "Cleared"


def test_new_rack_stops_the_one_being_played(show):
    stopped = []

    def play():
        try:
            show._on_event(Event("shot", {}))
        except NewRackAsked:
            stopped.append(True)

    robot = in_background(play)
    show.ask_new_rack(99)  # an old tab: nothing happens
    time.sleep(0.05)
    assert robot.is_alive()
    show.ask_new_rack(1)
    robot.join(2)
    assert stopped
    next(show.seeds)
    assert show.rack == 2 and "Racking" in show.page()
    assert json.loads(show.news(1, 0, 1))["rack"] == 2  # tells an old tab to reload


def test_over_the_web(show):
    server = serve(show, port=0)
    address = f"http://127.0.0.1:{server.server_address[1]}"
    assert urllib.request.urlopen(address + "/").read() == b"<html>rack 1</html>"
    show._on_event(Event("look", {"seen": []}))
    news = json.load(urllib.request.urlopen(address + "/news?rack=1&seen=0"))
    assert news["events"] == [{"kind": "look", "seen": []}]
    urllib.request.urlopen(urllib.request.Request(address + "/shown?rack=1&shots=3", method="POST"))
    assert show._shown == 3
    server.shutdown()


def test_a_page_from_before_a_restart_is_told_to_reload():
    restarted = LiveShow(racks_before=1000)
    next(restarted.racks(7))
    assert json.loads(restarted.news(1, 5, 1)) == {"rack": 1001, "events": [], "summary": None}
