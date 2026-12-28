"""Watch the robot play live: a small web server on this computer feeds the replay page as it happens.

    uv run --extra robot python -m mr147.pool.play --live

The simulator and the page take turns. The robot looks at the table and chooses its shot
while you watch it stand there; the next turn only starts once the page has shown the last
one (so pausing the page pauses the robot, and with no page open it waits).

The simulation stays on the main thread (the 3D renderer needs that); the web server runs beside it.
"""

import json
import random
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

PORT = 8147
WAIT_S = 15.0  # how long a page's question for news stays open

SETTING_UP = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="1">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Mr. 147 live</title>
<style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:#20262b;color:#e4ecea;font:18px system-ui,sans-serif}</style>
</head><body><p>Racking the balls&hellip; (the first time takes a little longer)</p></body></html>"""


class NewRackAsked(Exception):
    """Someone pressed "New rack": drop the one being played."""


class LiveShow:
    """What has happened in the rack so far, and who has seen it. Shared by the simulator and the web server."""

    def __init__(self, racks_before: int = 0):
        """racks_before: racks are numbered on from here. A new number after every restart makes a
        page left open from before notice, and reload."""
        self._news = threading.Condition()
        self.rack = racks_before
        self.timeline = None
        self._events: list[str] = []  # as JSON, in order
        self._shots = 0
        self._shown = 0  # shots the page has finished showing
        self._new_rack = False
        self.summary: str | None = None  # set when the rack is over

    # ---- the simulator's side --------------------------------------------------------------

    def racks(self, first_seed: int) -> Iterator[int]:
        """The seed of each rack to play: the first one, then a random one whenever the page asks."""
        seed = first_seed
        while True:
            with self._news:
                self.rack += 1
                self.timeline, self.summary, self._new_rack = None, None, False
                self._events, self._shots, self._shown = [], 0, 0
            yield seed
            with self._news:
                self._news.wait_for(lambda: self._new_rack)
            seed = random.randrange(1_000_000)

    def start(self, timeline) -> None:
        with self._news:
            self.timeline = timeline
            timeline.on_event = self._on_event
            self._news.notify_all()

    def finish(self, summary: str) -> None:
        with self._news:
            self.summary = summary
            self._news.notify_all()

    def _on_event(self, event) -> None:
        text = json.dumps({"kind": event.kind, **event.data}, separators=(",", ":"))
        with self._news:
            if self._new_rack:
                raise NewRackAsked
            self._events.append(text)
            self._shots += event.kind == "shot"
            self._news.notify_all()
            if event.kind == "shot":  # the next turn starts when this shot has been watched
                self._news.wait_for(lambda: self._new_rack or self._shown >= self._shots)
                if self._new_rack:
                    raise NewRackAsked

    # ---- the page's side -------------------------------------------------------------------

    def page(self) -> str:
        with self._news:
            timeline, rack = self.timeline, self.rack
        if timeline is None:
            return SETTING_UP
        return timeline.page("", live=rack)

    def news(self, rack: int, seen: int, wait_s: float = WAIT_S) -> str:
        """Events after the first `seen`, as JSON. Waits a while if there are none yet."""
        with self._news:
            self._news.wait_for(lambda: self.rack != rack or len(self._events) > seen or self.summary is not None, wait_s)
            if self.rack != rack:
                return json.dumps({"rack": self.rack, "events": [], "summary": None})
            return (f'{{"rack":{self.rack},"summary":{json.dumps(self.summary)},'
                    f'"events":[{",".join(self._events[seen:])}]}}')

    def shown(self, rack: int, shots: int) -> None:
        with self._news:
            if rack == self.rack:
                self._shown = max(self._shown, shots)
                self._news.notify_all()

    def ask_new_rack(self, rack: int) -> None:
        with self._news:
            if rack == self.rack:  # a second press, or an old tab, doesn't throw away the new rack
                self._new_rack = True
                self.timeline = None
                self._news.notify_all()


def serve(show: LiveShow, port: int = PORT) -> ThreadingHTTPServer:
    """Start the web server beside the simulation. Only this computer can reach it."""

    class Handler(BaseHTTPRequestHandler):
        def _numbers(self) -> dict[str, int]:
            return {k: int(v[0]) for k, v in parse_qs(urlsplit(self.path).query).items()}

        def _send(self, text: str, kind: str = "application/json", status: int = 200) -> None:
            body = text.encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", f"{kind}; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:
                pass  # the tab was closed

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path == "/":
                self._send(show.page(), "text/html")
            elif path == "/news":
                q = self._numbers()
                self._send(show.news(q["rack"], q["seen"]))
            else:
                self._send("{}", status=404)

        def do_POST(self) -> None:
            path, q = urlsplit(self.path).path, self._numbers()
            if path == "/shown":
                show.shown(q["rack"], q["shots"])
            elif path == "/new":
                show.ask_new_rack(q["rack"])
            self._send("{}", status=200 if path in ("/shown", "/new") else 404)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
