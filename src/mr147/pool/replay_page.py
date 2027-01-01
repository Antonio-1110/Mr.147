"""The HTML for pool.replay.Timeline: the files in pool/page put together into one page.

    page.html   what is on the page           view3d.js   the hall, table, balls and robot in 3D (three.js)
    page.css    the monitor and phone views   map.js      the table from above, drawn flat
                                              page.js     the rack's events as shots, playing them, the panels

__DATA__ in it is replaced by the rack's JSON.
"""

from pathlib import Path

_FOLDER = Path(__file__).with_name("page")


def _read(name: str) -> str:
    return (_FOLDER / name).read_text(encoding="utf-8")


PAGE = _read("page.html")
for _slot, _name in (("__CSS__", "page.css"), ("__VIEW3D__", "view3d.js"), ("__MAP__", "map.js"), ("__PAGE__", "page.js")):
    PAGE = PAGE.replace(_slot, _read(_name))
