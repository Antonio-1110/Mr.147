"""The difference between two benchmark runs, and whether it is more than luck.

Both runs played the same tables with the same seeds, so they are compared table
by table (a paired comparison). The same table scores differently in the two runs
once the planners choose differently, and from then on the luck differs too. So a
small change in the mean break is often just luck. The verdict uses the paired
differences: a change counts only if its 95% range stays on one side of zero.
"""

import math
import statistics

from mr147.benchmark.metrics import HEADLINE, _fmt


def paired(a: dict, b: dict, level: str | None = None) -> dict:
    """Table-by-table differences (b minus a) over the frames both runs played."""
    fa = {(f["position"], f["level"]): f for f in a["frames"] if level in (None, f["level"])}
    fb = {(f["position"], f["level"]): f for f in b["frames"] if level in (None, f["level"])}
    both = sorted(fa.keys() & fb.keys())
    score_diffs = [fb[k]["score"] - fa[k]["score"] for k in both]
    share_diffs = [(fb[k]["score"] - fa[k]["score"]) / fa[k]["best_possible"] for k in both
                   if fa[k]["best_possible"]]
    changed = sorted(((fb[k]["score"] - fa[k]["score"], k) for k in both), key=lambda t: -abs(t[0]))
    return {
        "tables": len(both),
        "only_in_a": len(fa.keys() - fb.keys()),
        "only_in_b": len(fb.keys() - fa.keys()),
        "better": sum(d > 0 for d in score_diffs),
        "worse": sum(d < 0 for d in score_diffs),
        "same": sum(d == 0 for d in score_diffs),
        "newly_cleared": sum(fb[k]["cleared"] and not fa[k]["cleared"] for k in both),
        "no_longer_cleared": sum(fa[k]["cleared"] and not fb[k]["cleared"] for k in both),
        "break_change": _mean_and_range(score_diffs),
        "share_of_max_change": _mean_and_range(share_diffs),
        "biggest_changes": [(f"{k[1]}/{k[0]}", fa[k]["score"], fb[k]["score"]) for d, k in changed[:6] if d],
    }


def _mean_and_range(diffs: list[float]) -> dict:
    """Mean difference with a 95% range (normal approximation; fine from ~10 tables up)."""
    if not diffs:
        return {"mean": None, "low": None, "high": None, "verdict": "no tables in common"}
    mean = statistics.fmean(diffs)
    if len(diffs) < 2:
        return {"mean": mean, "low": None, "high": None, "verdict": "too few tables to tell"}
    half = 1.96 * statistics.stdev(diffs) / math.sqrt(len(diffs))
    low, high = mean - half, mean + half
    if low > 0:
        verdict = "better, more than luck"
    elif high < 0:
        verdict = "worse, more than luck"
    else:
        verdict = "no clear difference (within luck)"
    return {"mean": mean, "low": low, "high": high, "verdict": verdict}


def setup_differences(a: dict, b: dict) -> list[str]:
    """Anything that makes the two runs not directly comparable."""
    notes = []
    for key in ("suite", "planner_preset", "max_shots", "levels"):
        if a.get(key) != b.get(key):
            notes.append(f"{key} differs: {a.get(key)} vs {b.get(key)}")
    for run in (a, b):
        if run["code"].get("uncommitted_changes"):
            notes.append(f"{run['label']} was run with uncommitted changes")
    return notes


def compare(a: dict, b: dict) -> str:
    """A plain-text report: headline numbers side by side, then the paired verdict."""
    lines = [f"A: {_describe(a)}", f"B: {_describe(b)}"]
    for note in setup_differences(a, b):
        lines.append(f"WARNING: {note}")

    groups = [("all levels", a["summary"]["overall"], b["summary"]["overall"], None)]
    for level in sorted(a["summary"]["by_level"].keys() & b["summary"]["by_level"].keys()):
        if len(a["summary"]["by_level"]) > 1 or len(b["summary"]["by_level"]) > 1:
            groups.append((level, a["summary"]["by_level"][level], b["summary"]["by_level"][level], level))

    for title, ga, gb, level in groups:
        lines.append("")
        lines.append(f"== {title} ({ga['frames']} vs {gb['frames']} tables) ==")
        lines.append(f"{'':30}{'A':>10}{'B':>10}  change")
        for key, label, direction, fmt in HEADLINE:
            va, vb = ga.get(key), gb.get(key)
            lines.append(f"{label:30}{_fmt(va, fmt):>10}{_fmt(vb, fmt):>10}  {_change(va, vb, direction, fmt)}")
        p = paired(a, b, level)
        bc, sc = p["break_change"], p["share_of_max_change"]
        lines.append(f"table by table: {p['better']} better, {p['worse']} worse, {p['same']} same; "
                     f"{p['newly_cleared']} newly cleared, {p['no_longer_cleared']} no longer cleared")
        if bc["low"] is not None:
            lines.append(f"break change {bc['mean']:+.1f} points (95% range {bc['low']:+.1f} to {bc['high']:+.1f}); "
                         f"share of max {sc['mean']:+.1%} ({sc['low']:+.1%} to {sc['high']:+.1%})")
        lines.append(f"verdict: {sc['verdict']}")
        if level is None and p["biggest_changes"]:
            lines.append("biggest changes: " + ", ".join(f"{n} {x}->{y}" for n, x, y in p["biggest_changes"]))
    return "\n".join(lines)


def _describe(run: dict) -> str:
    code = run["code"]
    dirty = " + uncommitted changes" if code.get("uncommitted_changes") else ""
    return (f"{run['label']} ({code.get('branch')} {code.get('commit')}{dirty}), suite {run['suite']}, "
            f"planner {run['planner_preset']}, {run['wall_seconds']:.0f}s on {run['machine']['workers']} workers")


def _change(va, vb, direction: int, fmt: str) -> str:
    if va is None or vb is None:
        return ""
    diff = vb - va
    if diff == 0:
        return "="
    pct = fmt.endswith("%}")
    text = f"{diff:+.1%}" if pct else f"{diff:+.2f}".rstrip("0").rstrip(".")
    if direction == 0:
        return text
    return f"{text} {'better' if diff * direction > 0 else 'worse'}"
