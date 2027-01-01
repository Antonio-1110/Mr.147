"""The numbers that say how good the planner is.

Per group of frames (all of them, each error level, each kind of table):

    frames             how many breaks were played
    clearance_rate     share of tables cleared completely (a 147 from a full table)
    mean_break         average score; median_break and max_break too
    share_of_max       average of score / best possible score from that table, so a
                       6-red table and a 15-red table count the same
    pot_rate           share of planned shots that potted exactly the ball on
    predicted_chance   the planner's own average chance for those shots: if it is well
                       above pot_rate, the stress test is too kind
    position_error_mm  how far the cue ball stopped from where the plan said, on the
                       shots that potted (mean, median and 90th percentile; one kiss
                       can send it a metre off, so the median is the steadier number)
    fallback_share     share of shots that were banks, kicks or other cushion routes
                       (and fallback_pot_rate: how often those went in)
    plan_seconds       time to plan one shot (mean and 95th percentile)
    endings            how the breaks ended: cleared, missed, wrong ball, cue ball potted,
                       no plan (nothing pottable, e.g. snookered), max shots, error
"""

import math
import statistics
from collections import Counter
from collections.abc import Callable, Iterable


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _r(x, digits=3):
    return None if x is None else round(x, digits)


def group_metrics(frames: list) -> dict:
    shots = [s for f in frames for s in f.shots]
    scores = [f.score for f in frames]
    potted = [s for s in shots if s.potted]
    fallbacks = [s for s in shots if s.kind != "pot"]
    errors = [s.position_error_mm for s in potted if s.position_error_mm is not None]
    times = [s.plan_seconds for s in shots]
    return {
        "frames": len(frames),
        "clearance_rate": _r(_mean([float(f.cleared) for f in frames])),
        "mean_break": _r(_mean(scores), 2),
        "median_break": _r(statistics.median(scores), 1) if scores else None,
        "max_break": max(scores) if scores else None,
        "share_of_max": _r(_mean([f.score / f.best_possible for f in frames if f.best_possible])),
        "shots": len(shots),
        "pot_rate": _r(len(potted) / len(shots)) if shots else None,
        "predicted_chance": _r(_mean([s.predicted_chance for s in shots])),
        "position_error_mm": _r(_mean(errors), 1),
        "position_error_median_mm": _r(_percentile(errors, 0.5), 1),
        "position_error_p90_mm": _r(_percentile(errors, 0.9), 1),
        "fallback_share": _r(len(fallbacks) / len(shots)) if shots else None,
        "fallback_shots": len(fallbacks),
        "fallback_pot_rate": _r(sum(s.potted for s in fallbacks) / len(fallbacks)) if fallbacks else None,
        "shot_kinds": dict(Counter(f"{s.kind}{'-' + str(s.cushions) + 'c' if s.cushions else ''}" for s in shots)),
        "plan_seconds": _r(_mean(times), 2),
        "plan_seconds_p95": _r(_percentile(times, 0.95), 2),
        "frame_seconds": _r(_mean([f.seconds for f in frames]), 1),
        "endings": dict(Counter(f.ending if not f.ending.startswith("error") else "error" for f in frames)),
    }


def _grouped(frames: Iterable, key: Callable) -> dict:
    groups: dict[str, list] = {}
    for f in frames:
        groups.setdefault(key(f), []).append(f)
    return {k: group_metrics(v) for k, v in sorted(groups.items())}


def summarise(frames: list) -> dict:
    return {
        "overall": group_metrics(frames),
        "by_level": _grouped(frames, lambda f: f.level),
        "by_level_and_kind": _grouped(frames, lambda f: f"{f.level}/{f.kind}"),
    }


# The headline numbers, in the order a person reads them, and which way is better.
HEADLINE = (
    ("clearance_rate", "clearance rate", +1, "{:.0%}"),
    ("mean_break", "mean break", +1, "{:.1f}"),
    ("median_break", "median break", +1, "{:.0f}"),
    ("max_break", "max break", +1, "{:.0f}"),
    ("share_of_max", "share of max break", +1, "{:.0%}"),
    ("pot_rate", "pot rate", +1, "{:.1%}"),
    ("predicted_chance", "planner's predicted chance", 0, "{:.1%}"),
    ("position_error_median_mm", "position error median (mm)", -1, "{:.0f}"),
    ("position_error_p90_mm", "position error p90 (mm)", -1, "{:.0f}"),
    ("fallback_share", "fallback shots", 0, "{:.1%}"),
    ("fallback_pot_rate", "fallback pot rate", +1, "{:.0%}"),
    ("plan_seconds", "plan time per shot (s)", -1, "{:.1f}"),
    ("plan_seconds_p95", "plan time p95 (s)", -1, "{:.1f}"),
)


def format_summary(summary: dict) -> str:
    """A plain-text table of one run's headline numbers, overall and per error level."""
    groups = {"all": summary["overall"], **summary["by_level"]}
    names = list(groups)
    width = max(len(label) for _, label, _, _ in HEADLINE) + 2
    lines = ["".ljust(width) + "".join(n.rjust(12) for n in names)]
    lines.append("frames".ljust(width) + "".join(str(groups[n]["frames"]).rjust(12) for n in names))
    for key, label, _, fmt in HEADLINE:
        cells = [_fmt(groups[n].get(key), fmt) for n in names]
        lines.append(label.ljust(width) + "".join(c.rjust(12) for c in cells))
    endings = summary["overall"]["endings"]
    lines.append("endings: " + ", ".join(f"{k} {v}" for k, v in sorted(endings.items(), key=lambda kv: -kv[1])))
    return "\n".join(lines)


def _fmt(value, fmt: str) -> str:
    return "-" if value is None else fmt.format(value)
