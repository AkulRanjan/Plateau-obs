"""Shared scoring for every detector comparison in this repo.

`pyproject.toml` has referenced this module since the determinism contract was
written; it did not exist. Meanwhile `score()` was hand-duplicated in
`scripts/trail_comparison.py` and `scripts/long_trace_comparison.py` with
*divergent rounding* -- one rounds to 4dp, the other stores raw floats, which is
why `metrics.json` carries both `0.5385` and `0.6666666666666666` and why
`scripts/check_readme.py` has to accept six different roundings of every figure.

Neither copy had a test. Both are now this one.

Nothing here embeds, loads a model, or touches the network: given a set of trip
indices and a set of labels it is pure arithmetic, which is what makes it
testable at all.
"""

from __future__ import annotations

from typing import Callable, Iterable, Mapping, Sequence

from eval.baselines import BaselineTurn

#: A detector that needs `trip_after_stall` consecutive stagnant turns cannot
#: fire on a trace shorter than that, so including such traces would report
#: trace length as detector recall -- the exact mistake the §6 sweep made with
#: its two-turn fixtures. Traces below this are counted and excluded, and the
#: count is published.
MIN_TURNS = 8

#: A turn, everywhere in this repo: the action string and what it produced.
Turn = tuple[str, str]
Trace = Sequence[Turn]


def as_baseline_turns(trace: Trace) -> list[BaselineTurn]:
    """Adapt `(action, observation)` tuples to the baselines' input shape.

    The tool name is the action string up to its first ``(`` -- the same
    convention `Detector.run` and `Breaker` use, and the reason
    `live_world.render_call` sorts its arguments.
    """
    return [
        BaselineTurn(
            action_name=action.split("(")[0],
            action_input={"raw": action},
            observation=observation,
            is_error=observation.lower().startswith("error"),
        )
        for action, observation in trace
    ]


def score(
    trips: Mapping[str, int | None], labels: Mapping[str, bool]
) -> dict:
    """Recall / false-trip / mean turns-to-detection over one set of traces.

    ``trips`` maps trace name to the 0-indexed turn a detector fired on, or
    None. ``labels`` maps trace name to whether it *should* have fired.

    Rates are None, never 0.0, when the denominator is empty. That distinction
    is load-bearing: a per-split or per-class breakdown can legitimately contain
    zero negatives, and reporting "false-trip 0.00" for a split that had nothing
    to false-trip on would read as a result rather than an absence. Callers
    print "-" for None.
    """
    positives = [n for n, should in labels.items() if should]
    negatives = [n for n, should in labels.items() if not should]
    detected = [n for n in positives if trips.get(n) is not None]
    false_trips = [n for n in negatives if trips.get(n) is not None]
    return {
        "n_positive": len(positives),
        "n_negative": len(negatives),
        "recall": round(len(detected) / len(positives), 4) if positives else None,
        "false_trip_rate": (
            round(len(false_trips) / len(negatives), 4) if negatives else None
        ),
        "n_detected": len(detected),
        "n_false_trips": len(false_trips),
        "mean_turns_to_detection": (
            round(sum(trips[n] for n in detected) / len(detected), 2)
            if detected
            else None
        ),
        "missed": sorted(n for n in positives if trips.get(n) is None),
        "false_tripped": sorted(false_trips),
    }


def score_by(
    trips: Mapping[str, int | None],
    labels: Mapping[str, bool],
    group_of: Callable[[str], str],
) -> dict:
    """`score()` over everything, plus one entry per group.

    Used for TRAIL's GAIA/SWE-Bench split and the live benchmark's per-class and
    per-model breakdowns. Groups are never averaged into each other -- the
    splits measure different problems, and the TRAIL numbers differ by a factor
    of two between them.
    """
    groups = sorted({group_of(name) for name in labels})
    out = {"all": score(trips, labels)}
    for group in groups:
        members = [n for n in labels if group_of(n) == group]
        out[group] = score(
            {n: trips.get(n) for n in members},
            {n: labels[n] for n in members},
        )
    return out


def perfect_detectors(rows: Mapping[str, Mapping[str, dict]]) -> list[str]:
    """Detectors with recall 1.0 and false-trip 0.0 over `all`.

    Deliberately strict: a detector that never fires has false_trip_rate 0.0 and
    recall 0.0, and must not qualify.
    """
    return [
        label
        for label, r in rows.items()
        if r["all"]["recall"] == 1.0 and r["all"]["false_trip_rate"] == 0.0
    ]


def print_table(rows: Mapping[str, Mapping[str, dict]], key: str = "all") -> None:
    """The house table format, identical across every comparison script."""
    head = f"  {'detector':<22}{'recall':>8}{'false-trip':>12}{'mean TTD':>10}"
    print(head)
    print("  " + "-" * (len(head) - 2))
    for label, r in rows.items():
        a = r[key]
        ttd = (
            "-"
            if a["mean_turns_to_detection"] is None
            else f"{a['mean_turns_to_detection']:.1f}"
        )
        rec = "-" if a["recall"] is None else f"{a['recall']:.2f}"
        fal = "-" if a["false_trip_rate"] is None else f"{a['false_trip_rate']:.2f}"
        print(f"  {label:<22}{rec:>8}{fal:>12}{ttd:>10}")


def usable_traces(
    traces: Mapping[str, Iterable], min_turns: int = MIN_TURNS
) -> dict:
    """Drop traces too short for any multi-turn detector to fire on.

    Returns the survivors. Callers publish the excluded count -- silently
    dropping them would report trace length as detector recall.
    """
    return {name: t for name, t in traces.items() if len(list(t)) >= min_turns}
