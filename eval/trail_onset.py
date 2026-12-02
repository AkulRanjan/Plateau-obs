"""Where in a TRAIL trace the first annotated error happens, as a turn index.

Every TRAIL error carries a ``location``: the span id it was annotated on. That
turns a whole-trace label ("this trace contains an error") into a localized one
("the agent was healthy until turn k"), which is what a length-controlled
evaluation needs.

Why it is needed
----------------
Failing TRAIL traces are longer than healthy ones. Scored on whole-trace
labels, any detector that fires on long traces looks good -- a step cap that
reads no content at all beats every detector in this repo there
(``metrics.json -> trail_length_control``). With an onset, a trip *before* the
first error is premature: the agent was still healthy when it fired. That
charges a detector for firing early on a long failing trace, which whole-trace
scoring never did.

The mapping
-----------
The walk mirrors ``eval.trail.spans_to_turns`` exactly -- same preorder, same
renderers, same "drop turns with no observation" rule -- and records each
span's preorder position. An error on span ``s`` maps to the first turn whose
span comes at or after ``s`` in preorder: the turn itself when ``s`` is a turn
span, the first turn inside ``s`` when ``s`` is an ancestor, and otherwise the
next turn, which is the first point at which the error can be visible.

That last rule is a judgement call, like the category mappings, and is stated
rather than hidden. An error on a span after the last turn maps to
``n_turns`` (never reachable by a trip); an unknown location maps to None.
"""

from __future__ import annotations

from bisect import bisect_left
from pathlib import Path

from eval.trail import (
    DEFAULT_ROOT,
    MAPPINGS,
    SPAN_MODES,
    SPLITS,
    _llm_turn,
    _load_json,
    _tool_turn,
    _walk,
    canonical_category,
)


def onset_turn(location_pos: int | None, turn_positions: list[int]) -> int | None:
    """First turn at or after a preorder position. Pure; the testable core.

    ``turn_positions`` must be ascending (preorder positions of turn spans).
    Returns ``len(turn_positions)`` when the location is after every turn.
    """
    if location_pos is None:
        return None
    return bisect_left(turn_positions, location_pos)


def trace_errors(trace: dict, annotation: dict, mode: str = "tool+llm") -> dict:
    """``{"n_turns": int, "errors": [(canonical_category, turn_index|None)]}``."""
    kinds = SPAN_MODES[mode]
    position: dict[str, int] = {}
    turn_positions: list[int] = []
    k = 0
    for root in trace.get("spans") or []:
        for span in _walk(root):
            position[span.get("span_id")] = k
            attrs = span.get("span_attributes") or {}
            kind = attrs.get("openinference.span.kind")
            if kind in kinds:
                turn = _tool_turn(attrs) if kind == "TOOL" else _llm_turn(attrs)
                if turn is not None and turn[1]:
                    turn_positions.append(k)
            k += 1
    errors = [
        (
            canonical_category(e["category"]),
            onset_turn(position.get(e.get("location")), turn_positions),
        )
        for e in annotation.get("errors") or []
        if e.get("category")
    ]
    return {"n_turns": len(turn_positions), "errors": errors}


def load_onsets(
    root: Path | str = DEFAULT_ROOT, mode: str = "tool+llm"
) -> dict[str, dict]:
    """``name -> trace_errors(...)``, named exactly as ``load_trail`` names traces."""
    root = Path(root)
    out: dict[str, dict] = {}
    for directory, split in SPLITS.items():
        trace_dir = root / directory
        ann_dir = root / f"processed_annotations_{split}"
        if not trace_dir.is_dir():
            continue
        for path in sorted(trace_dir.glob("*.json")):
            ann_path = ann_dir / path.name
            if ann_path.is_file():
                out[f"{split}/{path.stem}"] = trace_errors(
                    _load_json(path), _load_json(ann_path), mode=mode
                )
    return out


def first_onset(info: dict, mapping: str) -> int | None:
    """Turn of the first error whose category counts under ``mapping``."""
    categories = MAPPINGS[mapping]
    turns = [t for c, t in info["errors"] if c in categories and t is not None]
    return min(turns) if turns else None


def localized_score(
    trips: dict[str, int | None],
    labels: dict[str, bool],
    onsets: dict[str, int | None],
) -> dict:
    """Score with premature trips charged as false trips.

    A healthy *segment* is a negative trace, or the pre-onset prefix of a
    positive trace whose onset is after turn 0. Each is counted once.

    * ``healthy_false_trip_rate`` -- segments a detector fired inside.
    * ``localized_recall`` -- positives where the first trip came at or after
      the onset. A premature trip is not a detection: the detector stops at
      its first trip, so it never saw the error it is being credited with.
    """
    positives = [n for n, should in labels.items() if should]
    negatives = [n for n, should in labels.items() if not should]
    neg_trips = [n for n in negatives if trips.get(n) is not None]
    premature = [
        n for n in positives
        if trips.get(n) is not None and onsets[n] is not None and trips[n] < onsets[n]
    ]
    healthy_prefixes = [n for n in positives if onsets[n] is not None and onsets[n] > 0]
    detected = [
        n for n in positives
        if trips.get(n) is not None and onsets[n] is not None and trips[n] >= onsets[n]
    ]
    segments = len(negatives) + len(healthy_prefixes)
    lag = [trips[n] - onsets[n] for n in detected]
    return {
        "n_positive": len(positives),
        "n_negative": len(negatives),
        "n_healthy_segments": segments,
        "localized_recall": round(len(detected) / len(positives), 4) if positives else None,
        "healthy_false_trip_rate": (
            round((len(neg_trips) + len(premature)) / segments, 4) if segments else None
        ),
        "n_negative_trips": len(neg_trips),
        "n_premature_trips": len(premature),
        "n_detected_after_onset": len(detected),
        "mean_turns_after_onset": round(sum(lag) / len(lag), 2) if lag else None,
    }
