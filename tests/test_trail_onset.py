"""eval/trail_onset.py: error location -> turn index, and localized scoring.

Pure functions only, so these run without the gated TRAIL data.
"""

from __future__ import annotations

from eval.trail_onset import first_onset, localized_score, onset_turn, trace_errors

# Preorder positions of turn spans in a made-up trace: turns sit at spans
# 2, 4, 5 and 9 of the walk.
TURNS = [2, 4, 5, 9]


def test_an_error_on_a_turn_span_is_that_turn():
    assert onset_turn(4, TURNS) == 1


def test_an_error_on_an_ancestor_maps_to_the_first_turn_inside_it():
    assert onset_turn(0, TURNS) == 0
    assert onset_turn(3, TURNS) == 1


def test_an_error_between_turns_is_visible_from_the_next_turn():
    assert onset_turn(6, TURNS) == 3


def test_an_error_after_every_turn_is_unreachable_not_dropped():
    assert onset_turn(10, TURNS) == len(TURNS)


def test_an_unknown_location_is_none():
    assert onset_turn(None, TURNS) is None


def _span(span_id, kind=None, children=(), output="out"):
    attrs = {}
    if kind == "TOOL":
        attrs = {
            "openinference.span.kind": "TOOL",
            "tool.name": "grep",
            "input.value": "{}",
            "output.value": output,
        }
    return {"span_id": span_id, "span_attributes": attrs, "child_spans": list(children)}


def test_trace_errors_walks_like_the_loader():
    trace = {
        "spans": [
            _span("root", children=[
                _span("t0", "TOOL"),
                _span("chain", children=[_span("t1", "TOOL"), _span("empty", "TOOL", output="")]),
                _span("t2", "TOOL"),
            ])
        ]
    }
    annotation = {
        "errors": [
            {"category": "Resource Abuse", "location": "chain"},
            {"category": "Tool Selection Errors", "location": "t2"},
            {"category": "Resource Abuse", "location": "nowhere"},
        ]
    }
    info = trace_errors(trace, annotation, mode="tool")
    # The span with no observation is not a turn, exactly as in load_trail.
    assert info["n_turns"] == 3
    assert info["errors"] == [
        ("resource abuse", 1),
        ("tool selection", 2),
        ("resource abuse", None),
    ]
    assert first_onset(info, "primary") == 1


def test_localized_score_charges_premature_trips_as_false_trips():
    trips = {"early": 2, "late": 9, "missed": None, "healthy_trip": 4, "healthy_ok": None}
    labels = {"early": True, "late": True, "missed": True, "healthy_trip": False, "healthy_ok": False}
    onsets = {"early": 5, "late": 5, "missed": 0, "healthy_trip": None, "healthy_ok": None}
    r = localized_score(trips, labels, onsets)
    # Healthy segments: two negatives, plus the pre-onset prefixes of "early"
    # and "late" ("missed" has onset 0, so no healthy prefix).
    assert r["n_healthy_segments"] == 4
    assert r["n_premature_trips"] == 1
    assert r["n_negative_trips"] == 1
    assert r["healthy_false_trip_rate"] == 0.5
    # Only "late" fired at or after its error; "early" never saw it.
    assert r["localized_recall"] == round(1 / 3, 4)
    assert r["mean_turns_after_onset"] == 4.0
