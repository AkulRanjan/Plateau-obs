"""The shared scorer.

`score()` decides every published recall and false-trip number in this
repository. Until it was factored into `eval/harness.py` it existed as two
hand-written copies with divergent rounding, and neither copy had a test.
"""

from __future__ import annotations

import pytest

from eval.harness import (
    MIN_TURNS,
    as_baseline_turns,
    perfect_detectors,
    score,
    score_by,
    usable_traces,
)

# name -> trip turn index (or None); name -> should it have tripped
TRIPS = {"pos_a": 3, "pos_b": None, "neg_a": None, "neg_b": 7}
LABELS = {"pos_a": True, "pos_b": True, "neg_a": False, "neg_b": False}


def test_recall_and_false_trip_are_computed_over_the_right_denominators():
    s = score(TRIPS, LABELS)
    assert s["n_positive"] == 2
    assert s["n_negative"] == 2
    assert s["recall"] == 0.5          # 1 of 2 positives detected
    assert s["false_trip_rate"] == 0.5  # 1 of 2 negatives fired


def test_mean_ttd_averages_only_the_true_detections():
    """A false trip's turn index must not enter turns-to-detection.

    neg_b fires at turn 7; only pos_a's 3 counts.
    """
    assert score(TRIPS, LABELS)["mean_turns_to_detection"] == 3.0


def test_misses_and_false_trips_are_named():
    s = score(TRIPS, LABELS)
    assert s["missed"] == ["pos_b"]
    assert s["false_tripped"] == ["neg_b"]


def test_rates_are_none_not_zero_when_the_denominator_is_empty():
    """Load-bearing. A split can legitimately contain no negatives.

    Reporting 'false-trip 0.00' for a split that had nothing to false-trip on
    would read as a result rather than an absence -- and TRAIL's `tool` mode
    has exactly one negative, which is why this distinction exists.
    """
    only_pos = score({"a": 1}, {"a": True})
    assert only_pos["false_trip_rate"] is None
    assert only_pos["recall"] == 1.0

    only_neg = score({"a": None}, {"a": False})
    assert only_neg["recall"] is None
    assert only_neg["false_trip_rate"] == 0.0


def test_no_detections_gives_none_ttd_not_zero():
    s = score({"a": None}, {"a": True})
    assert s["recall"] == 0.0
    assert s["mean_turns_to_detection"] is None


def test_a_trip_on_turn_zero_counts_as_a_detection():
    """0 is a real turn index and must not be read as falsey."""
    s = score({"a": 0}, {"a": True})
    assert s["recall"] == 1.0
    assert s["n_detected"] == 1
    assert s["mean_turns_to_detection"] == 0.0


def test_rates_round_to_four_places():
    trips = {f"p{i}": (1 if i < 1 else None) for i in range(3)}
    labels = {f"p{i}": True for i in range(3)}
    assert score(trips, labels)["recall"] == 0.3333


def test_empty_input_does_not_divide_by_zero():
    s = score({}, {})
    assert s["recall"] is None and s["false_trip_rate"] is None
    assert s["mean_turns_to_detection"] is None


def test_a_missing_trace_in_trips_is_treated_as_no_trip():
    """score() reads trips with .get, so a detector that skipped a trace is a
    miss rather than a KeyError mid-sweep."""
    s = score({}, {"a": True, "b": False})
    assert s["recall"] == 0.0
    assert s["false_trip_rate"] == 0.0


# -- grouping ---------------------------------------------------------------


def test_score_by_never_averages_groups_together():
    """TRAIL's two splits differ by a factor of two; averaging hides that."""
    trips = {"g1": 2, "g2": None, "s1": None, "s2": None}
    labels = {"g1": True, "g2": True, "s1": True, "s2": True}
    out = score_by(trips, labels, lambda n: "gaia" if n.startswith("g") else "swe")

    assert out["all"]["recall"] == 0.25
    assert out["gaia"]["recall"] == 0.5
    assert out["swe"]["recall"] == 0.0


def test_score_by_always_includes_all():
    out = score_by(TRIPS, LABELS, lambda n: n.split("_")[0])
    assert "all" in out and "pos" in out and "neg" in out


# -- perfect detectors ------------------------------------------------------


def test_perfect_detector_needs_full_recall_and_no_false_trips():
    rows = {
        "good": {"all": score({"a": 1, "b": None}, {"a": True, "b": False})},
        "trips_everything": {"all": score({"a": 1, "b": 2}, {"a": True, "b": False})},
    }
    assert perfect_detectors(rows) == ["good"]


def test_a_detector_that_never_fires_is_not_perfect():
    """It has false_trip_rate 0.0, which must not be enough to qualify."""
    rows = {"never": {"all": score({"a": None, "b": None}, {"a": True, "b": False})}}
    assert perfect_detectors(rows) == []


# -- trace filtering --------------------------------------------------------


def test_min_turns_is_eight():
    """Pinned: it is published as `min_turns_required` and traces are excluded
    against it, so a silent change would move every corpus count."""
    assert MIN_TURNS == 8


def test_usable_traces_drops_only_the_short_ones():
    traces = {"short": [("a", "b")] * 7, "long": [("a", "b")] * 8}
    assert sorted(usable_traces(traces)) == ["long"]


# -- the baseline adapter ---------------------------------------------------


def test_as_baseline_turns_recovers_the_tool_name_before_the_paren():
    turns = as_baseline_turns([("search_docs(query='x')", "nothing")])
    assert turns[0].action_name == "search_docs"
    assert turns[0].action_input == {"raw": "search_docs(query='x')"}
    assert turns[0].observation == "nothing"


def test_as_baseline_turns_flags_errors_case_insensitively():
    turns = as_baseline_turns(
        [("a()", "Error: nope"), ("b()", "ERROR: nope"), ("c()", "fine")]
    )
    assert [t.is_error for t in turns] == [True, True, False]


def test_a_bare_action_with_no_parens_still_yields_a_tool_name():
    assert as_baseline_turns([("noop", "x")])[0].action_name == "noop"
