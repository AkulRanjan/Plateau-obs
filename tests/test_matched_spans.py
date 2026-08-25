"""The matched-corpus span comparison, and the control that makes it readable.

README caveat 6 concludes that `exact_args`' advantage on TRAIL is largely an
artefact of the scaffold repeating its own prompts. That conclusion rests on
two properties of scripts/trail_matched_spans.py which are not obvious and are
therefore pinned here rather than trusted:

1. `step_cap_25` is a valid *length* control -- it must respond to how many
   turns a trace has and to nothing else. If it ever gained content sensitivity
   the "excess over control" column would silently stop meaning what the README
   says it means.
2. Removing LLM spans cannot change the number of *tool*-span repeats. The
   README quotes 23 in both modes and reads the difference (90) as scaffold
   prompts; that reading is only sound if the tool-side count is invariant.

Needs no TRAIL data: synthetic traces exercise the same code paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from eval.baselines.step_cap import RECURSION_LIMIT_DOCUMENTED
from eval.baselines.step_cap import detect as step_cap_detect
from eval.baselines._turn import BaselineTurn
from scripts.trail_matched_spans import LENGTH_CONTROL, composition


@dataclass
class FakeTrace:
    """Just enough of TrailTrace for `composition`."""

    turns: list[tuple[str, str]] = field(default_factory=list)


def turns_of(pairs):
    return [BaselineTurn(action_name=a, observation=o) for a, o in pairs]


# --- 1. the length control is a length control --------------------------------


def test_length_control_is_the_detector_the_script_names():
    assert LENGTH_CONTROL == "step_cap_25"


@pytest.mark.parametrize("n", [0, 5, 27, 28, 40])
def test_step_cap_verdict_is_identical_for_wildly_different_content(n):
    """Same length, opposite content: a length probe cannot tell them apart."""
    stuck = turns_of([("search(x)", "no results")] * n)
    varied = turns_of([(f"search(q{i})", f"result {i}") for i in range(n)])
    assert step_cap_detect(stuck) == step_cap_detect(varied)


def test_step_cap_responds_to_length_alone():
    """Trip depends only on turn count, and is monotone in it."""
    trips = {
        n: step_cap_detect(turns_of([("a", "b")] * n))
        for n in range(0, RECURSION_LIMIT_DOCUMENTED + 6)
    }
    fired = [n for n, t in trips.items() if t is not None]
    assert fired, "the control must fire on long enough traces or it controls nothing"
    # Monotone: once long enough to fire, staying longer keeps firing.
    assert fired == list(range(min(fired), max(trips) + 1))


def test_shortening_a_trace_can_only_lose_the_control_a_detection():
    """The direction the README depends on: fewer turns never helps recall."""
    long_trace = turns_of([("a", "b")] * 40)
    short_trace = turns_of([("a", "b")] * 12)
    assert step_cap_detect(long_trace) is not None
    assert step_cap_detect(short_trace) is None


# --- 2. tool-span repeats survive the mode change -----------------------------

TOOL_TURNS = [
    ("search(paris)", "a page"),
    ("search(paris)", "a page again"),  # tool-span repeat
    ("open(url)", "some html"),
    ("search(paris)", "a third time"),  # tool-span repeat
]

LLM_TURNS = [
    ("o3-mini(You're still working towards solving this task...)", "thinking"),
    ("o3-mini(You're still working towards solving this task...)", "thinking more"),
]


def interleave(tool, llm):
    """tool+llm mode keeps trace order; the exact weave should not matter."""
    out, i, j = [], 0, 0
    while i < len(tool) or j < len(llm):
        if i < len(tool):
            out.append(tool[i])
            i += 1
        if j < len(llm):
            out.append(llm[j])
            j += 1
    return out


def test_composition_splits_repeats_by_span_kind():
    comp = composition({"t": FakeTrace(interleave(TOOL_TURNS, LLM_TURNS))})
    assert comp["verbatim_action_repeats"] == 3
    assert comp["action_repeats_from_tool_spans"] == 2
    assert comp["action_repeats_from_llm_spans"] == 1


def test_tool_span_repeat_count_is_invariant_to_adding_llm_spans():
    """The load-bearing invariant behind '23 in both modes'."""
    tool_only = composition({"t": FakeTrace(list(TOOL_TURNS))})
    both = composition({"t": FakeTrace(interleave(TOOL_TURNS, LLM_TURNS))})

    assert tool_only["action_repeats_from_llm_spans"] == 0
    assert (
        tool_only["action_repeats_from_tool_spans"]
        == both["action_repeats_from_tool_spans"]
    )
    # So every additional repeat the wider mode reports is an LLM span.
    added = both["verbatim_action_repeats"] - tool_only["verbatim_action_repeats"]
    assert added == both["action_repeats_from_llm_spans"]


def test_a_repeat_is_counted_on_the_second_occurrence_not_the_first():
    once = composition({"t": FakeTrace([("search(x)", "r")])})
    twice = composition({"t": FakeTrace([("search(x)", "r1"), ("search(x)", "r2")])})
    assert once["verbatim_action_repeats"] == 0
    assert twice["verbatim_action_repeats"] == 1


def test_causal_repeat_needs_the_observation_to_match_too():
    differing = composition(
        {"t": FakeTrace([("search(x)", "r1"), ("search(x)", "r2")])}
    )
    identical = composition(
        {"t": FakeTrace([("search(x)", "r1"), ("search(x)", "r1")])}
    )
    assert differing["verbatim_action_repeats"] == 1
    assert differing["causal_repeats"] == 0
    assert identical["causal_repeats"] == 1


def test_composition_totals_across_traces():
    comp = composition(
        {
            "a": FakeTrace([("s(x)", "r"), ("s(x)", "r2")]),
            "b": FakeTrace([("s(y)", "r")]),
        }
    )
    assert comp["n_turns"] == 3
    assert comp["verbatim_action_repeats"] == 1
    assert comp["verbatim_action_repeat_pct"] == pytest.approx(33.3, abs=0.1)


def test_empty_corpus_reports_no_rate_rather_than_zero():
    comp = composition({})
    assert comp["n_turns"] == 0
    assert comp["verbatim_action_repeat_pct"] is None
