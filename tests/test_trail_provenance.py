"""Invariants the scaffold investigation's conclusions depend on.

`scripts/trail_scaffold_investigation.py` compares Plateau across five
representations of the same traces and attributes differences to what each
transform removed. That attribution is only sound if the transforms do what
their names say, so the properties below are pinned rather than trusted:

  * dropping scaffold turns must not change which *tool* turns repeat -- if it
    did, "tool repeats are unchanged" would be an artefact of the transform;
  * masking a prompt must not touch any agent completion or any tool turn;
  * every transform must preserve relative order and provenance, so a turn in a
    transformed trace can still be traced to the span it came from;
  * the transforms must be deterministic.

Synthetic fixtures throughout. TRAIL is gated and never committed, so nothing
here reads `data/trail/`.
"""

from __future__ import annotations

import pytest

from eval.trail_provenance import (
    MASK_TOKEN,
    REPRESENTATIONS,
    EnrichedTurn,
    drop_repeated_llm_prompts,
    mask_all_llm_prompts,
    mask_repeated_llm_prompts,
    normalise,
    repeated_llm_action_indices,
    tool_only,
)

TEMPLATE = "o3-mini(You're still working towards solving this task...)"
OTHER_PROMPT = "o3-mini(Here is a brand new question)"


def llm(action: str, observation: str, index: int) -> EnrichedTurn:
    return EnrichedTurn(action, observation, "LLM", index)


def tool(action: str, observation: str, index: int) -> EnrichedTurn:
    return EnrichedTurn(action, observation, "TOOL", index)


@pytest.fixture
def trace() -> list[EnrichedTurn]:
    """Two re-issued scaffold prompts, two repeated tool calls, some variety."""
    return [
        llm(TEMPLATE, "first thought", 0),
        tool("search(paris)", "a page", 1),
        llm(TEMPLATE, "second thought", 2),          # scaffold re-issue
        tool("search(paris)", "the same page", 3),   # tool repeat
        llm(OTHER_PROMPT, "a different thought", 4),
        tool("open(url)", "some html", 5),
        llm(TEMPLATE, "third thought", 6),           # scaffold re-issue
        tool("search(paris)", "page once more", 7),  # tool repeat
    ]


def tool_repeat_identities(turns):
    """Which tool actions repeat, and how often. The quantity that must persist."""
    seen, repeats = set(), {}
    for t in turns:
        if not t.is_tool:
            continue
        key = normalise(t.action)
        if key in seen:
            repeats[key] = repeats.get(key, 0) + 1
        seen.add(key)
    return repeats


# --- what counts as a re-issued scaffold prompt -------------------------------


def test_only_later_occurrences_of_a_prompt_are_flagged(trace):
    """The first issuance is content; only the re-issues are the harness looping."""
    assert repeated_llm_action_indices(trace) == {2, 6}


def test_a_repeated_tool_call_is_never_flagged_as_a_scaffold_prompt(trace):
    flagged = repeated_llm_action_indices(trace)
    assert all(trace[i].is_llm for i in flagged)
    assert not any(trace[i].is_tool for i in flagged)


def test_an_unlisted_template_is_still_caught_by_repetition():
    """Detection keys on observed repetition, not on the known-openings list."""
    novel = "o3-mini(a template this module has never heard of)"
    turns = [llm(novel, "a", 0), llm(novel, "b", 1)]
    assert repeated_llm_action_indices(turns) == {1}


# --- the load-bearing invariant: tool-repeat identity survives ----------------


@pytest.mark.parametrize(
    "transform",
    [drop_repeated_llm_prompts, mask_repeated_llm_prompts, mask_all_llm_prompts],
)
def test_scaffold_transforms_do_not_alter_tool_repeat_identity(trace, transform):
    before = tool_repeat_identities(trace)
    after = tool_repeat_identities(transform(trace))
    assert before == after
    assert before, "fixture must contain tool repeats or this proves nothing"


def test_tool_only_keeps_every_tool_turn_unchanged(trace):
    kept = tool_only(trace)
    assert [t.as_pair() for t in kept] == [t.as_pair() for t in trace if t.is_tool]
    assert tool_repeat_identities(kept) == tool_repeat_identities(trace)


# --- masking must not mutate anything the agent or environment produced -------


def test_masking_leaves_every_observation_untouched(trace):
    for transform in (mask_repeated_llm_prompts, mask_all_llm_prompts):
        out = transform(trace)
        assert [t.observation for t in out] == [t.observation for t in trace]


def test_masking_leaves_tool_turns_completely_untouched(trace):
    for transform in (mask_repeated_llm_prompts, mask_all_llm_prompts):
        out = transform(trace)
        for before, after in zip(trace, out):
            if before.is_tool:
                assert after == before


def test_masking_repeated_prompts_spares_the_first_issuance(trace):
    out = mask_repeated_llm_prompts(trace)
    assert out[0].action == TEMPLATE          # first issuance survives
    assert out[2].action == MASK_TOKEN        # re-issues masked
    assert out[6].action == MASK_TOKEN
    assert out[4].action == OTHER_PROMPT      # unrelated prompt untouched


def test_mask_all_llm_prompts_masks_even_unrepeated_ones(trace):
    out = mask_all_llm_prompts(trace)
    assert all(t.action == MASK_TOKEN for t in out if t.is_llm)
    assert out[4].action == MASK_TOKEN


def test_masking_preserves_trace_length_and_dropping_does_not(trace):
    assert len(mask_repeated_llm_prompts(trace)) == len(trace)
    assert len(mask_all_llm_prompts(trace)) == len(trace)
    assert len(drop_repeated_llm_prompts(trace)) == len(trace) - 2


# --- ordering and provenance --------------------------------------------------


@pytest.mark.parametrize("name", sorted(REPRESENTATIONS))
def test_every_representation_preserves_order_and_provenance(trace, name):
    out = REPRESENTATIONS[name](trace)
    indices = [t.source_index for t in out]
    assert indices == sorted(indices), "relative order must be preserved"
    assert len(set(indices)) == len(indices), "no turn may be duplicated"
    assert set(indices) <= {t.source_index for t in trace}, "no turn invented"
    for t in out:
        origin = trace[t.source_index]
        assert t.span_kind == origin.span_kind, "span kind must survive transform"


@pytest.mark.parametrize("name", sorted(REPRESENTATIONS))
def test_every_representation_is_deterministic(trace, name):
    first = [t.as_pair() for t in REPRESENTATIONS[name](trace)]
    second = [t.as_pair() for t in REPRESENTATIONS[name](trace)]
    assert first == second


@pytest.mark.parametrize("name", sorted(REPRESENTATIONS))
def test_no_representation_mutates_its_input(trace, name):
    snapshot = [t.as_pair() for t in trace]
    REPRESENTATIONS[name](trace)
    assert [t.as_pair() for t in trace] == snapshot


def test_current_is_the_identity(trace):
    out = REPRESENTATIONS["current"](trace)
    assert [t.as_pair() for t in out] == [t.as_pair() for t in trace]


# --- the mask token itself ----------------------------------------------------


def test_masked_actions_are_all_identical(trace):
    """Two masked turns must read action_sim 1.0, not merely 'similar'.

    The transform is meant to make scaffold repetition maximally visible to the
    similarity dial, not to disguise it as novelty.
    """
    out = mask_repeated_llm_prompts(trace)
    masked = {t.action for t in out if t.action == MASK_TOKEN}
    assert masked == {MASK_TOKEN}


def test_template_family_reports_known_openings_only_for_llm_turns(trace):
    assert trace[0].template_family == "you're still working towards solving this task"
    assert trace[1].template_family is None      # a tool turn
    assert trace[4].template_family is None      # an unlisted prompt
