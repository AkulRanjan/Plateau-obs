"""TRAIL turns that remember which span they came from, and the transforms.

`eval/trail.py` flattens a span tree to `(action, observation)` pairs, which is
the shape every detector consumes. That flattening throws away the one fact the
scaffold investigation needs: whether a turn came from a TOOL span or an LLM
span, and whether its action text is the harness re-issuing a prompt template.

This module reloads the same traces keeping that provenance, and defines the
representation transforms the investigation compares. It is additive -- nothing
here changes `eval/trail.py`, the detector, or any published rate.

What "scaffold" means in TRAIL, precisely
-----------------------------------------
TRAIL has **no system/scaffold span kind**. Surveyed across all 148 traces the
kinds are LLM, CHAIN, TOOL, AGENT and unlabelled, and only TOOL and LLM ever
become turns. Harness text is therefore not a span type here -- it enters as the
*action half of an LLM turn*, because `_llm_turn` renders the action as the last
input message the model was given, which is exactly the prompt the harness
built.

That placement is load-bearing for this investigation. Plateau's trip axis is
``obs_novelty``, computed against observation vectors only; ``action_sim`` is
computed against action vectors only and merely sets the confidence bar. So
scaffold text can reach ``confident`` -- and thereby choose the 3-turn LOOP path
over the 6-turn STALL path -- but it can never on its own make a turn stagnant.
Any claim that scaffold repetition *causes* a Plateau false trip has to survive
that fact.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from eval.trail import (
    DEFAULT_ROOT,
    RAW_TO_CANONICAL,
    SPAN_MODES,
    SPLITS,
    TrailTrace,
    _llm_turn,
    _load_json,
    _tool_turn,
    _walk,
    canonical_category,
    count_spans,
)

#: Prompt openings OpenDeepResearch re-issues on a fixed cycle. Reported for
#: readability only -- every transform keys on *observed repetition*, never on
#: this list, so an unlisted template is still handled.
KNOWN_TEMPLATE_OPENINGS = (
    "earlier we've built a list of facts",
    "you're still working towards solving this task",
    "here is the plan of action",
    "below i will present you a task",
)

#: What a masked action half is replaced with.
#:
#: A single constant string, which has a consequence worth stating plainly
#: because it decides how the masking ablations may be read: two masked actions
#: embed identically, so `action_sim` between them is 1.0 by construction. For
#: prompts that were already verbatim re-issues this reproduces the similarity
#: they had; for `mask_all_llm_prompts` it *manufactures* similarity that was
#: not there.
#:
#: So the mask transforms are upper bounds on what the action axis can do, NOT
#: removals of it. The clean removal is `PlateauConfig(novelty_only=True)`,
#: which pins action_sim below every ceiling and so deletes the only channel
#: scaffold prompt text can reach. `scripts/trail_scaffold_investigation.py`
#: reports that separately as the action-axis upper bound, and it is the number
#: any claim about scaffold contribution should rest on.
MASK_TOKEN = "<scaffold-prompt-masked>"


@dataclass(frozen=True)
class EnrichedTurn:
    """One turn, plus where it came from."""

    action: str
    observation: str
    #: "TOOL" or "LLM" -- the OpenInference span kind that produced this turn.
    span_kind: str
    #: Position in the untransformed trace, kept so a transformed trace can
    #: still be traced back to the span it came from.
    source_index: int

    @property
    def is_llm(self) -> bool:
        return self.span_kind == "LLM"

    @property
    def is_tool(self) -> bool:
        return self.span_kind == "TOOL"

    @property
    def template_family(self) -> str | None:
        """Which known harness template this action opens with, if any."""
        if not self.is_llm:
            return None
        body = self.action.lower()
        # The action renders as "<model>(<prompt>)"; look inside the parens.
        inner = body.split("(", 1)[1] if "(" in body else body
        for opening in KNOWN_TEMPLATE_OPENINGS:
            if opening in inner[:400]:
                return opening
        return None

    def as_pair(self) -> tuple[str, str]:
        return (self.action, self.observation)


def normalise(text: str) -> str:
    return " ".join((text or "").split())


def enriched_turns(trace: dict, mode: str = "tool+llm") -> list[EnrichedTurn]:
    """`spans_to_turns`, but keeping the span kind.

    Mirrors `eval.trail.spans_to_turns` exactly -- same walk order, same
    `_tool_turn`/`_llm_turn` renderers, same "drop turns with no observation"
    rule -- so the pairs it yields are identical to the production loader's.
    `test_trail_provenance.py` pins that equivalence.
    """
    kinds = SPAN_MODES[mode]
    out: list[EnrichedTurn] = []
    for root in trace.get("spans") or []:
        for span in _walk(root):
            attrs = span.get("span_attributes") or {}
            kind = attrs.get("openinference.span.kind")
            if kind not in kinds:
                continue
            turn = _tool_turn(attrs) if kind == "TOOL" else _llm_turn(attrs)
            if turn is not None and turn[1]:
                out.append(
                    EnrichedTurn(
                        action=turn[0],
                        observation=turn[1],
                        span_kind=kind,
                        source_index=len(out),
                    )
                )
    return out


def load_enriched(
    root: Path | str = DEFAULT_ROOT, mode: str = "tool+llm"
) -> dict[str, tuple[TrailTrace, list[EnrichedTurn]]]:
    """`name -> (TrailTrace, enriched turns)`, mirroring `load_trail`."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"{root} does not exist. TRAIL is gated and is never committed -- "
            f"run `python scripts/fetch_trail.py` after `hf auth login`."
        )
    out: dict[str, tuple[TrailTrace, list[EnrichedTurn]]] = {}
    for directory, split in SPLITS.items():
        trace_dir = root / directory
        ann_dir = root / f"processed_annotations_{split}"
        if not trace_dir.is_dir():
            continue
        for path in sorted(trace_dir.glob("*.json")):
            ann_path = ann_dir / path.name
            if not ann_path.is_file():
                continue
            trace = _load_json(path)
            annotation = _load_json(ann_path)
            raw = [
                e["category"]
                for e in (annotation.get("errors") or [])
                if e.get("category")
            ]
            for value in raw:
                RAW_TO_CANONICAL[value] = canonical_category(value)
            turns = enriched_turns(trace, mode=mode)
            name = f"{split}/{path.stem}"
            out[name] = (
                TrailTrace(
                    name=name,
                    split=split,
                    trace_id=trace.get("trace_id", path.stem),
                    turns=[t.as_pair() for t in turns],
                    categories=frozenset(canonical_category(c) for c in raw),
                    n_spans=count_spans(trace),
                ),
                turns,
            )
    return out


# --- which LLM turns are the harness repeating itself -------------------------


def repeated_llm_action_indices(turns: list[EnrichedTurn]) -> set[int]:
    """Positions of LLM turns whose action text already appeared earlier.

    Keyed on observed repetition rather than on `KNOWN_TEMPLATE_OPENINGS`, so a
    template this module has never seen is still caught. Only the *second* and
    later occurrences are returned: the first issuance of a prompt is not the
    harness looping, and removing it would delete content rather than
    de-duplicate it.
    """
    seen: set[str] = set()
    out: set[int] = set()
    for index, turn in enumerate(turns):
        key = normalise(turn.action)
        if turn.is_llm and key in seen:
            out.add(index)
        seen.add(key)
    return out


# --- the representations ------------------------------------------------------
#
# Every transform takes `list[EnrichedTurn]` and returns `list[EnrichedTurn]`,
# so they compose and so a transformed trace still knows its provenance. The
# detectors consume `[t.as_pair() for t in ...]`.


def current(turns: list[EnrichedTurn]) -> list[EnrichedTurn]:
    """R1: what the README table scores. Identity."""
    return list(turns)


def tool_only(turns: list[EnrichedTurn]) -> list[EnrichedTurn]:
    """R2: drop every LLM turn. The faithful action->observation reading."""
    return [t for t in turns if t.is_tool]


def drop_repeated_llm_prompts(turns: list[EnrichedTurn]) -> list[EnrichedTurn]:
    """R3: drop only the LLM turns whose prompt the harness has re-issued.

    Deletion, so it removes the agent's completion along with the harness's
    prompt. That is the aggressive reading and is why R4 exists beside it.
    """
    drop = repeated_llm_action_indices(turns)
    return [t for i, t in enumerate(turns) if i not in drop]


def mask_repeated_llm_prompts(turns: list[EnrichedTurn]) -> list[EnrichedTurn]:
    """R5: mask the re-issued prompt, keep everything the agent produced.

    The conservative normalisation. The action half of a repeated-template LLM
    turn becomes `MASK_TOKEN`; its observation -- the model's own completion --
    is untouched, and tool turns are untouched entirely. Trace length is
    preserved exactly, which matters because dropping turns costs recall on its
    own regardless of what was dropped.
    """
    mask = repeated_llm_action_indices(turns)
    return [
        replace(t, action=MASK_TOKEN) if i in mask else t
        for i, t in enumerate(turns)
    ]


def mask_all_llm_prompts(turns: list[EnrichedTurn]) -> list[EnrichedTurn]:
    """R6: mask every LLM prompt, repeated or not.

    The upper bound on what masking the action half can do. If R5 changes
    nothing and R6 changes nothing, no amount of scaffold-prompt handling can
    move the result and the cause lies on the observation axis.
    """
    return [replace(t, action=MASK_TOKEN) if t.is_llm else t for t in turns]


#: Name -> transform, in the order the report prints them.
REPRESENTATIONS = {
    "current": current,
    "tool_only": tool_only,
    "drop_repeated_llm_prompts": drop_repeated_llm_prompts,
    "mask_repeated_llm_prompts": mask_repeated_llm_prompts,
    "mask_all_llm_prompts": mask_all_llm_prompts,
}

#: Human-readable one-liners, carried into metrics.json.
REPRESENTATION_NOTES = {
    "current": "tool+llm, untransformed -- the representation the README scores",
    "tool_only": "every LLM turn dropped; tool spans only",
    "drop_repeated_llm_prompts": (
        "LLM turns whose action text already appeared are deleted, completion "
        "included"
    ),
    "mask_repeated_llm_prompts": (
        "re-issued LLM prompts replaced by a constant; completions and tool "
        "turns untouched; trace length preserved"
    ),
    "mask_all_llm_prompts": (
        "every LLM prompt replaced by a constant; completions and tool turns "
        "untouched; trace length preserved"
    ),
}
