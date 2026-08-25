"""What actually repeats in TRAIL, and who it flatters.

`exact_args` scores recall 0.5833 at false-trip 0.2308 on TRAIL, beating Plateau
on both. Before treating that as a verdict on the two designs, it is worth
asking what the exact-match family is matching.

The answer is mostly the harness. In `tool+llm` mode a fifth of all turns repeat
an action verbatim, but almost none repeat an action *and* its observation --
and the overwhelming majority of those repeated actions are LLM spans carrying
the scaffold's own prompt templates, re-issued on a fixed cycle by
OpenDeepResearch rather than chosen by the agent.

So a detector keyed on exact action strings gets a large, free signal that has
nothing to do with agent behaviour, and a detector keyed on semantic novelty
does not. That is not a fair ranking of the two families, and it is the reason
this script exists rather than the observation living in a commit message.

Needs no encoder: it is string bookkeeping over the loader's output.

Writes metrics.json -> trail_span_composition.

    python scripts/trail_span_composition.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"

from eval.baselines.exact_args import detect as exact_args_detect  # noqa: E402
from eval.harness import MIN_TURNS, as_baseline_turns  # noqa: E402
from eval.trail import DEFAULT_MAPPING, SPAN_MODES, load_trail  # noqa: E402

#: An LLM span renders as "<model>(...)"; a tool span as "<tool>(...)". Matched
#: on the prefix, which is where the name sits.
MODEL_MARKERS = ("o3-mini", "gpt-", "claude-", "o1", "anthropic", "openai")


def is_llm_span(action: str) -> bool:
    return any(m in action[:40].lower() for m in MODEL_MARKERS)


def normalise(text: str) -> str:
    return " ".join((text or "").split())


def main() -> int:
    traces = load_trail(mode="tool+llm")
    if not traces:
        print("no TRAIL traces; run scripts/fetch_trail.py", file=sys.stderr)
        return 1
    usable = {n: t for n, t in traces.items() if len(t.turns) >= MIN_TURNS}

    n_turns = 0
    action_repeats = 0
    causal_repeats = 0
    llm_repeats = 0
    tool_repeats = 0
    traces_with_causal = 0

    for trace in usable.values():
        seen_actions: set[str] = set()
        seen_pairs: dict[str, str] = {}
        causal_here = 0
        for action, observation in trace.turns:
            key, fingerprint = normalise(action), normalise(observation)
            if key in seen_actions:
                action_repeats += 1
                if is_llm_span(action):
                    llm_repeats += 1
                else:
                    tool_repeats += 1
            if seen_pairs.get(key) == fingerprint:
                causal_here += 1
            seen_actions.add(key)
            seen_pairs[key] = fingerprint
        causal_repeats += causal_here
        traces_with_causal += causal_here > 0
        n_turns += len(trace.turns)

    fires = sum(
        1
        for t in usable.values()
        if exact_args_detect(as_baseline_turns(t.turns)) is not None
    )

    pct = lambda a, b: round(100 * a / b, 1) if b else None  # noqa: E731
    block = {
        "scope_note": (
            "String bookkeeping over TRAIL tool+llm spans. No encoder, no "
            "detector state. Establishes what the exact-match baselines are "
            "matching before their scores are compared against Plateau's."
        ),
        "span_modes": {k: list(v) for k, v in SPAN_MODES.items()},
        "mapping": DEFAULT_MAPPING,
        "min_turns_required": MIN_TURNS,
        "n_traces": len(usable),
        "n_turns": n_turns,
        "verbatim_action_repeats": action_repeats,
        "verbatim_action_repeat_pct": pct(action_repeats, n_turns),
        "causal_repeats": causal_repeats,
        "causal_repeat_pct": pct(causal_repeats, n_turns),
        "n_traces_with_a_causal_repeat": traces_with_causal,
        "action_repeats_from_llm_spans": llm_repeats,
        "action_repeats_from_tool_spans": tool_repeats,
        "llm_share_of_action_repeats_pct": pct(llm_repeats, action_repeats),
        "tool_share_of_action_repeats_pct": pct(tool_repeats, action_repeats),
        "exact_args_fires_on_n_traces": fires,
        "finding": (
            "Actions repeat; action-observation pairs almost never do. The "
            "repeats are overwhelmingly scaffold prompt templates on LLM spans, "
            "not agent decisions, so exact-match detectors receive a large "
            "signal unrelated to agent behaviour and semantic detectors do not."
        ),
    }

    print(f"traces {block['n_traces']}, turns {n_turns}")
    print(
        f"verbatim action repeats  {action_repeats} "
        f"({block['verbatim_action_repeat_pct']}%)"
    )
    print(
        f"  from LLM spans         {llm_repeats} "
        f"({block['llm_share_of_action_repeats_pct']}%)"
    )
    print(
        f"  from tool spans        {tool_repeats} "
        f"({block['tool_share_of_action_repeats_pct']}%)"
    )
    print(
        f"action+observation repeats {causal_repeats} "
        f"({block['causal_repeat_pct']}%) in "
        f"{traces_with_causal}/{len(usable)} traces"
    )
    print(f"exact_args fires on      {fires}/{len(usable)} traces")

    path = ROOT / "metrics.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    doc["trail_span_composition"] = block
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote -> {path}  (key: trail_span_composition)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
