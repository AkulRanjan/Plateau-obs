"""Does exact_args beat Plateau on TRAIL, or does it beat it on the scaffold?

`trail_span_composition` established *what* the exact-match family matches in
`tool+llm` mode: a fifth of turns repeat an action verbatim, 92% of those
repeats are LLM spans, and they are OpenDeepResearch re-issuing its own prompt
templates on a fixed cycle. That is the harness looping, not the agent.

It did not establish that removing those spans changes the ranking. The obvious
check -- read the `tool`-mode column of `trail_comparison` -- is confounded
twice over:

  * **The trace set changes.** Only 14 of 148 traces have >= MIN_TURNS *tool*
    spans, against 73 in `tool+llm`. The 14 are a subset, so a recall shift
    could be the harder traces dropping out rather than the spans doing so.
  * **The split composition changes.** All 14 are GAIA; SWE-Bench vanishes
    entirely. exact_args' `tool+llm` strength is concentrated in SWE-Bench
    (0.82 recall there against 0.45 on GAIA), so comparing across modes
    partly compares GAIA against SWE-Bench.

This script removes both. It fixes the corpus to the traces usable in *both*
modes -- the 14 -- and scores every detector on those same traces twice, once
per span mode. Trace set, split mix and labels are then identical by
construction, and the single remaining variable is whether the scaffold's LLM
spans are in the turn stream.

The prediction under the caveat-6 hypothesis is asymmetric and therefore
falsifiable: dropping LLM spans should cost exact_args most of its recall and
cost Plateau comparatively little.

One confound survives the matching, and it needs a control rather than an
argument. Dropping LLM spans does not only remove scaffold repeats, it makes
every trace shorter -- 497 turns to 218 across the matched corpus. Any detector
needing consecutive stagnant turns has less runway, so *some* recall loss is
owed to length alone and would happen even if the removed spans were inert.

`step_cap_25` measures the size of that effect. It compares no content at all
-- see the provenance note in eval/baselines/step_cap.py, which verifies
against the LangGraph source that the check is integer arithmetic over a step
counter -- so it fires exactly when a trace is long enough and never otherwise.
Its recall drop is therefore a pure length effect, and it is the reference
every other detector's drop is measured against. What the hypothesis predicts
is not a large drop for exact_args but an *excess* drop beyond that control.

Writes metrics.json -> trail_matched_spans.

    python scripts/trail_matched_spans.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"

from eval.harness import MIN_TURNS, score  # noqa: E402
from eval.trail import DEFAULT_MAPPING, MAPPINGS, SPAN_MODES, load_trail  # noqa: E402
from scripts.trail_comparison import build_detectors  # noqa: E402
from scripts.trail_span_composition import is_llm_span, normalise  # noqa: E402

#: The two families the caveat is about. Reported for every detector, but the
#: headline delta is between these.
HEADLINE = ("plateau", "exact_args")

#: Pure trace-length probe: no content comparison whatsoever, so its recall
#: drop is the share of every other detector's drop that is owed to traces
#: getting shorter rather than to the scaffold's repeats going away.
LENGTH_CONTROL = "step_cap_25"


def composition(traces) -> dict:
    """Verbatim action repeats over a fixed trace set, split by span kind."""
    n_turns = action_repeats = llm_repeats = tool_repeats = causal_repeats = 0
    for trace in traces.values():
        seen: set[str] = set()
        pairs: dict[str, str] = {}
        for action, observation in trace.turns:
            key, fingerprint = normalise(action), normalise(observation)
            if key in seen:
                action_repeats += 1
                if is_llm_span(action):
                    llm_repeats += 1
                else:
                    tool_repeats += 1
            if pairs.get(key) == fingerprint:
                causal_repeats += 1
            seen.add(key)
            pairs[key] = fingerprint
        n_turns += len(trace.turns)
    pct = lambda a, b: round(100 * a / b, 1) if b else None  # noqa: E731
    return {
        "n_turns": n_turns,
        "verbatim_action_repeats": action_repeats,
        "verbatim_action_repeat_pct": pct(action_repeats, n_turns),
        "action_repeats_from_llm_spans": llm_repeats,
        "action_repeats_from_tool_spans": tool_repeats,
        "causal_repeats": causal_repeats,
    }


def main() -> int:
    per_mode = {mode: load_trail(mode=mode) for mode in SPAN_MODES}
    if not any(per_mode.values()):
        print("no TRAIL traces found -- run scripts/fetch_trail.py first")
        return 1

    # The matched corpus: usable under *every* span mode, so no trace enters or
    # leaves as the mode changes. tool spans are a subset of tool+llm spans, so
    # this is in practice the tool-mode usable set -- asserted, not assumed.
    matched = sorted(
        set.intersection(
            *(
                {n for n, t in traces.items() if len(t.turns) >= MIN_TURNS}
                for traces in per_mode.values()
            )
        )
    )
    if not matched:
        print("no trace is usable in every span mode; nothing to compare")
        return 1

    tool_usable = {n for n, t in per_mode["tool"].items() if len(t.turns) >= MIN_TURNS}
    assert set(matched) == tool_usable, (
        "expected the matched set to be exactly the tool-usable traces, since "
        "tool spans are a subset of tool+llm spans"
    )

    # Labels come from expert annotations, not from spans, so they must be
    # identical across modes. If that ever stops holding the comparison is void.
    for mapping in MAPPINGS:
        by_mode = {
            mode: {n: per_mode[mode][n].should_trip(mapping) for n in matched}
            for mode in per_mode
        }
        first = next(iter(by_mode.values()))
        assert all(v == first for v in by_mode.values()), (
            f"labels differ across span modes under mapping {mapping!r}"
        )

    splits = sorted({per_mode["tool"][n].split for n in matched})
    by_split = {
        s: sum(1 for n in matched if per_mode["tool"][n].split == s) for s in splits
    }
    print(f"matched corpus: {len(matched)} traces usable in every span mode")
    print("  splits: " + ", ".join(f"{s}={c}" for s, c in by_split.items()))

    encoder = None
    comp: dict[str, dict] = {}
    trips: dict[str, dict[str, dict]] = {}
    for mode in SPAN_MODES:
        subset = {n: per_mode[mode][n] for n in matched}
        comp[mode] = composition(subset)
        print(
            f"\nspan mode {mode!r}: {comp[mode]['n_turns']} turns, "
            f"{comp[mode]['verbatim_action_repeats']} verbatim action repeats "
            f"({comp[mode]['verbatim_action_repeat_pct']}%) -- "
            f"{comp[mode]['action_repeats_from_llm_spans']} from LLM spans, "
            f"{comp[mode]['action_repeats_from_tool_spans']} from tool spans"
        )
        if encoder is None:
            from plateau_breaker.encoder import MiniLMEncoder

            encoder = MiniLMEncoder().load()
            detectors = build_detectors(encoder)
        trips[mode] = {
            label: {n: run(t.turns) for n, t in subset.items()}
            for label, run in detectors.items()
        }

    results: dict[str, dict] = {}
    for mapping in MAPPINGS:
        labels = {n: per_mode["tool"][n].should_trip(mapping) for n in matched}
        rows = {
            label: {
                mode: score(trips[mode][label], labels) for mode in SPAN_MODES
            }
            for label in detectors
        }
        for label, r in rows.items():
            a, b = r["tool+llm"]["recall"], r["tool"]["recall"]
            r["recall_delta_dropping_llm_spans"] = (
                None if a is None or b is None else round(b - a, 4)
            )
        # Subtract the length-only effect. A detector whose excess is ~0 lost
        # nothing to the scaffold spans beyond what the shorter traces cost it.
        control = rows[LENGTH_CONTROL]["recall_delta_dropping_llm_spans"]
        for label, r in rows.items():
            d = r["recall_delta_dropping_llm_spans"]
            r["recall_delta_excess_over_length_control"] = (
                None if d is None or control is None else round(d - control, 4)
            )
        results[mapping] = {
            "categories": sorted(MAPPINGS[mapping]),
            "n_positive": sum(labels.values()),
            "n_negative": len(labels) - sum(labels.values()),
            "detectors": rows,
        }

        marker = "  <- quoted in the README" if mapping == DEFAULT_MAPPING else ""
        print(
            f"\nmapping {mapping!r}{marker}: "
            f"positives {results[mapping]['n_positive']}, "
            f"negatives {results[mapping]['n_negative']}"
        )
        head = (
            f"  {'detector':<22}{'tool+llm r':>12}{'tool r':>9}"
            f"{'delta':>9}{'excess':>9}{'t+l ft':>9}{'tool ft':>9}"
        )
        print(head)
        print("  " + "-" * (len(head) - 2))
        fmt = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
        for label, r in rows.items():
            d = r["recall_delta_dropping_llm_spans"]
            x = r["recall_delta_excess_over_length_control"]
            tag = "  <- length control" if label == LENGTH_CONTROL else ""
            print(
                f"  {label:<22}{fmt(r['tool+llm']['recall']):>12}"
                f"{fmt(r['tool']['recall']):>9}"
                f"{('-' if d is None else f'{d:+.2f}'):>9}"
                f"{('-' if x is None else f'{x:+.2f}'):>9}"
                f"{fmt(r['tool+llm']['false_trip_rate']):>9}"
                f"{fmt(r['tool']['false_trip_rate']):>9}{tag}"
            )

    default = results[DEFAULT_MAPPING]["detectors"]
    verdict_deltas = {
        k: {
            "recall_delta": default[k]["recall_delta_dropping_llm_spans"],
            "excess_over_length_control": default[k][
                "recall_delta_excess_over_length_control"
            ],
        }
        for k in HEADLINE
    }
    verdict_deltas[LENGTH_CONTROL] = {
        "recall_delta": default[LENGTH_CONTROL]["recall_delta_dropping_llm_spans"],
        "excess_over_length_control": 0.0,
        "note": "pure trace-length probe; this is the control, not a result",
    }

    path = ROOT / "metrics.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    doc["trail_matched_spans"] = {
        "encoder": encoder.fingerprint(),
        "scope_note": (
            "Settles caveat 6 of the TRAIL section. Same traces, both span "
            "modes: the corpus is fixed to the traces usable under every span "
            "mode, so trace set, split composition and labels are identical "
            "across the two columns and the only variable is whether the "
            "scaffold's LLM spans are in the turn stream. Reading the "
            "tool-mode column of trail_comparison instead confounds this with "
            "a change of trace set (73 -> 14) and of split mix (all 14 are "
            "GAIA; SWE-Bench has no trace with enough tool spans). Dropping "
            "LLM spans also shortens every trace, which costs recall on its "
            "own, so step_cap_25 -- a pure length probe that compares no "
            "content -- carries that effect and every drop is also reported "
            "as an excess over it."
        ),
        "length_control": LENGTH_CONTROL,
        "min_turns_required": MIN_TURNS,
        "n_matched_traces": len(matched),
        "matched_by_split": by_split,
        "span_modes": {k: list(v) for k, v in SPAN_MODES.items()},
        "mappings": {k: sorted(v) for k, v in MAPPINGS.items()},
        "default_mapping": DEFAULT_MAPPING,
        "composition_by_mode": comp,
        "results": results,
        "headline_recall_delta": verdict_deltas,
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote -> {path}  (key: trail_matched_spans)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
