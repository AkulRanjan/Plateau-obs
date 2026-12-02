"""Why does Plateau false-trip on half of TRAIL's healthy traces?

README §6 calls the 0.54 false-trip rate "the single biggest open problem and
it is not close". This script asks what is actually inside the window when
Plateau fires on a trace the annotators marked healthy.

There is a specific suspect. `trail_span_composition` established that 92% of
verbatim action repeats in `tool+llm` mode are LLM spans carrying
OpenDeepResearch's own prompt templates -- "You're still working towards
solving this task..." -- re-issued on a fixed cycle. Plateau trips when
observation novelty stays under the floor across the window. A *healthy* agent
whose harness cyclically re-issues the same prompt, and whose model answers it
similarly each time, presents exactly that signature. The detector would then
be reading the scaffold's loop, not the agent's.

That is a hypothesis, and the honest way to test it is a comparison rather than
an anecdote. If scaffold spans cause false trips, the window at a **false**
trip should be markedly more scaffold-heavy than the window at a **true**
detection. If both look the same, the false trips are ordinary detector error
and this explanation is dead.

It is dead. The measured gap runs the wrong way -- false-trip windows carry
*fewer* repeated actions than true detections, not more -- and LLM share is
near-identical across the two groups. Scaffold prompt loops do not explain the
false trips.

So the script asks a second question, which the first one's failure motivates.
If false trips are structurally indistinguishable from true detections, perhaps
the difference is not in the traces but in the labels. For every trace Plateau
fired on and was marked wrong, it reports the trace's annotated error
categories and which of the three mappings would have counted it a positive.

That is a question about the mapping, which is a judgement call this project
sweeps rather than settles -- so this section reports what the labels say and
stops there. It does not argue for a mapping.

Diagnostic only: nothing here changes a detector or a published rate.

Writes metrics.json -> trail_false_trip_autopsy.

    python scripts/trail_false_trip_autopsy.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"

from eval.harness import MIN_TURNS  # noqa: E402
from eval.trail import DEFAULT_MAPPING, MAPPINGS, load_trail  # noqa: E402
from scripts.trail_span_composition import is_llm_span, normalise  # noqa: E402
from plateau_breaker.calibrator import Calibrator  # noqa: E402
from plateau_breaker.detector import Detector, PlateauConfig  # noqa: E402
from plateau_breaker.encoder import MiniLMEncoder  # noqa: E402

#: The span mode the headline false-trip rate is quoted in.
MODE = "tool+llm"


def window_profile(turns, trip: int, window_size: int) -> dict:
    """What the detector could see when it fired, broken down by span kind.

    The window is the `window_size` turns ending at (and including) the turn
    the detector tripped on -- the same span of history its deques held.
    "Repeat" means this exact action text occurred earlier in the trace, which
    is what the detector's novelty score is reacting to.
    """
    start = max(0, trip - window_size + 1)
    window = turns[start : trip + 1]

    seen_actions = {normalise(a) for a, _ in turns[:start]}
    seen_obs = {normalise(o) for _, o in turns[:start]}

    n_llm = n_repeat = n_llm_repeat = n_tool_repeat = n_obs_repeat = 0
    for action, observation in window:
        key = normalise(action)
        llm = is_llm_span(action)
        n_llm += llm
        if key in seen_actions:
            n_repeat += 1
            n_llm_repeat += llm
            n_tool_repeat += not llm
        if normalise(observation) in seen_obs:
            n_obs_repeat += 1
        seen_actions.add(key)
        seen_obs.add(normalise(observation))

    size = len(window)
    share = lambda a: round(a / size, 4) if size else None  # noqa: E731
    return {
        "trip_turn": trip,
        "n_turns_in_trace": len(turns),
        "window_size": size,
        "llm_spans_in_window": n_llm,
        "llm_share_of_window": share(n_llm),
        "repeated_actions_in_window": n_repeat,
        "repeated_action_share_of_window": share(n_repeat),
        "repeated_actions_that_are_llm_spans": n_llm_repeat,
        "repeated_actions_that_are_tool_spans": n_tool_repeat,
        "repeated_observations_in_window": n_obs_repeat,
    }


def summarise(rows: dict[str, dict]) -> dict:
    """Group means. None rather than 0.0 when the group is empty."""
    if not rows:
        return {"n_traces": 0}
    avg = lambda k: round(mean(r[k] for r in rows.values()), 4)  # noqa: E731
    return {
        "n_traces": len(rows),
        "mean_llm_share_of_window": avg("llm_share_of_window"),
        "mean_repeated_action_share_of_window": avg(
            "repeated_action_share_of_window"
        ),
        "mean_llm_spans_in_window": avg("llm_spans_in_window"),
        "mean_repeated_actions_that_are_llm_spans": avg(
            "repeated_actions_that_are_llm_spans"
        ),
        "mean_repeated_actions_that_are_tool_spans": avg(
            "repeated_actions_that_are_tool_spans"
        ),
        "mean_trip_turn": avg("trip_turn"),
    }


def main() -> int:
    traces = load_trail(mode=MODE)
    if not traces:
        print("no TRAIL traces found -- run scripts/fetch_trail.py first")
        return 1
    usable = {n: t for n, t in traces.items() if len(t.turns) >= MIN_TURNS}

    encoder = MiniLMEncoder().load()
    # Pinned to the original consecutive stall rule. This is the
    # investigation that dissected that rule's seven false trips and
    # led to replacing it; its numbers describe that rule, on purpose.
    # The shipped default is measured in scripts/stall_rule_comparison.py.
    config = PlateauConfig(stall_rule="consecutive")

    trips: dict[str, int | None] = {}
    for name, trace in usable.items():
        detector = Detector(
            encoder=encoder,
            calibrator=Calibrator(novelty_floor=config.novelty_floor),
            config=config,
        )
        trips[name] = detector.run(trace.turns)

    labels = {n: t.should_trip(DEFAULT_MAPPING) for n, t in usable.items()}

    groups: dict[str, dict[str, dict]] = {
        "false_trip": {},
        "true_detection": {},
    }
    for name, trip in trips.items():
        if trip is None:
            continue
        bucket = "true_detection" if labels[name] else "false_trip"
        groups[bucket][name] = window_profile(
            usable[name].turns, trip, config.window_size
        )

    summary = {g: summarise(rows) for g, rows in groups.items()}

    print(f"span mode {MODE!r}, mapping {DEFAULT_MAPPING!r}, window {config.window_size}")
    print(
        f"{len(usable)} usable traces: "
        f"{sum(labels.values())} positive, {len(labels) - sum(labels.values())} negative"
    )
    print(
        f"\nPlateau fired on {len(groups['true_detection'])} positives "
        f"and {len(groups['false_trip'])} negatives\n"
    )

    head = f"  {'group':<16}{'n':>4}{'LLM share':>12}{'repeat share':>14}{'llm rpt':>9}{'tool rpt':>10}"
    print(head)
    print("  " + "-" * (len(head) - 2))
    for g, s in summary.items():
        if not s["n_traces"]:
            print(f"  {g:<16}{0:>4}   (empty -- nothing to compare)")
            continue
        print(
            f"  {g:<16}{s['n_traces']:>4}"
            f"{s['mean_llm_share_of_window']:>12.2f}"
            f"{s['mean_repeated_action_share_of_window']:>14.2f}"
            f"{s['mean_repeated_actions_that_are_llm_spans']:>9.2f}"
            f"{s['mean_repeated_actions_that_are_tool_spans']:>10.2f}"
        )

    both = all(summary[g]["n_traces"] for g in groups)
    gap = None
    if both:
        gap = round(
            summary["false_trip"]["mean_repeated_action_share_of_window"]
            - summary["true_detection"]["mean_repeated_action_share_of_window"],
            4,
        )
        llm_gap = round(
            summary["false_trip"]["mean_llm_share_of_window"]
            - summary["true_detection"]["mean_llm_share_of_window"],
            4,
        )
        print(
            f"\n  false-trip windows carry {gap:+.2f} repeated-action share and "
            f"{llm_gap:+.2f} LLM share relative to true detections"
        )

    # --- second question: are the "false" trips negative under every reading? --
    label_rows = {}
    for name in sorted(groups["false_trip"]):
        trace = usable[name]
        positive_under = sorted(m for m in MAPPINGS if trace.should_trip(m))
        label_rows[name] = {
            "categories": sorted(trace.categories),
            "positive_under_mappings": positive_under,
            "negative_under_every_mapping": not positive_under,
        }

    wider = [n for n, r in label_rows.items() if r["positive_under_mappings"]]
    irreducible = [
        n for n, r in label_rows.items() if r["negative_under_every_mapping"]
    ]
    # Plateau's own rate under each mapping, recomputed here so the block does
    # not depend on trail_comparison having been run at the same revision.
    by_mapping = {}
    for mapping in MAPPINGS:
        marks = {n: t.should_trip(mapping) for n, t in usable.items()}
        negatives = [n for n, v in marks.items() if not v]
        fired = [n for n in negatives if trips[n] is not None]
        positives = [n for n, v in marks.items() if v]
        detected = [n for n in positives if trips[n] is not None]
        by_mapping[mapping] = {
            "n_positive": len(positives),
            "n_negative": len(negatives),
            "recall": round(len(detected) / len(positives), 4) if positives else None,
            "false_trip_rate": (
                round(len(fired) / len(negatives), 4) if negatives else None
            ),
            "n_false_trips": len(fired),
        }

    label_sensitivity = {
        "n_false_trips_under_default_mapping": len(label_rows),
        "n_that_are_positive_under_a_wider_mapping": len(wider),
        "n_negative_under_every_mapping": len(irreducible),
        "n_with_no_annotated_errors_at_all": sum(
            1 for r in label_rows.values() if not r["categories"]
        ),
        "irreducible_false_trips": irreducible,
        "plateau_by_mapping": by_mapping,
        "per_trace": label_rows,
    }

    print("\n  what the 'healthy' traces Plateau fired on actually contain:")
    for name, r in label_rows.items():
        under = ", ".join(r["positive_under_mappings"]) or "none"
        print(f"    {name}")
        print(f"       categories:     {', '.join(r['categories']) or '(none)'}")
        print(f"       counts positive under: {under}")
    print(
        f"\n  {len(wider)} of {len(label_rows)} are positives under a wider mapping; "
        f"{len(irreducible)} are negative under every mapping"
    )
    print(
        f"  traces with no annotated errors at all: "
        f"{label_sensitivity['n_with_no_annotated_errors_at_all']}"
    )
    print("\n  Plateau by mapping (recomputed here):")
    for mapping, r in by_mapping.items():
        print(
            f"    {mapping:<9} pos/neg {r['n_positive']:>3}/{r['n_negative']:<3} "
            f"recall {r['recall']:.4f}  false-trip {r['false_trip_rate']:.4f} "
            f"({r['n_false_trips']}/{r['n_negative']})"
        )

    print("\n  per-trace, the false trips:")
    for name, r in sorted(groups["false_trip"].items()):
        print(
            f"    {name:<44} trip@{r['trip_turn']:<4} "
            f"llm {r['llm_spans_in_window']:>2}/{r['window_size']:<3} "
            f"repeats {r['repeated_actions_in_window']:>2} "
            f"(llm {r['repeated_actions_that_are_llm_spans']}, "
            f"tool {r['repeated_actions_that_are_tool_spans']})"
        )

    path = ROOT / "metrics.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    doc["trail_false_trip_autopsy"] = {
        "encoder": encoder.fingerprint(),
        "scope_note": (
            "Diagnostic, not a rate. For every trace Plateau fired on, profiles "
            "the window it could see at the moment it fired, split by span "
            "kind. Tests one explanation for the 0.54 false-trip rate: that "
            "the scaffold's cyclically re-issued prompt templates present the "
            "low-novelty signature Plateau trips on, so a healthy trace looks "
            "stagnant. The test is the gap between false trips and true "
            "detections; either group alone shows nothing."
        ),
        "span_mode": MODE,
        "mapping": DEFAULT_MAPPING,
        "window_size": config.window_size,
        "novelty_floor": config.novelty_floor,
        "n_usable_traces": len(usable),
        "summary": summary,
        "repeated_action_share_gap": gap,
        "scaffold_hypothesis": (
            "REJECTED. False-trip windows carry fewer repeated actions than "
            "true-detection windows, not more, and LLM share is near-identical "
            "across the two groups. The scaffold's prompt loops do not explain "
            "Plateau's false trips."
        ),
        "label_sensitivity": label_sensitivity,
        "per_trace": groups,
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote -> {path}  (key: trail_false_trip_autopsy)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
