"""Is Plateau's 0.54 healthy false-trip rate scaffold-driven, or detector error?

The premise under test: ~92% of verbatim action repeats in TRAIL `tool+llm` are
the harness re-issuing prompt templates, not the agent repeating itself
(`metrics.json -> trail_span_composition`). If Plateau is reading that harness
loop as agent stagnation, the false trips are an artefact of the input
representation and the detector may be fine.

Two hypotheses, tested separately and reported separately:

  H1 representation contamination -- the detector is reasonable, the input
     makes harness repetition look like semantic stagnation.
  H2 detector weakness -- even with scaffold content removed, Plateau confuses
     legitimate iterative reasoning with stagnation.

There is a structural fact that constrains both, established in
`eval/trail_provenance.py` and re-asserted at runtime here. Plateau's trip axis
is ``obs_novelty``, computed against **observation** vectors only. Scaffold
prompt text in TRAIL lives in the **action** half of LLM turns, which feeds only
``action_sim``. ``action_sim`` sets ``confident``, and ``confident`` only
chooses the 3-turn LOOP path over the 6-turn STALL path. So scaffold repetition
can *accelerate* a trip; it cannot by itself *cause* one. A trip taken by the
stall path is therefore provably not scaffold-caused, and this script reports
the trip path for every false trip rather than inferring it.

Sections
--------
1. attribution -- every healthy false trip, its decisive turns, and for each the
   nearest neighbour that suppressed novelty, with that neighbour's span kind.
2. control -- healthy+false-trip against healthy+no-false-trip on the same
   features. n is 7 against 6; raw counts and effect sizes, no p-values.
3. ablations -- five representations scored on recall / false-trip / TTD /
   true positives lost / false trips removed.
4. true positives -- which loops each ablation stops detecting, and whether
   those loops actually depended on scaffold repetition.

Diagnostic. Changes no detector and no published rate.

Writes metrics.json -> trail_scaffold_investigation.

    python scripts/trail_scaffold_investigation.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from statistics import mean, median, pstdev

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"

from eval.harness import MIN_TURNS, score  # noqa: E402
from eval.trail import DEFAULT_MAPPING, MAPPINGS  # noqa: E402
from eval.trail_provenance import (  # noqa: E402
    MASK_TOKEN,
    REPRESENTATION_NOTES,
    REPRESENTATIONS,
    load_enriched,
    normalise,
    repeated_llm_action_indices,
)
from plateau_breaker.calibrator import Calibrator  # noqa: E402
from plateau_breaker.detector import Detector, PlateauConfig  # noqa: E402
from plateau_breaker.encoder import MiniLMEncoder, cosine  # noqa: E402

MODE = "tool+llm"


# --- running the detector with the window exposed -----------------------------


def run_with_attribution(encoder, turns, config: PlateauConfig):
    """Run Plateau and recover, per turn, which window entry killed novelty.

    The detector does not expose its argmax, so the window walk is recomputed
    here with the same encoder and the same deque geometry. The recomputed
    ``obs_novelty`` is asserted equal to the detector's own reading, which is
    what makes the attribution trustworthy rather than a parallel guess.
    """
    pairs = [(t.action, t.observation) for t in turns]
    detector = Detector(
        encoder=encoder,
        calibrator=Calibrator(novelty_floor=config.novelty_floor),
        config=config,
    )
    trip = detector.run(pairs)
    readings = detector.readings

    if not pairs:
        return trip, readings, []

    flat = encoder.encode([s for pair in pairs for s in pair])
    act_vecs = [flat[2 * i] for i in range(len(pairs))]
    obs_vecs = [flat[2 * i + 1] for i in range(len(pairs))]

    attribution = []
    w = config.window_size
    # `Detector.run` returns as soon as it trips, so `readings` covers turns
    # 0..trip and no further. Attribution beyond that point would describe
    # turns the detector never saw.
    for i in range(len(readings)):
        lo = max(0, i - w)
        best_j, best_cos = None, 0.0
        for j in range(lo, i):
            c = cosine(obs_vecs[i], obs_vecs[j])
            if best_j is None or c > best_cos:
                best_j, best_cos = j, c
        novelty = max(0.0, 1.0 - best_cos) if best_j is not None else 1.0
        # Cross-check against the detector's own dial. float32 encode order can
        # differ in the last bits; 1e-5 is far tighter than the floor's margin.
        assert abs(novelty - readings[i].obs_novelty) < 1e-5, (
            f"attribution diverged from the detector at turn {i}: "
            f"{novelty} vs {readings[i].obs_novelty}"
        )
        attribution.append(
            {
                "turn": i,
                "nearest_obs_neighbour": best_j,
                "neighbour_cosine": round(best_cos, 4) if best_j is not None else None,
                "obs_novelty": round(readings[i].obs_novelty, 4),
                "action_sim": round(readings[i].action_sim, 4),
                "stagnant": readings[i].stagnant,
                "confident": readings[i].confident,
                "quadrant": readings[i].quadrant.value,
            }
        )
    return trip, readings, attribution


def decisive_turns(readings, trip: int, config: PlateauConfig) -> list[int]:
    """The consecutive stagnant run that carried the counter to the trip.

    Walks back from the trip turn while turns stay stagnant, which is exactly
    the evidence the counter accumulated -- a non-stagnant turn would have reset
    it (or, for an idempotent turn, held it; TRAIL declares no idempotent
    tools).
    """
    out = []
    i = trip
    while i >= 0 and readings[i].stagnant:
        out.append(i)
        i -= 1
    return sorted(out)


def classify_repeat(turns, i: int, j: int | None) -> str:
    """What kind of repetition links a turn to the neighbour that muted it."""
    if j is None:
        return "none"
    a, b = turns[i], turns[j]
    same_action = normalise(a.action) == normalise(b.action)
    same_obs = normalise(a.observation) == normalise(b.observation)
    both_llm = a.is_llm and b.is_llm
    both_tool = a.is_tool and b.is_tool

    if same_action and same_obs and both_llm:
        return "verbatim_scaffold_repetition"
    if same_action and both_llm:
        return "structurally_similar_scaffold_repetition"
    if both_llm:
        return "agent_reasoning_repetition"
    if both_tool:
        return "repeated_tool_behaviour"
    return "mixed"


# --- per-trace feature vector for the control comparison ----------------------


def features(turns, readings, config) -> dict:
    scaffold_idx = repeated_llm_action_indices(turns)
    seen_a: set[str] = set()
    verbatim = tool_rep = 0
    for t in turns:
        key = normalise(t.action)
        if key in seen_a:
            verbatim += 1
            tool_rep += t.is_tool
        seen_a.add(key)
    stagnant = [r.stagnant for r in readings]
    longest = best = 0
    for s in stagnant:
        best = best + 1 if s else 0
        longest = max(longest, best)
    n = len(turns)
    return {
        "n_turns": n,
        "n_llm_turns": sum(t.is_llm for t in turns),
        "llm_fraction": round(sum(t.is_llm for t in turns) / n, 4) if n else None,
        "scaffold_repeat_count": len(scaffold_idx),
        "scaffold_repeat_fraction": round(len(scaffold_idx) / n, 4) if n else None,
        "verbatim_repeat_count": verbatim,
        "tool_repeat_count": tool_rep,
        "semantic_repeat_count": sum(stagnant),
        "semantic_repeat_fraction": round(sum(stagnant) / n, 4) if n else None,
        "longest_stagnant_run": longest,
        "mean_obs_novelty": round(mean(r.obs_novelty for r in readings), 4)
        if readings
        else None,
        "mean_action_sim": round(mean(r.action_sim for r in readings), 4)
        if readings
        else None,
    }


def effect_size(a: list[float], b: list[float]) -> float | None:
    """Cohen's d, pooled. None when either group is degenerate."""
    if len(a) < 2 or len(b) < 2:
        return None
    sa, sb = pstdev(a), pstdev(b)
    pooled = ((sa**2 + sb**2) / 2) ** 0.5
    if pooled == 0:
        return None
    return round((mean(a) - mean(b)) / pooled, 3)


def describe(rows: list[dict], key: str) -> dict:
    vals = [r[key] for r in rows if r[key] is not None]
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "mean": round(mean(vals), 4),
        "median": round(median(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def main() -> int:
    loaded = load_enriched(mode=MODE)
    if not loaded:
        print("no TRAIL traces found -- run scripts/fetch_trail.py first")
        return 1

    usable = {
        n: (t, turns) for n, (t, turns) in loaded.items() if len(turns) >= MIN_TURNS
    }
    labels = {n: t.should_trip(DEFAULT_MAPPING) for n, (t, _) in usable.items()}

    encoder = MiniLMEncoder().load()
    # Pinned to the original consecutive stall rule. This is the
    # investigation that dissected that rule's seven false trips and
    # led to replacing it; its numbers describe that rule, on purpose.
    # The shipped default is measured in scripts/stall_rule_comparison.py.
    config = PlateauConfig(stall_rule="consecutive")

    print(f"span mode {MODE!r}, mapping {DEFAULT_MAPPING!r}, "
          f"window {config.window_size}, novelty_floor {config.novelty_floor}")
    print(
        f"{len(usable)} usable traces "
        f"({sum(labels.values())} positive, {len(labels) - sum(labels.values())} negative)\n"
    )

    # ---------------- 1. attribution over every healthy false trip -----------
    base: dict[str, dict] = {}
    for name, (_, turns) in usable.items():
        trip, readings, attribution = run_with_attribution(encoder, turns, config)
        base[name] = {
            "trip": trip,
            "readings": readings,
            "attribution": attribution,
            "features": features(turns, readings, config),
        }

    false_trips = sorted(
        n for n in usable if not labels[n] and base[n]["trip"] is not None
    )
    clean_negatives = sorted(
        n for n in usable if not labels[n] and base[n]["trip"] is None
    )
    true_positives = sorted(
        n for n in usable if labels[n] and base[n]["trip"] is not None
    )

    print("=" * 78)
    print("1. ATTRIBUTION -- every healthy trace Plateau fired on")
    print("=" * 78)

    attribution_rows: dict[str, dict] = {}
    for name in false_trips:
        _, turns = usable[name]
        rec = base[name]
        trip = rec["trip"]
        dec = decisive_turns(rec["readings"], trip, config)
        rows = []
        for i in dec:
            a = rec["attribution"][i]
            j = a["nearest_obs_neighbour"]
            rows.append(
                {
                    **a,
                    "span_kind": turns[i].span_kind,
                    "neighbour_span_kind": turns[j].span_kind if j is not None else None,
                    "neighbour_distance_turns": (i - j) if j is not None else None,
                    "repeat_kind": classify_repeat(turns, i, j),
                    "is_repeated_scaffold_prompt": i
                    in repeated_llm_action_indices(turns),
                }
            )
        kinds = [r["repeat_kind"] for r in rows]
        scaffold_kinds = sum(
            k
            in (
                "verbatim_scaffold_repetition",
                "structurally_similar_scaffold_repetition",
            )
            for k in kinds
        )
        attribution_rows[name] = {
            "trip_turn": trip,
            "ttd": trip,
            "trip_path": rec["readings"][trip].trip_path,
            "n_turns": len(turns),
            "decisive_turns": dec,
            "decisive_window": rows,
            "n_decisive": len(rows),
            "n_decisive_scaffold_linked": scaffold_kinds,
            "scaffold_share_of_decisive": round(scaffold_kinds / len(rows), 4)
            if rows
            else None,
            "repeat_kind_counts": {k: kinds.count(k) for k in sorted(set(kinds))},
            "categories": sorted(usable[name][0].categories),
            "positive_under": sorted(
                m for m in MAPPINGS if usable[name][0].should_trip(m)
            ),
        }
        print(f"\n  {name}")
        print(
            f"    trip@{trip} via '{rec['readings'][trip].trip_path}' path, "
            f"{len(turns)} turns, {len(rows)} decisive stagnant turns"
        )
        print(
            f"    decisive repeat kinds: "
            f"{attribution_rows[name]['repeat_kind_counts']}"
        )
        for r in rows:
            print(
                f"      turn {r['turn']:>3} {r['span_kind']:<5} nov={r['obs_novelty']:.4f} "
                f"sim={r['action_sim']:.4f} <- nn turn {str(r['nearest_obs_neighbour']):>3} "
                f"({r['neighbour_span_kind']}, cos {r['neighbour_cosine']}) "
                f"{r['repeat_kind']}"
            )

    paths = [attribution_rows[n]["trip_path"] for n in false_trips]
    print(f"\n  trip paths across the {len(false_trips)} false trips: "
          f"{ {p: paths.count(p) for p in sorted(set(paths))} }")

    # ---------------- 2. control comparison ----------------------------------
    print("\n" + "=" * 78)
    print("2. CONTROL -- healthy+false-trip vs healthy+no-false-trip")
    print("=" * 78)
    ft_rows = [base[n]["features"] for n in false_trips]
    cn_rows = [base[n]["features"] for n in clean_negatives]
    keys = [
        "n_turns",
        "llm_fraction",
        "scaffold_repeat_count",
        "scaffold_repeat_fraction",
        "verbatim_repeat_count",
        "tool_repeat_count",
        "semantic_repeat_count",
        "semantic_repeat_fraction",
        "longest_stagnant_run",
        "mean_obs_novelty",
        "mean_action_sim",
    ]
    control = {}
    print(f"  n = {len(ft_rows)} false-tripped, {len(cn_rows)} not tripped\n")
    print(f"  {'feature':<28}{'FT mean':>10}{'noFT mean':>11}{'FT med':>9}{'noFT med':>10}{'d':>8}")
    print("  " + "-" * 76)
    for k in keys:
        d = effect_size(
            [r[k] for r in ft_rows if r[k] is not None],
            [r[k] for r in cn_rows if r[k] is not None],
        )
        control[k] = {
            "false_tripped": describe(ft_rows, k),
            "not_tripped": describe(cn_rows, k),
            "cohens_d": d,
        }
        fm = control[k]["false_tripped"].get("mean")
        nm = control[k]["not_tripped"].get("mean")
        fmed = control[k]["false_tripped"].get("median")
        nmed = control[k]["not_tripped"].get("median")
        print(
            f"  {k:<28}{fm:>10}{nm:>11}{fmed:>9}{nmed:>10}"
            f"{('-' if d is None else f'{d:+.2f}'):>8}"
        )

    # ---------------- 3. representation ablations ----------------------------
    print("\n" + "=" * 78)
    print("3. ABLATIONS -- five representations, same trace set")
    print("=" * 78)
    print("  Trace set fixed to the 73 usable under 'current', so TP-lost and")
    print("  FP-removed share a denominator. Transforms that drop turns shorten")
    print("  traces, which costs recall on its own -- mean length is reported.\n")

    ablations = {}
    base_detected = set(true_positives)
    base_ftrips = set(false_trips)
    cur_recall = cur_ft = None
    for label, transform in REPRESENTATIONS.items():
        trips, lengths = {}, []
        for name, (_, turns) in usable.items():
            t2 = transform(turns)
            lengths.append(len(t2))
            detector = Detector(
                encoder=encoder,
                calibrator=Calibrator(novelty_floor=config.novelty_floor),
                config=config,
            )
            trips[name] = detector.run([t.as_pair() for t in t2])
        s = score(trips, labels)
        detected = {n for n in usable if labels[n] and trips[n] is not None}
        ftrips = {n for n in usable if not labels[n] and trips[n] is not None}
        ablations[label] = {
            "note": REPRESENTATION_NOTES[label],
            "recall": s["recall"],
            "false_trip_rate": s["false_trip_rate"],
            "precision": s["precision"],
            "mean_ttd": s["mean_turns_to_detection"],
            "n_detected": s["n_detected"],
            "n_false_trips": s["n_false_trips"],
            "true_positives_lost": sorted(base_detected - detected),
            "true_positives_gained": sorted(detected - base_detected),
            "false_trips_removed": sorted(base_ftrips - ftrips),
            "false_trips_added": sorted(ftrips - base_ftrips),
            "n_true_positives_lost": len(base_detected - detected),
            "n_false_trips_removed": len(base_ftrips - ftrips),
            "mean_trace_length": round(mean(lengths), 2),
        }

    cur_recall = ablations["current"]["recall"]
    cur_ft = ablations["current"]["false_trip_rate"]

    head = (f"  {'representation':<30}{'recall':>8}{'f-trip':>8}{'TTD':>7}"
            f"{'TPlost':>8}{'FPrem':>7}{'len':>7}")
    print(head)
    print("  " + "-" * (len(head) - 2))
    for label, r in ablations.items():
        ttd = "-" if r["mean_ttd"] is None else f"{r['mean_ttd']:.1f}"
        print(
            f"  {label:<30}{r['recall']:>8.4f}{r['false_trip_rate']:>8.4f}{ttd:>7}"
            f"{r['n_true_positives_lost']:>8}{r['n_false_trips_removed']:>7}"
            f"{r['mean_trace_length']:>7.1f}"
        )

    # ---------------- 3b. the action-axis upper bound ------------------------
    #
    # Every mask transform above replaces an action with a *constant*, so two
    # masked turns read action_sim 1.0 against each other. That preserves -- for
    # already-verbatim scaffold re-issues, exactly reproduces -- the similarity
    # they had, and for `mask_all_llm_prompts` it manufactures confidence where
    # there was none. Those representations are upper bounds on what the action
    # axis can do, not removals of it.
    #
    # The clean removal needs no new representation. `action_sim` is the only
    # channel scaffold prompt text can reach, and `novelty_only` pins it to a
    # constant below every ceiling, so `confident` is never true and the 3-turn
    # LOOP path can never fire. Whatever false trips survive that are, by
    # construction, driven purely by observation novelty -- and observations are
    # agent completions and tool results, never scaffold prompts. This is
    # therefore a strict upper bound on scaffold's total contribution.
    print("\n" + "=" * 78)
    print("3b. ACTION-AXIS UPPER BOUND -- novelty_only, current representation")
    print("=" * 78)
    axis_trips = {}
    for name, (_, turns) in usable.items():
        detector = Detector(
            encoder=encoder,
            calibrator=Calibrator(novelty_floor=config.novelty_floor),
            config=PlateauConfig(novelty_only=True, stall_rule="consecutive"),
        )
        axis_trips[name] = detector.run([t.as_pair() for t in turns])
    axis_score = score(axis_trips, labels)
    axis_ftrips = {n for n in usable if not labels[n] and axis_trips[n] is not None}
    axis_detected = {n for n in usable if labels[n] and axis_trips[n] is not None}
    action_axis_bound = {
        "config": "PlateauConfig(novelty_only=True, stall_rule='consecutive')",
        "what_it_removes": (
            "the entire action axis. action_sim is pinned below every ceiling "
            "so 'confident' is never true and the 3-turn LOOP path cannot "
            "fire; only the 6-turn STALL path remains, which reads observation "
            "novelty alone. Scaffold prompt text lives exclusively on the "
            "action axis, so this bounds its total possible contribution."
        ),
        "recall": axis_score["recall"],
        "false_trip_rate": axis_score["false_trip_rate"],
        "mean_ttd": axis_score["mean_turns_to_detection"],
        "n_false_trips": axis_score["n_false_trips"],
        "false_trips_removed": sorted(base_ftrips - axis_ftrips),
        "false_trips_surviving": sorted(base_ftrips & axis_ftrips),
        "n_true_positives_lost": len(base_detected - axis_detected),
        "scaffold_attributable_false_trips_upper_bound": len(base_ftrips - axis_ftrips),
        "scaffold_independent_false_trips_lower_bound": len(base_ftrips & axis_ftrips),
    }
    print(
        f"  recall {cur_recall:.4f} -> {axis_score['recall']:.4f}, "
        f"false-trip {cur_ft:.4f} -> {axis_score['false_trip_rate']:.4f}"
    )
    print(
        f"  false trips removed by deleting the whole action axis: "
        f"{len(base_ftrips - axis_ftrips)} of {len(base_ftrips)}"
    )
    print(
        f"  false trips that survive it (provably scaffold-independent): "
        f"{sorted(base_ftrips & axis_ftrips)}"
    )
    print(f"  true positives lost: {len(base_detected - axis_detected)}")

    # ---------------- 4. true positives the ablations lose -------------------
    print("\n" + "=" * 78)
    print("4. TRUE POSITIVES -- what each representation stops detecting")
    print("=" * 78)
    tp_inspection = {}
    for label, r in ablations.items():
        lost = r["true_positives_lost"]
        rows = []
        for name in lost:
            _, turns = usable[name]
            f = base[name]["features"]
            rows.append(
                {
                    "trace": name,
                    "n_turns": f["n_turns"],
                    "scaffold_repeat_count": f["scaffold_repeat_count"],
                    "scaffold_repeat_fraction": f["scaffold_repeat_fraction"],
                    "tool_repeat_count": f["tool_repeat_count"],
                    "original_trip_turn": base[name]["trip"],
                    "depended_on_scaffold": f["scaffold_repeat_count"] > 0,
                }
            )
        n_dep = sum(r_["depended_on_scaffold"] for r_ in rows)
        tp_inspection[label] = {
            "n_lost": len(rows),
            "n_lost_with_any_scaffold_repetition": n_dep,
            "n_lost_with_no_scaffold_repetition": len(rows) - n_dep,
            "lost": rows,
        }
        if rows:
            print(
                f"\n  {label}: {len(rows)} true positives lost, "
                f"{n_dep} of which contained scaffold repetition, "
                f"{len(rows) - n_dep} of which contained none"
            )
        else:
            print(f"\n  {label}: no true positives lost")

    # ---------------- verdict -------------------------------------------------
    cur = ablations["current"]
    # Ranking by false-trip alone rewards a detector that stops firing: tool_only
    # reaches 0.00 by losing 30 of 38 true positives. The trade a deployer
    # actually faces is false trips removed against true positives lost, so rank
    # on the net and report it even when every option is negative.
    for label, r in ablations.items():
        r["net_false_trips_removed_minus_true_positives_lost"] = (
            r["n_false_trips_removed"] - r["n_true_positives_lost"]
        )
    best = max(
        (a for a in ablations.items() if a[0] != "current"),
        key=lambda kv: (
            kv[1]["net_false_trips_removed_minus_true_positives_lost"],
            kv[1]["recall"],
        ),
    )
    survivors = sorted(base_ftrips - set(best[1]["false_trips_removed"]))
    any_net_positive = [
        k
        for k, r in ablations.items()
        if k != "current" and r["net_false_trips_removed_minus_true_positives_lost"] > 0
    ]

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    print(f"  best non-current representation by false-trip: {best[0]}")
    print(
        f"    recall {cur['recall']:.4f} -> {best[1]['recall']:.4f}, "
        f"false-trip {cur['false_trip_rate']:.4f} -> {best[1]['false_trip_rate']:.4f}, "
        f"{best[1]['n_true_positives_lost']} true positives lost"
    )
    print(f"    false trips surviving it: {len(survivors)}/{len(base_ftrips)}")
    print(
        f"  representations with a net-positive trade: "
        f"{any_net_positive or 'NONE -- every transform costs more true positives than it saves'}"
    )

    doc_block = {
        "encoder": encoder.fingerprint(),
        "scope_note": (
            "Investigation, not a fix. Tests whether Plateau's healthy-trace "
            "false trips on TRAIL are driven by harness prompt-template "
            "repetition (H1, representation contamination) or by the detector "
            "confusing iterative reasoning with stagnation (H2, detector "
            "weakness). Diagnostic only: no detector, default or published "
            "rate is changed by this script. n is small -- 13 negatives, of "
            "which 7 false-trip -- so raw counts and effect sizes are reported "
            "and no significance is claimed."
        ),
        "structural_constraint": (
            "Plateau's trip axis obs_novelty is computed against observation "
            "vectors only. In TRAIL, scaffold prompt text is the ACTION half "
            "of an LLM turn, which feeds only action_sim; action_sim sets "
            "'confident', which only selects the 3-turn LOOP path over the "
            "6-turn STALL path. Scaffold repetition can therefore accelerate a "
            "trip but cannot alone cause one. Trip paths are reported per "
            "false trip rather than assumed."
        ),
        "span_mode": MODE,
        "mapping": DEFAULT_MAPPING,
        "window_size": config.window_size,
        "novelty_floor": config.novelty_floor,
        "trip_after_loop": config.trip_after_loop,
        "trip_after_stall": config.trip_after_stall,
        "mask_token": MASK_TOKEN,
        "n_usable_traces": len(usable),
        "n_positive": sum(labels.values()),
        "n_negative": len(labels) - sum(labels.values()),
        "false_trips": false_trips,
        "clean_negatives": clean_negatives,
        "trip_path_counts": {p: paths.count(p) for p in sorted(set(paths))},
        "attribution": attribution_rows,
        "control_comparison": control,
        "representations": {k: REPRESENTATION_NOTES[k] for k in REPRESENTATIONS},
        "ablations": ablations,
        "true_positive_inspection": tp_inspection,
        "action_axis_upper_bound": action_axis_bound,
        "best_non_current_representation": best[0],
        "best_selected_by": (
            "net false trips removed minus true positives lost; ranking by "
            "false-trip rate alone rewards a detector that stops firing"
        ),
        "representations_with_net_positive_trade": any_net_positive,
        "false_trips_surviving_best_representation": survivors,
    }

    path = ROOT / "metrics.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    doc["trail_scaffold_investigation"] = doc_block
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote -> {path}  (key: trail_scaffold_investigation)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
