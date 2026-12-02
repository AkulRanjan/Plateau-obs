"""Is any detector on TRAIL doing better than counting turns? Writes
metrics.json -> trail_length_control.

Failing TRAIL traces are longer than healthy ones. So the control every TRAIL
number needs is a detector that reads **no content at all** -- a step cap at N
turns -- swept over N. A detector with real signal has to sit above that
curve: more recall at the same false-trip rate. This script draws the curve and
places every detector on it, three ways:

1. **Whole-trace**, the way trail_comparison scores: did it fire anywhere.
2. **Localized** (``eval.trail_onset``): a trip before the first annotated
   error is premature and counts as a false trip. This is the length-controlled
   score, because a step cap can no longer win by firing on long traces.
3. **Within-trace dials**: inside each positive trace, do the turns after the
   first error read more stagnant than the turns before it? Pairing within a
   trace removes task and length as confounds. Measured with a *fixed*
   lookback, because Plateau's dials are a max over a window that fills as the
   trace goes on -- with a growing window, later turns read more repetitive
   whether or not anything went wrong, and that confound is reported too.

    python scripts/trail_length_control.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np  # noqa: E402

from eval.baselines.exact_args import detect as exact_args_detect  # noqa: E402
from eval.harness import MIN_TURNS, as_baseline_turns, score  # noqa: E402
from eval.memo_encoder import MemoEncoder  # noqa: E402
from eval.trail import load_trail  # noqa: E402
from eval.trail_onset import first_onset, load_onsets, localized_score  # noqa: E402
from plateau_breaker.calibrator import Calibrator  # noqa: E402
from plateau_breaker.detector import Detector, PlateauConfig  # noqa: E402
from plateau_breaker.encoder import MiniLMEncoder  # noqa: E402

MAPPINGS_REPORTED = ("primary", "strict")
STEP_CAPS = (8, 10, 12, 14, 16, 18, 20, 25, 30)
FIXED_LOOKBACKS = (2, 4)
#: Thresholds no trace can reach: dials only, never a trip.
NEVER = 10**6


def plateau(encoder, turns, config: PlateauConfig) -> int | None:
    return Detector(
        encoder=encoder,
        calibrator=Calibrator(novelty_floor=config.novelty_floor),
        config=config,
    ).run(turns)


def dials(encoder, turns, window: int) -> list[tuple[float, float]]:
    """(action_sim, obs_novelty) per turn, from the shipped Detector."""
    detector = Detector(
        encoder=encoder,
        calibrator=Calibrator(),
        config=PlateauConfig(trip_after_loop=NEVER, stall_k=NEVER, stall_m=NEVER, window_size=window),
    )
    for action, observation in turns:
        detector.evaluate(action, observation)
    return [(r.action_sim, r.obs_novelty) for r in detector.readings]


def auc_post_more_stagnant(pre: list[float], post: list[float]) -> float | None:
    """P(a post-onset reading is lower than a pre-onset one); 0.5 is chance."""
    if not pre or not post:
        return None
    a, b = np.asarray(pre), np.asarray(post)
    return float((b[:, None] < a[None, :]).mean() + 0.5 * (b[:, None] == a[None, :]).mean())


def within_trace(encoder, traces, onsets, mapping: str, window: int | None) -> dict:
    """Pre- vs post-onset dials inside positive traces.

    ``window=None`` is the shipped window, readings from turn 1 (growing
    window). An integer is a fixed lookback: only turns with a full window are
    compared, so every reading sees the same amount of history.
    """
    skip = 1 if window is None else window
    size = 16 if window is None else window
    novelty = ([], [])
    neg_sim = ([], [])
    lower_novelty = lower_neg_sim = n = 0
    for name, trace in traces.items():
        onset = first_onset(onsets[name], mapping)
        if not trace.should_trip(mapping) or onset is None:
            continue
        if onset < skip + 3 or len(trace.turns) - onset < 3:
            continue
        readings = list(enumerate(dials(encoder, trace.turns, size)))[skip:]
        pre = [r for i, r in readings if i < onset]
        post = [r for i, r in readings if i >= onset]
        n += 1
        for store, j, sign in ((novelty, 1, 1.0), (neg_sim, 0, -1.0)):
            store[0].extend(sign * r[j] for r in pre)
            store[1].extend(sign * r[j] for r in post)
        lower_novelty += np.mean([r[1] for r in post]) < np.mean([r[1] for r in pre])
        lower_neg_sim += np.mean([-r[0] for r in post]) < np.mean([-r[0] for r in pre])
    return {
        "lookback": "shipped window (16, growing)" if window is None else f"fixed {window}",
        "n_traces": n,
        "obs_novelty": {
            "auc_post_more_stagnant": round(auc_post_more_stagnant(*novelty), 4),
            "traces_with_lower_post_mean": int(lower_novelty),
        },
        "action_sim": {
            "auc_post_more_stagnant": round(auc_post_more_stagnant(*neg_sim), 4),
            "traces_with_higher_post_mean": int(lower_neg_sim),
        },
    }


def main() -> int:
    raw = MiniLMEncoder().load()
    encoder = MemoEncoder(raw)
    traces = {
        n: t for n, t in load_trail(mode="tool+llm").items() if len(t.turns) >= MIN_TURNS
    }
    if not traces:
        print("no TRAIL traces found -- run scripts/fetch_trail.py first")
        return 1
    onsets = load_onsets(mode="tool+llm")

    detectors = {
        "plateau (window 10/16, default)": lambda t: plateau(encoder, t, PlateauConfig()),
        "plateau (consecutive 6, previous)": lambda t: plateau(
            encoder, t, PlateauConfig(stall_rule="consecutive")
        ),
        "exact_args": lambda t: exact_args_detect(as_baseline_turns(t)),
        **{
            f"step_cap_{n} (reads no content)": (
                lambda t, n=n: n - 1 if len(t) >= n else None
            )
            for n in STEP_CAPS
        },
    }
    trips = {
        label: {name: run(t.turns) for name, t in traces.items()}
        for label, run in detectors.items()
    }

    results = {}
    for mapping in MAPPINGS_REPORTED:
        labels = {n: t.should_trip(mapping) for n, t in traces.items()}
        mapped_onsets = {n: first_onset(onsets[n], mapping) for n in traces}
        results[mapping] = {
            label: {
                "whole_trace": score(trips[label], labels),
                "localized": localized_score(trips[label], labels, mapped_onsets),
            }
            for label in detectors
        }
        positives = [n for n in traces if labels[n]]
        firsts = sorted(mapped_onsets[n] for n in positives if mapped_onsets[n] is not None)
        results[mapping]["onsets"] = {
            "n_positive": len(positives),
            "n_unmapped": sum(mapped_onsets[n] is None for n in positives),
            "median_onset_turn": firsts[len(firsts) // 2] if firsts else None,
            "n_pre_onset_turns": sum(firsts),
        }
        results[mapping]["within_trace"] = [
            within_trace(encoder, traces, onsets, mapping, w)
            for w in (None, *FIXED_LOOKBACKS)
        ]

    for mapping in MAPPINGS_REPORTED:
        print(f"\nmapping '{mapping}'  {'whole-trace rec/ft':>22}{'localized rec/ft':>20}")
        for label in detectors:
            w = results[mapping][label]["whole_trace"]
            loc = results[mapping][label]["localized"]
            print(
                f"  {label:36}{w['recall']:>9.2f}/{w['false_trip_rate']:.2f}"
                f"{loc['localized_recall']:>15.2f}/{loc['healthy_false_trip_rate']:.2f}"
            )
        for block in results[mapping]["within_trace"]:
            print(
                f"  within-trace, {block['lookback']:28} n={block['n_traces']:<3}"
                f" novelty AUC {block['obs_novelty']['auc_post_more_stagnant']:.3f}"
                f"  action_sim AUC {block['action_sim']['auc_post_more_stagnant']:.3f}"
            )

    path = ROOT / "metrics.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    doc["trail_length_control"] = {
        "encoder": raw.fingerprint(),
        "scope_note": (
            "TRAIL tool+llm, traces with >= MIN_TURNS turns. step_cap_N fires "
            "at turn N-1 on any trace that long and reads no content, so it is "
            "the no-skill reference: a detector with signal must beat it at "
            "equal false-trip rate. 'localized' counts a trip before the first "
            "annotated error as a false trip (eval/trail_onset.py). AUCs are "
            "P(post-onset reading more stagnant than pre-onset); 0.5 is chance."
        ),
        "n_traces": len(traces),
        "step_caps": list(STEP_CAPS),
        "results": results,
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote -> {path}  (key: trail_length_control)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
