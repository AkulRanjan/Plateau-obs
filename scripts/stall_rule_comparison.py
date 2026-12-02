"""The stall rule: consecutive vs windowed, on every corpus. Writes
metrics.json -> stall_rule_comparison.

The original stall path tripped after ``trip_after_stall`` (6) stagnant readings
*in a row*. The default is now ``stall_k`` (10) stagnant readings among the
last ``stall_m`` (16). This script is the measurement behind that change, and
it scores the shipped path, not only the classifier:

* every configuration over TRAIL (three label mappings, both splits, and the
  onset-localized score from ``eval.trail_onset``), the live benchmark, and
  the five long traces;
* the default configuration through ``Breaker`` as well as ``Detector.run``,
  publishing whether they agree on every trace;
* the default configuration with the raw encoder as well as the memoised one,
  publishing whether every trip turn matched.

    python scripts/stall_rule_comparison.py

Needs data/trail (gated; scripts/fetch_trail.py) and data/bench.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"

from eval.bench_corpus import LABEL_MODES, load_runs, to_traces  # noqa: E402
from eval.bench_runner import DEFAULT_OUT  # noqa: E402
from eval.harness import MIN_TURNS, breaker_run, score  # noqa: E402
from eval.memo_encoder import MemoEncoder  # noqa: E402
from eval.trail import MAPPINGS, load_trail  # noqa: E402
from eval.trail_onset import first_onset, load_onsets, localized_score  # noqa: E402
from eval.traces import IDEMPOTENT_TOOLS, TRACES  # noqa: E402
from plateau_breaker.calibrator import Calibrator  # noqa: E402
from plateau_breaker.detector import Detector, PlateauConfig  # noqa: E402
from plateau_breaker.encoder import MiniLMEncoder  # noqa: E402

#: label, config. The first is the shipped default; the second is the rule it
#: replaced, exactly as it shipped.
CONFIGS: list[tuple[str, PlateauConfig]] = [
    ("window_10_of_16 (default)", PlateauConfig()),
    ("consecutive_6 (previous default)", PlateauConfig(stall_rule="consecutive")),
    *[
        (f"window_{k}_of_16", PlateauConfig(stall_k=k))
        for k in (8, 9, 11, 12)
    ],
    *[
        (f"consecutive_{n}", PlateauConfig(stall_rule="consecutive", trip_after_stall=n))
        for n in (8, 10)
    ],
    ("window_10_of_16 + trip_after_loop=4 (stricter)", PlateauConfig(trip_after_loop=4)),
]
DEFAULT = CONFIGS[0][0]


def run(encoder, turns, config: PlateauConfig, idempotent=()) -> int | None:
    detector = Detector(
        encoder=encoder,
        calibrator=Calibrator(novelty_floor=config.novelty_floor),
        config=config,
    )
    return detector.run(turns, idempotent_tools=idempotent)


def trail_block(encoder, traces, onsets) -> dict:
    out = {}
    for label, config in CONFIGS:
        trips = {n: run(encoder, t.turns, config) for n, t in traces.items()}
        block = {}
        for mapping in MAPPINGS:
            labels = {n: t.should_trip(mapping) for n, t in traces.items()}
            block[mapping] = {
                "all": score(trips, labels),
                **{
                    split: score(
                        {n: trips[n] for n in traces if traces[n].split == split},
                        {n: labels[n] for n in traces if traces[n].split == split},
                    )
                    for split in sorted({t.split for t in traces.values()})
                },
                "localized": localized_score(
                    trips,
                    labels,
                    {n: first_onset(onsets[n], mapping) for n in traces},
                ),
            }
        out[label] = block
    return out


def main() -> int:
    raw = MiniLMEncoder().load()
    encoder = MemoEncoder(raw)

    # --- TRAIL --------------------------------------------------------------
    trail = {
        n: t for n, t in load_trail(mode="tool+llm").items() if len(t.turns) >= MIN_TURNS
    }
    if not trail:
        print("no TRAIL traces found -- run scripts/fetch_trail.py first")
        return 1
    onsets = load_onsets(mode="tool+llm")
    mismatched = [n for n in trail if onsets[n]["n_turns"] != len(trail[n].turns)]
    if mismatched:
        raise SystemExit(f"onset walk disagrees with load_trail on {mismatched[:3]}")
    trail_results = trail_block(encoder, trail, onsets)

    # --- live benchmark -----------------------------------------------------
    bench_traces, _ = to_traces(load_runs(Path(DEFAULT_OUT)))
    bench = {n: t for n, t in bench_traces.items() if len(t.turns) >= MIN_TURNS}
    bench_results = {}
    for label, config in CONFIGS:
        trips = {n: run(encoder, t.turns, config, t.idempotent_tools) for n, t in bench.items()}
        bench_results[label] = {
            mode: score(trips, {n: t.should_trip(mode) for n, t in bench.items()})
            for mode in LABEL_MODES
        }

    # --- long traces --------------------------------------------------------
    long_results = {}
    long_labels = {n: should for n, (_, should) in TRACES.items()}
    for label, config in CONFIGS:
        long_results[label] = {
            "idempotent_declared": score(
                {n: run(encoder, t, config, IDEMPOTENT_TOOLS.get(n, ())) for n, (t, _) in TRACES.items()},
                long_labels,
            ),
            "no_declaration": score(
                {n: run(encoder, t, config) for n, (t, _) in TRACES.items()},
                long_labels,
            ),
        }

    # --- the default, through the shipped path and the raw encoder ----------
    default_config = PlateauConfig()
    corpora = {
        "trail": [(n, t.turns, ()) for n, t in trail.items()],
        "bench": [(n, t.turns, t.idempotent_tools) for n, t in bench.items()],
        "long": [(n, t, IDEMPOTENT_TOOLS.get(n, ())) for n, (t, _) in TRACES.items()],
    }
    agreement = {}
    for name, items in corpora.items():
        detector = {n: run(encoder, turns, default_config, idem) for n, turns, idem in items}
        breaker = {
            n: breaker_run(encoder, turns, default_config, idempotent_tools=idem)
            for n, turns, idem in items
        }
        unmemoised = {n: run(raw, turns, default_config, idem) for n, turns, idem in items}
        agreement[name] = {
            "n_traces": len(items),
            "breaker_matches_detector": detector == breaker,
            "memo_matches_raw_encoder": detector == unmemoised,
            "disagreements": sorted(
                n for n in detector if detector[n] != breaker[n] or detector[n] != unmemoised[n]
            ),
        }

    # --- print --------------------------------------------------------------
    def cell(r):
        rec = "-" if r["recall"] is None else f"{r['recall']:.2f}"
        ft = "-" if r["false_trip_rate"] is None else f"{r['false_trip_rate']:.2f}"
        return f"{rec}/{ft}"

    print(f"{'configuration':50}{'primary':>11}{'strict':>11}{'loc-prim':>11}{'bench':>11}{'long':>11}")
    for label, _ in CONFIGS:
        t = trail_results[label]
        loc = t["primary"]["localized"]
        print(
            f"{label:50}{cell(t['primary']['all']):>11}{cell(t['strict']['all']):>11}"
            f"{loc['localized_recall']:>6.2f}/{loc['healthy_false_trip_rate']:.2f}"
            f"{cell(bench_results[label]['by_outcome']):>11}"
            f"{cell(long_results[label]['idempotent_declared']):>11}"
        )
    for name, a in agreement.items():
        print(f"{name:6} breaker==detector {a['breaker_matches_detector']}  "
              f"memo==raw {a['memo_matches_raw_encoder']}")

    path = ROOT / "metrics.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    doc["stall_rule_comparison"] = {
        "encoder": raw.fingerprint(),
        "scope_note": (
            "Consecutive vs windowed stall rule on every corpus. TRAIL is "
            "tool+llm spans, traces with >= MIN_TURNS turns; 'localized' "
            "charges a trip before the first annotated error as a false trip "
            "(eval/trail_onset.py). The live benchmark honours each task's "
            "idempotent declaration; long traces are reported both ways."
        ),
        "default": DEFAULT,
        "configs": {
            label: {
                "stall_rule": c.stall_rule,
                "stall_k": c.stall_k,
                "stall_m": c.stall_m,
                "trip_after_stall": c.trip_after_stall,
                "trip_after_loop": c.trip_after_loop,
            }
            for label, c in CONFIGS
        },
        "n_trail_traces": len(trail),
        "n_bench_traces": len(bench),
        "trail": trail_results,
        "bench": bench_results,
        "long": long_results,
        "shipped_path_agreement": agreement,
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote -> {path}  (key: stall_rule_comparison)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
