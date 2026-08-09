"""All detectors over the live benchmark corpus.

Mirrors scripts/trail_comparison.py deliberately: same detector registry, same
MIN_TURNS, same scorer from eval/harness.py, so this table and the TRAIL table
can be read side by side without translating between them.

Two things this corpus has that TRAIL does not:

* **A real false-trip denominator.** TRAIL supplies 13 negatives; a rate of 0.54
  over 13 is seven traces. Here negatives are half the design.
* **A `plateau_idempotent` row.** TRAIL declares no idempotent tools, so that
  column could never be filled there. `healthy_batch` declares one.

And one thing it does not have: independence. We designed these tasks. The
README says so, and TRAIL stays the headline number.

Reads only the cache in data/bench/runs/ -- no network, no API key.

    python scripts/live_bench_comparison.py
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
from eval.baselines.exact_match import detect as exact_match_detect  # noqa: E402
from eval.baselines.lexical import detect as lexical_detect  # noqa: E402
from eval.baselines.step_cap import (  # noqa: E402
    RECURSION_LIMIT_DOCUMENTED,
    RECURSION_LIMIT_SOURCE,
    detect as step_cap_detect,
)
from eval.bench_corpus import (  # noqa: E402
    LABEL_MODES,
    corpus_report,
    labels,
    load_runs,
    to_traces,
)
from eval.bench_runner import DEFAULT_OUT  # noqa: E402
from eval.bench_world import CLASS_AXES  # noqa: E402
from eval.harness import (  # noqa: E402
    MIN_TURNS,
    as_baseline_turns,
    perfect_detectors,
    print_table,
    score,
    score_by,
)
from plateau_breaker.calibrator import Calibrator  # noqa: E402
from plateau_breaker.detector import Detector, PlateauConfig  # noqa: E402
from plateau_breaker.encoder import MiniLMEncoder  # noqa: E402


def plateau_run(encoder, trace, config: PlateauConfig, idempotent=()) -> int | None:
    detector = Detector(
        encoder=encoder,
        calibrator=Calibrator(novelty_floor=config.novelty_floor),
        config=config,
    )
    return detector.run(trace, idempotent_tools=idempotent)


def build_detectors(encoder):
    """Every entry takes (trace, idempotent_tools); the baselines ignore the second."""
    return {
        "plateau": lambda t, i: plateau_run(encoder, t, PlateauConfig()),
        # Its own row, never folded into `plateau` -- the declaration is a
        # deployment burden the baselines were not offered.
        "plateau_idempotent": lambda t, i: plateau_run(
            encoder, t, PlateauConfig(), idempotent=i
        ),
        "plateau_action_only": lambda t, i: plateau_run(
            encoder, t, PlateauConfig(action_only=True)
        ),
        "plateau_novelty_only": lambda t, i: plateau_run(
            encoder, t, PlateauConfig(novelty_only=True)
        ),
        "exact_match": lambda t, i: exact_match_detect(as_baseline_turns(t)),
        "exact_args": lambda t, i: exact_args_detect(as_baseline_turns(t)),
        "lexical": lambda t, i: lexical_detect(as_baseline_turns(t)),
        "step_cap_25": lambda t, i: step_cap_detect(
            as_baseline_turns(t), recursion_limit=RECURSION_LIMIT_DOCUMENTED
        ),
        "step_cap_10007": lambda t, i: step_cap_detect(
            as_baseline_turns(t), recursion_limit=RECURSION_LIMIT_SOURCE
        ),
    }


def main() -> int:
    root = Path(os.environ.get("PLATEAU_BENCH_RUNS", DEFAULT_OUT))
    try:
        records = load_runs(root)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    traces, stats = to_traces(records)
    if not traces:
        print(f"no usable runs in {root}", file=sys.stderr)
        return 1

    usable = {n: t for n, t in traces.items() if len(t.turns) >= MIN_TURNS}
    excluded_short = len(traces) - len(usable)

    print(f"runs read           {stats['n_records']}")
    print(f"usable traces       {len(usable)}  "
          f"(excluded: {excluded_short} too short, "
          f"{stats['n_excluded_capture_error']} capture errors)")
    print(f"min turns required  {MIN_TURNS}")

    report = corpus_report(usable, stats)
    print(f"empty/malformed     {stats['n_excluded_empty_response']} excluded")
    print(f"label disagreements {report['n_label_disagreements']}"
          f"  <- construction vs outcome; read this first")
    print()

    for name, block in report["by_task_class"].items():
        print(f"  {name:<20} n={block['n']:<4} answered={block['n_answered']:<4} "
              f"turns {block['turns']['min']}-{block['turns']['max']} "
              f"(median {block['turns']['median']})")
    print()

    encoder = MiniLMEncoder().load()
    detectors = build_detectors(encoder)

    # Detectors run once. The labels change with the mode; the trips do not.
    trips = {
        label: {n: run(t.turns, t.idempotent_tools) for n, t in usable.items()}
        for label, run in detectors.items()
    }

    results = {}
    for mode in LABEL_MODES:
        truth = labels(usable, mode)
        rows = {}
        for label in detectors:
            scoped = {n: trips[label][n] for n in truth}
            rows[label] = {
                **score_by(scoped, truth, lambda n: usable[n].task),
                **{
                    f"model:{m}": score(
                        {n: trips[label][n] for n in truth if usable[n].model == m},
                        {n: truth[n] for n in truth if usable[n].model == m},
                    )
                    for m in sorted({t.model for t in usable.values()})
                },
            }

        results[mode] = {
            "n_positive": sum(truth.values()),
            "n_negative": len(truth) - sum(truth.values()),
            "detectors": rows,
            "perfect_detectors": perfect_detectors(rows),
        }

        print(f"label mode '{mode}'  "
              f"positives {results[mode]['n_positive']}, "
              f"negatives {results[mode]['n_negative']}")
        print_table(rows)
        print(f"  recall 1.00 with zero false trips: "
              f"{results[mode]['perfect_detectors'] or 'NONE'}")
        print()

        # Per class. Never averaged -- the four classes measure different things.
        for task_name in sorted(CLASS_AXES):
            if not any(t.task == task_name for t in usable.values()):
                continue
            print(f"  -- {task_name} --")
            print_table(rows, key=task_name)
            print()

    path = ROOT / "metrics.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    doc["live_bench_comparison"] = {
        "encoder": encoder.fingerprint(),
        "scope_note": (
            "LIVE agent traces captured from hosted LLMs against four "
            "environments defined in eval/bench_world.py. Unlike TRAIL these "
            "tasks were designed by us, so this is better controlled but weaker "
            "evidence about the world: the corpus is balanced by construction, "
            "which is exactly what makes it not independent. TRAIL remains the "
            "primary accuracy claim. Runs are captured unguarded and every "
            "detector is scored offline against the same traces."
        ),
        "min_turns_required": MIN_TURNS,
        "n_excluded_too_short": excluded_short,
        "class_axes": CLASS_AXES,
        "corpus": report,
        "results": results,
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote -> {path}  (key: live_bench_comparison)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
