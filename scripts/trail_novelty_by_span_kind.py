"""Is the novelty floor reachable at all for LLM-completion text?

`trail_scaffold_investigation` established that Plateau's TRAIL false trips are
not scaffold contamination: they are the agent's own completions resembling
each other, at neighbour cosines of 0.77-0.94. This script asks the obvious
follow-up, which is a question about the encoder and the floor rather than
about the scaffold.

The suspicion has precedent in this project. The thrash floor was removed
because three genuinely different tool calls read `action_sim` 0.7397 against
each other -- MiniLM has no low-similarity region for tool-call strings, so a
threshold placed there was looking for a region that does not exist. If the
same is true of model completions on the novelty axis, then `NOVELTY_FLOOR` is
mis-specified for any representation containing LLM spans, and no amount of
representation filtering will help.

The control comparison already hinted at it: healthy traces that Plateau leaves
alone carry a *higher* stagnant-turn fraction (0.557) than the ones it fires on
(0.5194). If more than half the turns of a healthy trace read as stagnant, the
per-turn signal is close to uninformative and the trip becomes mostly a
question of whether the trace ran long enough to accumulate six in a row.

So this measures, per span kind and per trace label:

  * the distribution of `obs_novelty`;
  * the share of turns falling below the shipped floor;
  * whether *any* floor separates healthy turns from stagnant-trace turns.

That last one is a separability probe, not a tuning exercise. It reports the
best achievable separation so that "the floor is in the wrong place" can be
distinguished from "no floor is in the right place" -- which are different
engineering conclusions. **It does not change a default**, and the value it
finds must not be adopted without an independent corpus: the labels it is
scored against are the same 13 negatives everything else here rests on.

Writes metrics.json -> trail_novelty_by_span_kind.

    python scripts/trail_novelty_by_span_kind.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"

from eval.harness import MIN_TURNS  # noqa: E402
from eval.trail import DEFAULT_MAPPING  # noqa: E402
from eval.trail_provenance import load_enriched  # noqa: E402
from plateau_breaker.detector import PlateauConfig  # noqa: E402
from plateau_breaker.encoder import MiniLMEncoder, cosine  # noqa: E402

MODE = "tool+llm"


def quantiles(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    q = lambda f: round(s[min(len(s) - 1, int(f * len(s)))], 4)  # noqa: E731
    return {
        "n": len(s),
        "mean": round(mean(s), 4),
        "median": round(median(s), 4),
        "p05": q(0.05),
        "p25": q(0.25),
        "p75": q(0.75),
        "p95": q(0.95),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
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
    config = PlateauConfig()
    floor = config.novelty_floor
    w = config.window_size

    # Per-turn novelty over the whole corpus, tagged with span kind and label.
    rows = []
    for name, (_, turns) in usable.items():
        vecs = encoder.encode([t.observation for t in turns])
        for i in range(len(turns)):
            lo = max(0, i - w)
            best = 0.0
            for j in range(lo, i):
                c = cosine(vecs[i], vecs[j])
                best = max(best, c)
            novelty = max(0.0, 1.0 - best) if i > lo else 1.0
            if i == 0:
                continue  # nothing to compare against yet
            rows.append(
                {
                    "trace": name,
                    "span_kind": turns[i].span_kind,
                    "novelty": novelty,
                    "stagnant_trace": labels[name],
                }
            )

    print(f"span mode {MODE!r}, floor {floor}, window {w}")
    print(f"{len(usable)} traces, {len(rows)} turns with a window to compare against\n")

    groups = {
        "llm_healthy": [r for r in rows if r["span_kind"] == "LLM" and not r["stagnant_trace"]],
        "llm_stagnant": [r for r in rows if r["span_kind"] == "LLM" and r["stagnant_trace"]],
        "tool_healthy": [r for r in rows if r["span_kind"] == "TOOL" and not r["stagnant_trace"]],
        "tool_stagnant": [r for r in rows if r["span_kind"] == "TOOL" and r["stagnant_trace"]],
    }

    dist = {}
    print(f"  {'group':<16}{'n':>6}{'mean':>9}{'median':>9}{'p05':>8}{'p95':>8}{'<floor':>9}")
    print("  " + "-" * 65)
    for label, rs in groups.items():
        vals = [r["novelty"] for r in rs]
        below = sum(v < floor for v in vals)
        d = quantiles(vals)
        d["share_below_floor"] = round(below / len(vals), 4) if vals else None
        d["n_below_floor"] = below
        dist[label] = d
        if vals:
            print(
                f"  {label:<16}{d['n']:>6}{d['mean']:>9.4f}{d['median']:>9.4f}"
                f"{d['p05']:>8.4f}{d['p95']:>8.4f}{d['share_below_floor']:>9.4f}"
            )

    # Separability: is there ANY floor that tells healthy turns from
    # stagnant-trace turns? Reported per span kind, best balanced accuracy.
    separability = {}
    for kind in ("LLM", "TOOL"):
        healthy = [r["novelty"] for r in rows if r["span_kind"] == kind and not r["stagnant_trace"]]
        stagnant = [r["novelty"] for r in rows if r["span_kind"] == kind and r["stagnant_trace"]]
        if not healthy or not stagnant:
            continue
        best = None
        for step in range(1, 100):
            cand = step / 100
            # "stagnant" predicted when novelty < cand
            tpr = sum(v < cand for v in stagnant) / len(stagnant)
            fpr = sum(v < cand for v in healthy) / len(healthy)
            bal = (tpr + (1 - fpr)) / 2
            if best is None or bal > best["balanced_accuracy"]:
                best = {
                    "floor": cand,
                    "true_positive_rate": round(tpr, 4),
                    "false_positive_rate": round(fpr, 4),
                    "balanced_accuracy": round(bal, 4),
                }
        separability[kind] = {
            "best_achievable": best,
            "shipped_floor": floor,
            "shipped_floor_tpr": round(
                sum(v < floor for v in stagnant) / len(stagnant), 4
            ),
            "shipped_floor_fpr": round(
                sum(v < floor for v in healthy) / len(healthy), 4
            ),
            "note": (
                "balanced accuracy 0.50 is chance. A best-achievable value near "
                "chance means no floor separates these two populations, which "
                "is a statement about the encoder and the representation, not "
                "about where the threshold currently sits."
            ),
        }
        b = best
        print(
            f"\n  {kind}: best separable floor {b['floor']} -> "
            f"balanced accuracy {b['balanced_accuracy']:.4f} "
            f"(chance = 0.50); shipped floor {floor} gives "
            f"tpr {separability[kind]['shipped_floor_tpr']:.4f} / "
            f"fpr {separability[kind]['shipped_floor_fpr']:.4f}"
        )

    block = {
        "encoder": encoder.fingerprint(),
        "scope_note": (
            "Diagnostic. Measures whether NOVELTY_FLOOR is reachable for real "
            "LLM-completion text, following trail_scaffold_investigation's "
            "finding that Plateau's TRAIL false trips are the agent's own "
            "reasoning resembling itself rather than scaffold repetition. The "
            "separability probe reports the best floor ANY threshold could "
            "achieve so that 'mis-placed threshold' can be told apart from 'no "
            "threshold works'. It changes no default, and the value it finds "
            "must not be adopted from these labels -- they are the same 13 "
            "negatives the rest of the TRAIL evidence rests on."
        ),
        "span_mode": MODE,
        "mapping": DEFAULT_MAPPING,
        "novelty_floor": floor,
        "window_size": w,
        "n_traces": len(usable),
        "n_turns_scored": len(rows),
        "distributions": dist,
        "separability": separability,
    }
    path = ROOT / "metrics.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    doc["trail_novelty_by_span_kind"] = block
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote -> {path}  (key: trail_novelty_by_span_kind)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
