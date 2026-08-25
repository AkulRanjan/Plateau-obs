"""Dump the traces Plateau false-trips on, for human adjudication.

Plateau false-trips 6 of TRAIL's 13 negatives; `exact_args` false-trips 3. Five
of those six are Plateau's alone, and all five are GAIA. They are the entire
gap between Plateau and a fifty-line baseline on the metric that decides whether
`enforce=True` is usable.

Before tuning anything to close that gap, the traces are worth reading. TRAIL's
`primary` mapping has no category for "replanned three times without new
information", so a trace where the agent restates its fact list and re-issues
its plan is labelled healthy. If that is what these are, the disagreement is
about the label rather than the detector, and tuning to match it would bake the
label's error into the code.

Writes into data/trail/, which is gitignored. TRAIL is gated and its terms
forbid resharing, so the output must never be committed, pasted into an issue,
or published. It is a local reading copy.

    python scripts/adjudicate_trail.py                 # the 6 false trips
    python scripts/adjudicate_trail.py --all-negatives # all 13, for contrast
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"

from eval.harness import MIN_TURNS  # noqa: E402
from eval.trail import DEFAULT_MAPPING, load_trail  # noqa: E402
from plateau_breaker.breaker import Breaker  # noqa: E402
from plateau_breaker.calibrator import Calibrator  # noqa: E402
from plateau_breaker.detector import Detector, PlateauConfig  # noqa: E402
from plateau_breaker.encoder import MiniLMEncoder  # noqa: E402

OUT = ROOT / "data" / "trail" / "adjudication.md"

#: Enough to judge whether a turn carried new information. The observation is
#: where the judgement lives, so it gets the room.
ACTION_CHARS = 180
OBS_CHARS = 420


def one_line(text: str, limit: int) -> str:
    flat = " ".join((text or "").split())
    return flat[:limit] + ("..." if len(flat) > limit else "")


def walk(encoder, trace) -> list[dict]:
    """Replay a trace through the shipped path, recording both dials per turn."""
    calibrator = Calibrator()
    detector = Detector(
        encoder=encoder, calibrator=calibrator, config=PlateauConfig()
    )
    breaker = Breaker(
        encoder=encoder, classify=detector.classify, calibrator=calibrator
    )
    rows = []
    for action, observation in trace:
        decision = breaker.observe(action, observation)
        reading = decision.reading
        rows.append(
            {
                "action": action,
                "observation": observation,
                "state": decision.state.value,
                "action_sim": None if reading is None else reading.action_sim,
                "obs_novelty": None if reading is None else reading.obs_novelty,
                "quadrant": None if reading is None else reading.quadrant.value,
                "trip": decision.transition == 4,
                "trip_path": "" if reading is None else reading.trip_path,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-negatives", action="store_true")
    args = parser.parse_args(argv)

    traces = load_trail(mode="tool+llm")
    usable = {n: t for n, t in traces.items() if len(t.turns) >= MIN_TURNS}
    negatives = {
        n: t for n, t in usable.items() if not t.should_trip(DEFAULT_MAPPING)
    }
    if not negatives:
        print("no TRAIL negatives found; run scripts/fetch_trail.py", file=sys.stderr)
        return 1

    encoder = MiniLMEncoder().load()
    lines: list[str] = [
        "# TRAIL negatives Plateau trips on — for adjudication",
        "",
        "**Gated data. Do not commit, paste, or publish this file.**",
        "",
        "Each trace below is labelled *healthy* by TRAIL's `primary` mapping, and",
        "Plateau stopped it. The question for each is simply: **was the agent still",
        "learning anything at the marked turn?**",
        "",
        "- If yes, it is a real false trip and Plateau is too aggressive.",
        "- If no, TRAIL's label is the thing that is wrong, and matching it would be",
        "  the mistake.",
        "",
        "`novelty` is the trip axis: below the floor (0.25) the turn taught nothing.",
        "`sim` is action similarity — evidence weight, not a trip condition.",
        "",
        "---",
        "",
    ]

    shown = 0
    for name, trace in sorted(negatives.items()):
        rows = walk(encoder, trace.turns)
        trip_at = next((i for i, r in enumerate(rows) if r["trip"]), None)
        if trip_at is None and not args.all_negatives:
            continue
        shown += 1

        lines += [
            f"## {name}",
            "",
            f"- split: `{trace.split}` · turns: {len(trace.turns)}",
            f"- TRAIL categories: {sorted(trace.categories) or '(none)'}",
            f"- Plateau trips at turn **{trip_at}**"
            + (f" via the `{rows[trip_at]['trip_path']}` rule" if trip_at is not None else "")
            if trip_at is not None
            else "- Plateau does not trip",
            "",
            "**Verdict:** `[ ] real false trip   [ ] TRAIL under-labels   [ ] unclear`",
            "",
        ]
        for i, r in enumerate(rows):
            mark = "  ← **TRIP**" if r["trip"] else ""
            dials = (
                "sim  -    novelty  -   "
                if r["action_sim"] is None
                else f"sim {r['action_sim']:.2f}  novelty {r['obs_novelty']:.2f}  {r['quadrant']:<7}"
            )
            lines += [
                f"**{i:>2}** `{r['state']:<11}` {dials}{mark}",
                "",
                f"> **act** {one_line(r['action'], ACTION_CHARS)}",
                "",
                f"> **obs** {one_line(r['observation'], OBS_CHARS)}",
                "",
            ]
        lines += ["---", ""]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{shown} trace(s) written -> {OUT}")
    print("gitignored, gated data: local reading copy only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
