"""Shared scoring for every detector comparison in this repo.

`pyproject.toml` has referenced this module since the determinism contract was
written; it did not exist. Meanwhile `score()` was hand-duplicated in
`scripts/trail_comparison.py` and `scripts/long_trace_comparison.py` with
*divergent rounding* -- one rounds to 4dp, the other stores raw floats, which is
why `metrics.json` carries both `0.5385` and `0.6666666666666666` and why
`scripts/check_readme.py` has to accept six different roundings of every figure.

Neither copy had a test. Both are now this one.

Nothing here embeds, loads a model, or touches the network: given a set of trip
indices and a set of labels it is pure arithmetic, which is what makes it
testable at all.
"""

from __future__ import annotations

from typing import Callable, Iterable, Mapping, Sequence

from eval.baselines import BaselineTurn

#: A detector that needs `trip_after_stall` consecutive stagnant turns cannot
#: fire on a trace shorter than that, so including such traces would report
#: trace length as detector recall -- the exact mistake the §6 sweep made with
#: its two-turn fixtures. Traces below this are counted and excluded, and the
#: count is published.
MIN_TURNS = 8

#: A turn, everywhere in this repo: the action string and what it produced.
Turn = tuple[str, str]
Trace = Sequence[Turn]


def as_baseline_turns(trace: Trace) -> list[BaselineTurn]:
    """Adapt `(action, observation)` tuples to the baselines' input shape.

    The tool name is the action string up to its first ``(`` -- the same
    convention `Detector.run` and `Breaker` use, and the reason
    `live_world.render_call` sorts its arguments.
    """
    return [
        BaselineTurn(
            action_name=action.split("(")[0],
            action_input={"raw": action},
            observation=observation,
            is_error=observation.lower().startswith("error"),
        )
        for action, observation in trace
    ]


def breaker_run(
    encoder,
    trace: Trace,
    config=None,
    idempotent_tools: Iterable[str] = (),
) -> int | None:
    """Run the **shipped** path over a trace. Returns the 0-indexed trip turn.

    `Detector.run` is the raw classifier: it has no state machine, no warmup
    gate, and no cooldown. `Breaker` is what `PlateauGuard` — and therefore
    every user — actually runs.

    They disagreed, and the gap was not small. On the live benchmark
    `Detector.run` caught 4 of 10 positives and `Breaker` caught 0, because
    three of those four fired while the breaker was still CALIBRATING. Every
    accuracy figure in this repo was computed from `Detector.run`, so this
    exists to measure the thing we ship rather than the thing we import.

    Reads `would_block`, not `allowed`, so the answer is the same whether the
    breaker is enforcing or advisory.
    """
    from plateau_breaker.breaker import Breaker
    from plateau_breaker.calibrator import Calibrator
    from plateau_breaker.detector import Detector, PlateauConfig

    config = config or PlateauConfig()
    calibrator = Calibrator(novelty_floor=config.novelty_floor)
    detector = Detector(encoder=encoder, calibrator=calibrator, config=config)
    breaker = Breaker(
        encoder=encoder,
        classify=detector.classify,
        calibrator=calibrator,
        idempotent_tools=idempotent_tools,
    )
    for index, (action, observation) in enumerate(trace):
        if breaker.observe(action, observation).would_block:
            return index
    return None


def arming_report(encoder, traces: Mapping[str, Trace]) -> dict:
    """How often the breaker ever armed at all.

    Published because its absence hid a deadlock for the entire life of the
    project: §5 only learns from *productive* turns, so an agent that stalls
    early never reaches `min_samples`, never leaves CALIBRATING, and can never
    trip. A detector that never arms scores a perfect false-trip rate, which
    looks like success in every other column.
    """
    from plateau_breaker.breaker import Breaker
    from plateau_breaker.calibrator import Calibrator
    from plateau_breaker.detector import Detector, PlateauConfig

    armed, never, warm_turns = 0, [], []
    for name, trace in traces.items():
        calibrator = Calibrator()
        detector = Detector(
            encoder=encoder, calibrator=calibrator, config=PlateauConfig()
        )
        breaker = Breaker(
            encoder=encoder, classify=detector.classify, calibrator=calibrator
        )
        for action, observation in trace:
            breaker.observe(action, observation)
        if calibrator.turns_to_warm is None:
            never.append(name)
        else:
            armed += 1
            warm_turns.append(calibrator.turns_to_warm)

    total = len(traces)
    return {
        "n_traces": total,
        "n_armed": armed,
        "arming_rate": round(armed / total, 4) if total else None,
        "never_armed": sorted(never),
        "mean_turns_to_arm": (
            round(sum(warm_turns) / len(warm_turns), 2) if warm_turns else None
        ),
    }


def score(
    trips: Mapping[str, int | None], labels: Mapping[str, bool]
) -> dict:
    """Recall / false-trip / mean turns-to-detection over one set of traces.

    ``trips`` maps trace name to the 0-indexed turn a detector fired on, or
    None. ``labels`` maps trace name to whether it *should* have fired.

    Rates are None, never 0.0, when the denominator is empty. That distinction
    is load-bearing: a per-split or per-class breakdown can legitimately contain
    zero negatives, and reporting "false-trip 0.00" for a split that had nothing
    to false-trip on would read as a result rather than an absence. Callers
    print "-" for None.
    """
    positives = [n for n, should in labels.items() if should]
    negatives = [n for n, should in labels.items() if not should]
    detected = [n for n in positives if trips.get(n) is not None]
    false_trips = [n for n in negatives if trips.get(n) is not None]
    fired = len(detected) + len(false_trips)
    return {
        "n_positive": len(positives),
        "n_negative": len(negatives),
        "recall": round(len(detected) / len(positives), 4) if positives else None,
        "false_trip_rate": (
            round(len(false_trips) / len(negatives), 4) if negatives else None
        ),
        # Of everything this detector stopped, how much deserved stopping.
        # Recall and false-trip alone cannot answer that, and it is the number a
        # deployer feels: it is the share of interruptions that were justified.
        # A detector that never fires has precision None, not 1.0.
        "precision": round(len(detected) / fired, 4) if fired else None,
        "n_fired": fired,
        "n_detected": len(detected),
        "n_false_trips": len(false_trips),
        "mean_turns_to_detection": (
            round(sum(trips[n] for n in detected) / len(detected), 2)
            if detected
            else None
        ),
        "missed": sorted(n for n in positives if trips.get(n) is None),
        "false_tripped": sorted(false_trips),
    }


def turns_saved(
    trips: Mapping[str, int | None],
    labels: Mapping[str, bool],
    lengths: Mapping[str, int],
) -> dict:
    """Work avoided on true positives, and work destroyed on false trips.

    The metric a deployer actually cares about, and one no script in this repo
    computed. Recall says whether a stall was noticed; this says whether
    noticing it was worth anything. A detector that fires on the last turn of a
    40-turn stall has perfect recall and saves nothing.

    Signed on purpose: `saved` counts turns after a correct trip, `destroyed`
    counts turns after an incorrect one. Reporting only the first would be
    marketing.
    """
    saved = [
        lengths[n] - trips[n]
        for n, should in labels.items()
        if should and trips.get(n) is not None
    ]
    destroyed = [
        lengths[n] - trips[n]
        for n, should in labels.items()
        if not should and trips.get(n) is not None
    ]
    return {
        "turns_saved_total": sum(saved),
        "turns_destroyed_total": sum(destroyed),
        "net_turns_saved": sum(saved) - sum(destroyed),
        "mean_turns_saved_per_detection": (
            round(sum(saved) / len(saved), 2) if saved else None
        ),
    }


def score_by(
    trips: Mapping[str, int | None],
    labels: Mapping[str, bool],
    group_of: Callable[[str], str],
) -> dict:
    """`score()` over everything, plus one entry per group.

    Used for TRAIL's GAIA/SWE-Bench split and the live benchmark's per-class and
    per-model breakdowns. Groups are never averaged into each other -- the
    splits measure different problems, and the TRAIL numbers differ by a factor
    of two between them.
    """
    groups = sorted({group_of(name) for name in labels})
    out = {"all": score(trips, labels)}
    for group in groups:
        members = [n for n in labels if group_of(n) == group]
        out[group] = score(
            {n: trips.get(n) for n in members},
            {n: labels[n] for n in members},
        )
    return out


def perfect_detectors(rows: Mapping[str, Mapping[str, dict]]) -> list[str]:
    """Detectors with recall 1.0 and false-trip 0.0 over `all`.

    Deliberately strict: a detector that never fires has false_trip_rate 0.0 and
    recall 0.0, and must not qualify.
    """
    return [
        label
        for label, r in rows.items()
        if r["all"]["recall"] == 1.0 and r["all"]["false_trip_rate"] == 0.0
    ]


def print_table(rows: Mapping[str, Mapping[str, dict]], key: str = "all") -> None:
    """The house table format, identical across every comparison script."""
    head = f"  {'detector':<22}{'recall':>8}{'false-trip':>12}{'mean TTD':>10}"
    print(head)
    print("  " + "-" * (len(head) - 2))
    for label, r in rows.items():
        a = r[key]
        ttd = (
            "-"
            if a["mean_turns_to_detection"] is None
            else f"{a['mean_turns_to_detection']:.1f}"
        )
        rec = "-" if a["recall"] is None else f"{a['recall']:.2f}"
        fal = "-" if a["false_trip_rate"] is None else f"{a['false_trip_rate']:.2f}"
        print(f"  {label:<22}{rec:>8}{fal:>12}{ttd:>10}")


def usable_traces(
    traces: Mapping[str, Iterable], min_turns: int = MIN_TURNS
) -> dict:
    """Drop traces too short for any multi-turn detector to fire on.

    Returns the survivors. Callers publish the excluded count -- silently
    dropping them would report trace length as detector recall.
    """
    return {name: t for name, t in traces.items() if len(list(t)) >= min_turns}
