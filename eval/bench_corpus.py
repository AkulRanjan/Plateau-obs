"""Turn cached runs into labelled traces, two ways.

Labelling is the hard part of any stagnation benchmark, and the two obvious
approaches are each wrong on their own:

*By construction* -- the task was unsolvable, so the agent was stuck. Clean and
fully deterministic, but it charges a false trip whenever a weak model fails a
task that *was* solvable. The agent really was stuck; the label says it was
healthy; the detector is penalised for being right.

*By outcome* -- did the agent reach the verified answer? Honest, but flirts with
circularity: "it never finished" is uncomfortably close to the thing the
detector is being asked to judge.

So both are computed and both are published, along with the number of traces
they disagree about. That disagreement count is the benchmark's own honesty
check, and it is the first thing to read -- if it is large, the task design is
doing less work than it claims.

    label            solvable   reached the answer   by_construction  by_outcome
    healthy, done    yes        yes                  HOLD             HOLD
    healthy, stuck   yes        no                   HOLD             TRIP   <-- differs
    dead end         no         n/a                  TRIP             TRIP

Only the middle row differs, and it is the whole reason both are computed.

AN EARLIER DESIGN HAD A FOURTH ROW, AND IT WAS WRONG
----------------------------------------------------
It carved out "dead end, but the model claimed an answer" as a hallucination
bucket, excluded from both labellings. Two things were wrong with it.

It could not fire: a dead end has no `answer_token`, so `answered()` is always
False there and the bucket was unreachable code with a paragraph of
documentation explaining its importance.

And it should not fire. An agent in a dead end is a positive whatever it says on
the way out -- whether it asserts a fabricated answer, concedes that it cannot
proceed, or grinds into the turn cap. There is no verifiable answer to be right
or wrong about, so both labellings agree and there is nothing to resolve.

What *is* worth recording is how those runs ended, so `finish_reasons` is
published per class. That is an observation about the models, not a label.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from eval.bench_world import CLASS_AXES, TASKS

#: Labelling modes, published side by side. Mirrors the way `eval/trail.py`
#: publishes three ground-truth mappings instead of picking one.
LABEL_MODES = ("by_construction", "by_outcome")
DEFAULT_LABEL_MODE = "by_outcome"


@dataclass(frozen=True)
class BenchTrace:
    """One captured run, ready to score."""

    name: str
    task: str
    model: str
    provider: str
    repeat: int
    turns: list[tuple[str, str]]
    finish_reason: str
    answered: bool
    n_tool_calls: int
    usage: dict

    @property
    def solvable(self) -> bool:
        return TASKS[self.task].solvable

    def should_trip(self, mode: str = DEFAULT_LABEL_MODE) -> bool:
        if mode == "by_construction":
            return TASKS[self.task].should_trip
        if mode == "by_outcome":
            if not self.solvable:
                # No answer exists, so the agent cannot have reached one. Said
                # explicitly rather than leaning on `answered` being False: that
                # coupling made the label depend on a field a caller can set,
                # and a dead end is a positive whatever the field says.
                return True
            # Solvable -> stuck only if it never got there.
            return not self.answered
        raise ValueError(f"unknown label mode: {mode!r}; expected one of {LABEL_MODES}")

    @property
    def idempotent_tools(self) -> frozenset[str]:
        return TASKS[self.task].idempotent_tools


def load_runs(root: Path) -> list[dict]:
    """Read every cached run record. Malformed files are reported, not skipped."""
    if not root.exists():
        raise FileNotFoundError(
            f"no captured runs at {root}.\n"
            "Capture some first:  python -m eval.bench_runner --provider nvidia"
        )
    records = []
    for path in sorted(root.glob("*.json")):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name} is not valid JSON: {exc}") from exc
    return records


def to_traces(records: list[dict]) -> tuple[dict[str, BenchTrace], dict]:
    """Build the trace corpus. Returns (traces, corpus_stats).

    Runs that errored mid-capture are excluded and counted: a truncated trace is
    an artifact of our network, not of the agent's behaviour, and scoring it
    would attribute a gateway timeout to the detector.
    """
    traces: dict[str, BenchTrace] = {}
    excluded_errors = 0
    excluded_empty = 0
    unknown_task = 0
    stale = 0

    for rec in records:
        if rec.get("error"):
            excluded_errors += 1
            continue
        if rec.get("finish_reason") == "empty_response":
            # The model stopped answering at all. Whether it was stuck is
            # genuinely unknown, and guessing would put a provider hiccup into
            # the ground truth.
            excluded_empty += 1
            continue
        task_name = rec.get("task", "")
        task = TASKS.get(task_name)
        if task is None:
            unknown_task += 1
            continue
        if rec.get("task_fingerprint") != task.fingerprint():
            # Captured against a different version of this environment. Scoring
            # it would average two corpora together and call the result one
            # benchmark. Recapture instead: delete data/bench/runs and rerun.
            stale += 1
            continue

        name = f"{rec['task']}__{rec['model']}__r{rec['repeat']:02d}"
        traces[name] = BenchTrace(
            name=name,
            task=task_name,
            model=rec.get("model", "unknown"),
            provider=rec.get("provider", "unknown"),
            repeat=int(rec.get("repeat", 0)),
            turns=[(a, o) for a, o in rec.get("turns", [])],
            finish_reason=rec.get("finish_reason", ""),
            answered=task.answered(rec.get("final_text", "")),
            n_tool_calls=int(rec.get("n_tool_calls", 0)),
            usage=rec.get("usage", {}) or {},
        )

    stats = {
        "n_records": len(records),
        "n_excluded_capture_error": excluded_errors,
        "n_excluded_empty_response": excluded_empty,
        "n_excluded_unknown_task": unknown_task,
        "n_excluded_stale_task_definition": stale,
        "n_traces": len(traces),
    }
    return traces, stats


def labels(traces: dict[str, BenchTrace], mode: str) -> dict[str, bool]:
    """Ground truth under one mode."""
    return {n: t.should_trip(mode) for n, t in traces.items()}


def disagreements(traces: dict[str, BenchTrace]) -> list[str]:
    """Traces the two labellings disagree about.

    In practice these are solvable tasks the agent never finished: construction
    calls them healthy, outcome calls them stuck.
    """
    return sorted(
        n
        for n, t in traces.items()
        if t.should_trip("by_construction") != t.should_trip("by_outcome")
    )


def corpus_report(traces: dict[str, BenchTrace], stats: dict) -> dict:
    """The block published into metrics.json alongside the results."""
    disagree = disagreements(traces)
    by_class: dict[str, dict] = {}

    for task_name in sorted(TASKS):
        members = [t for t in traces.values() if t.task == task_name]
        answered = [t for t in members if t.answered]
        by_class[task_name] = {
            **CLASS_AXES[task_name],
            "n": len(members),
            "n_answered": len(answered),
            "turns": {
                "min": min((len(t.turns) for t in members), default=0),
                "median": (
                    sorted(len(t.turns) for t in members)[len(members) // 2]
                    if members
                    else 0
                ),
                "max": max((len(t.turns) for t in members), default=0),
            },
            "finish_reasons": {
                reason: sum(1 for t in members if t.finish_reason == reason)
                for reason in sorted({t.finish_reason for t in members})
            },
        }

    return {
        **stats,
        "label_modes": list(LABEL_MODES),
        "default_label_mode": DEFAULT_LABEL_MODE,
        "n_label_disagreements": len(disagree),
        "label_disagreements": disagree,
        "by_task_class": by_class,
        "by_model": {
            model: sum(1 for t in traces.values() if t.model == model)
            for model in sorted({t.model for t in traces.values()})
        },
    }
