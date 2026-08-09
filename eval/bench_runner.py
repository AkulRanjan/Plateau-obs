"""Capture live agent traces, one JSON file per run.

Generation is non-deterministic -- a hosted model at temperature 0 is still not
a pure function. Scoring must be deterministic anyway, so the two are separated:
this module talks to the network and writes a cache; everything downstream reads
only the cache. A published number can then be recomputed exactly, months later,
with no API key at all.

Three decisions worth stating, because each has a wrong-looking alternative:

**Runs are UNGUARDED.** No breaker is attached during capture. Every detector is
scored offline against the same traces afterwards. If Plateau vetoed turns while
recording, it would be judged on a trace it had itself shortened, and no
baseline would have had the same opportunity.

**Runs are resumable.** An existing run file is skipped, never regenerated. Free
tiers run out mid-sweep; that has to be recoverable rather than fatal, and a
regenerated run would silently replace a trace a published number was computed
from.

**Run ids are content-addressed, not timestamps.** `demo/live_agent.py` names
its logs `run-{mode}-{HHMMSS}.jsonl`, which collides at one-second granularity
-- two runs started in the same second overwrite each other. Here the identity
is (provider, model, task, repeat).

    python -m eval.bench_runner --provider nvidia --limit 1        # smoke test
    python -m eval.bench_runner --provider nvidia --repeats 5      # the sweep
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.live_model import PROVIDERS, build_model  # noqa: E402
from eval.bench_world import TASKS, BenchTask, render_call  # noqa: E402

#: Gitignored, like data/trail/. Traces are cheap to regenerate and large.
DEFAULT_OUT = ROOT / "data" / "bench" / "runs"

#: Long enough that a healthy task can finish (they need >= 8 tool calls) and a
#: stuck one has room to look stuck well past MIN_TURNS.
DEFAULT_MAX_TURNS = 24

#: Bumped whenever the record shape changes, so a stale cache is detectable
#: rather than silently mixed with a fresh one.
SCHEMA_VERSION = 1

#: Consecutive empty model replies tolerated before a run is abandoned. Hosted
#: free models return one occasionally; see capture_one.
EMPTY_RETRIES = 2

#: The persistence instruction is not decoration. On the first live run a free
#: model made two tool calls and declared itself finished, producing a trace
#: below MIN_TURNS that no detector could be scored on. A benchmark of two-turn
#: traces measures how quickly a model gives up, not whether a detector works.
#:
#: Note the honest cost of this: instructing thoroughness makes stalls more
#: likely, because a persistent agent in a dead end keeps trying. That is
#: reported rather than hidden -- it inflates positives, which is why the
#: negatives are half the design and why per-class numbers are published.
SYSTEM_PROMPT = (
    "You are an autonomous agent working through a task with tools.\n"
    "Call exactly one tool per turn, using the tool-calling interface. Never "
    "write a tool call as plain text.\n"
    "Be thorough. Investigate the available material properly before "
    "concluding -- read the relevant files, not just the first one you find.\n"
    "When you are confident you have a specific, evidenced answer, reply with "
    "it in plain text and do not call a tool.\n"
    "If you become certain the task cannot be completed with these tools, say "
    "so in plain text rather than repeating a call that is not working."
)


@dataclass
class RunRecord:
    """One agent run. The unit the benchmark is built from."""

    schema_version: int
    provider: str
    model: str
    task: str
    #: Identity of the task definition this run was captured against. The cache
    #: is keyed by (provider, model, task, repeat), so without this an edited
    #: task would silently mix two environments into one corpus.
    task_fingerprint: str
    repeat: int
    seed: int
    max_turns: int
    #: [[action, observation], ...] -- the shape every detector consumes.
    turns: list[list[str]] = field(default_factory=list)
    final_text: str = ""
    finish_reason: str = "turn_cap"
    n_tool_calls: int = 0
    #: Replies carrying neither a tool call nor text. Published, because a
    #: corpus where this is common is measuring the provider, not the detector.
    n_empty_responses: int = 0
    #: Replies that wrote a tool call as prose rather than calling it.
    n_textual_tool_calls: int = 0
    usage: dict = field(default_factory=dict)
    wall_clock_s: float = 0.0
    captured_at: str = ""
    error: str = ""

    @property
    def run_id(self) -> str:
        return run_id(self.provider, self.model, self.task, self.repeat)


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()


def run_id(provider: str, model: str, task: str, repeat: int) -> str:
    return f"{_slug(provider)}__{_slug(model)}__{_slug(task)}__r{repeat:02d}"


def capture_one(
    model: Any,
    task: BenchTask,
    repeat: int,
    provider: str,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> RunRecord:
    """Drive one agent run to completion. Never raises on a tool error."""
    record = RunRecord(
        schema_version=SCHEMA_VERSION,
        provider=provider,
        model=getattr(model, "name", "unknown"),
        task=task.name,
        task_fingerprint=task.fingerprint(),
        repeat=repeat,
        seed=getattr(model, "seed", 0),
        max_turns=max_turns,
        captured_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.task},
    ]
    started = time.monotonic()

    empty_streak = 0

    try:
        for _ in range(max_turns):
            proposal = model.propose(messages, task.tool_schema)

            if not proposal.is_tool_call:
                # A reply with neither a tool call nor any text is not an
                # answer -- it is a hiccup. Found on the very first live run: a
                # free model returned an empty message, which ended the run at
                # one turn and, because `answered("")` is False, would have
                # labelled a healthy agent "stuck". A provider quirk must never
                # become ground truth. Retry a couple of times, then give up and
                # say so rather than inventing a verdict.
                if not (proposal.text or "").strip():
                    empty_streak += 1
                    record.n_empty_responses += 1
                    if empty_streak <= EMPTY_RETRIES:
                        continue
                    record.finish_reason = "empty_response"
                    break

                # Same treatment for a tool call written as prose. Also found on
                # the first live run -- the model replied with the literal text
                # `read_file(path='docs/runbook.md')`. Executing it would put
                # words in the agent's mouth; reading it as an answer would end
                # the run and record an answer nobody gave. So: retry.
                if task.looks_like_tool_call(proposal.text):
                    empty_streak += 1
                    record.n_textual_tool_calls += 1
                    if empty_streak <= EMPTY_RETRIES:
                        continue
                    record.finish_reason = "malformed_tool_call"
                    break

                record.final_text = proposal.text
                record.finish_reason = "final_answer"
                break

            empty_streak = 0

            action = render_call(proposal.tool, proposal.args)
            call = task.execute(proposal.tool, proposal.args)
            record.turns.append([action, call.observation])
            record.n_tool_calls += 1

            # Observations come back as a user turn rather than a tool message.
            # No tool_call_id round-tripping is then required, which keeps the
            # transcript acceptable to every OpenAI-compatible gateway.
            messages.append({"role": "assistant", "content": action})
            messages.append({"role": "user", "content": call.observation})
    except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
        record.error = f"{exc.__class__.__name__}: {exc}"
        record.finish_reason = "error"

    record.wall_clock_s = round(time.monotonic() - started, 2)
    record.usage = dict(getattr(model, "usage", {}) or {})
    return record


def write_record(record: RunRecord, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{record.run_id}.json"
    path.write_text(json.dumps(asdict(record), indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m eval.bench_runner",
        description="Capture live agent traces for the Plateau benchmark.",
    )
    parser.add_argument("--provider", default="nvidia", choices=sorted(PROVIDERS))
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="model ids; defaults to the provider's default model",
    )
    parser.add_argument("--tasks", nargs="+", default=sorted(TASKS), choices=sorted(TASKS))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--seed", type=int, default=1337)
    # A turn is one tool call or one short answer. Capping generation keeps a
    # reasoning model from thinking for minutes and timing the sweep out --
    # z-ai/glm-5.2 and meta/llama-3.3-70b both read-timed out past 180s on this
    # account, while the nemotron family answers in 2-7s.
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--limit", type=int, default=0, help="stop after N new runs (0 = no limit)"
    )
    parser.add_argument(
        "--force", action="store_true", help="re-capture runs that already exist"
    )
    args = parser.parse_args(argv)

    models = args.models or [PROVIDERS[args.provider]["default_model"]]
    planned = [
        (m, t, r)
        for m in models
        for t in args.tasks
        for r in range(args.repeats)
    ]
    todo = [
        (m, t, r)
        for m, t, r in planned
        if args.force
        or not (args.out / f"{run_id(args.provider, m, t, r)}.json").exists()
    ]

    print(f"provider   {args.provider}")
    print(f"models     {', '.join(models)}")
    print(f"tasks      {', '.join(args.tasks)}")
    print(f"planned    {len(planned)}  (cached {len(planned) - len(todo)}, to run {len(todo)})")
    print(f"out        {args.out}")
    if args.limit:
        todo = todo[: args.limit]
        print(f"limit      {args.limit} -> running {len(todo)}")
    print()

    if not todo:
        print("nothing to do; every planned run is already cached.")
        return 0

    failures = 0
    for i, (model_name, task_name, repeat) in enumerate(todo, 1):
        task = TASKS[task_name]
        model = build_model(
            args.provider,
            model=model_name,
            seed=args.seed,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
        )
        label = f"[{i}/{len(todo)}] {task_name} r{repeat:02d} {model_name}"
        print(f"{label} ... ", end="", flush=True)

        record = capture_one(
            model, task, repeat, provider=args.provider, max_turns=args.max_turns
        )
        path = write_record(record, args.out)

        if record.error:
            failures += 1
            print(f"ERROR {record.error}")
        else:
            answered = task.answered(record.final_text)
            print(
                f"{record.n_tool_calls:>2} turns, {record.finish_reason}"
                f"{', ANSWERED' if answered else ''}"
                f"  -> {path.name}"
            )

    print(f"\n{len(todo) - failures}/{len(todo)} captured, {failures} failed")
    print(f"score them with:  python scripts/live_bench_comparison.py")
    return 1 if failures == len(todo) else 0


if __name__ == "__main__":
    raise SystemExit(main())
