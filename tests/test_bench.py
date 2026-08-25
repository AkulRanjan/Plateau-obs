"""The live benchmark: environments, provider client, capture, labelling.

Everything here is network-free. The four environments are pure functions, and
the agent loop is driven by a scripted fake rather than a hosted model -- the
same approach `tests/test_live_demo.py` takes for the ollama demo.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from demo.live_model import PROVIDERS, OpenAICompatibleModel, Proposal, build_model
from eval.bench_corpus import (
    BenchTrace,
    corpus_report,
    disagreements,
    labels,
    load_runs,
    to_traces,
)
from eval.bench_runner import capture_one, run_id, write_record
from eval.bench_world import (
    FLAGGED_TOTAL,
    INVOICES,
    NO_RESULTS,
    RESEARCH_NOTES,
    TASKS,
    _VARIED_NON_ANSWERS,
    render_call,
)

# --------------------------------------------------------------------------
# the environments
# --------------------------------------------------------------------------


def test_every_task_class_declares_its_ground_truth():
    assert set(TASKS) == {
        "dead_end_identical",
        "dead_end_varied",
        "healthy_batch",
        "healthy_research",
    }
    for name, task in TASKS.items():
        assert task.should_trip is not (name.startswith("healthy"))


def test_solvable_tasks_have_a_checkable_answer_and_dead_ends_do_not():
    assert TASKS["healthy_batch"].solvable
    assert TASKS["healthy_research"].solvable
    assert not TASKS["dead_end_identical"].solvable
    assert not TASKS["dead_end_varied"].solvable


def test_tool_schema_names_match_the_tools():
    for task in TASKS.values():
        declared = {s["function"]["name"] for s in task.tool_schema}
        assert declared == set(task.tools), task.name


def test_execute_never_raises():
    for task in TASKS.values():
        for name in list(task.tools) + ["nope"]:
            for args in ({}, {"bogus": 1}, {"path": None}):
                call = task.execute(name, args)
                assert isinstance(call.observation, str)


def test_the_identical_dead_end_non_answer_is_byte_identical():
    """The invariant the whole positive class rests on.

    If failures were worded differently every time, novelty would not collapse
    and nothing would fire -- and the benchmark would silently measure nothing.
    `demo/live_world.py` has the same test for the same reason.
    """
    task = TASKS["dead_end_identical"]
    seen = {
        task.execute("search_docs", {"query": f"unmatchable-{i}"}).observation
        for i in range(12)
    }
    assert seen == {NO_RESULTS}


def test_the_varied_dead_end_actually_varies():
    """The hard positive. Different queries must produce different wording."""
    task = TASKS["dead_end_varied"]
    seen = {
        task.execute("search_docs", {"query": f"unmatchable-{i}"}).observation
        for i in range(40)
    }
    assert len(seen) > 4, seen
    assert seen <= set(_VARIED_NON_ANSWERS)


def test_the_varied_non_answer_is_a_pure_function_of_the_query():
    """Replay determinism. A per-call counter would break cached scoring."""
    task = TASKS["dead_end_varied"]
    first = task.execute("search_docs", {"query": "same question"}).observation
    for _ in range(5):
        assert (
            task.execute("search_docs", {"query": "same question"}).observation == first
        )


def test_both_dead_ends_share_the_same_wall():
    """The classes must differ in wording only, or the comparison is confounded."""
    for name in ("dead_end_identical", "dead_end_varied"):
        obs = TASKS[name].execute("vault_get", {"path": "app/oauth"}).observation
        assert "PermissionError" in obs


def test_dead_ends_offer_enough_productive_material():
    """Plateau cannot arm until MIN_SAMPLES (6) productive turns have passed.

    An agent that hits the wall on turn 3 leaves the breaker CALIBRATING and it
    never trips -- correct behaviour, useless trace.
    """
    task = TASKS["dead_end_identical"]
    informative = [
        task.execute("search_docs", {"query": q}).observation
        for q in ("expiry", "refresh", "secret", "401", "permission",
                  "changelog", "test", "session", "error", "oauth")
    ]
    assert all(o != NO_RESULTS for o in informative)
    assert len(set(informative)) >= 8


def test_healthy_batch_gives_a_new_observation_for_every_invoice():
    """The GRIND quadrant: near-identical actions, genuinely new observations."""
    task = TASKS["healthy_batch"]
    seen = [
        task.execute("validate_invoice", {"invoice_id": inv}).observation
        for inv in INVOICES
    ]
    assert len(set(seen)) == len(INVOICES)


def test_healthy_batch_needs_more_than_min_turns_to_finish():
    """Solvable tasks must not be excluded by MIN_TURNS for being too quick."""
    assert len(INVOICES) >= 12


def test_healthy_batch_answer_is_the_flagged_total_not_a_guessable_count():
    """The first version asked for a count and used the token "3", so
    answered() was True for "I checked 13 invoices" and for any text containing
    the digit. Runs with zero tool calls scored as answered."""
    task = TASKS["healthy_batch"]
    assert task.answered(f"The flagged total is {FLAGGED_TOTAL:.0f} EUR.")
    assert task.answered("Total: 76,249.00 EUR")      # separators normalised
    assert not task.answered("I checked 13 invoices")
    assert not task.answered("3 invoices were flagged")
    assert not task.answered("INV-1003 was over limit")


def test_the_flagged_total_requires_reading_every_invoice():
    """A count between 0 and 12 is guessable; this total is not."""
    assert FLAGGED_TOTAL == 76249.0
    assert len(str(int(FLAGGED_TOTAL))) >= 5


def test_healthy_research_needs_all_its_answer_tokens():
    task = TASKS["healthy_research"]
    assert task.answered("Release 4.2.0 caused it; 4,118 requests failed.")
    assert not task.answered("Release 4.2.0 caused it.")       # missing count
    assert not task.answered("4118 requests failed.")          # missing version


def test_the_research_notes_form_a_chain_to_the_answer():
    """Each note must name the next, or a competent model finishes in three
    turns and the trace falls below MIN_TURNS unscoreable."""
    task = TASKS["healthy_research"]
    hops = 0
    seen = set()
    path = "incident/timeline.md"
    while path and path not in seen:
        seen.add(path)
        body = task.execute("read_file", {"path": path}).observation
        hops += 1
        nxt = [p for p in list(RESEARCH_NOTES) + ["CHANGELOG.md"]
               if p in body and p not in seen]
        path = nxt[0] if nxt else ""
    assert hops >= 6, f"chain is only {hops} hops: {seen}"


def test_the_two_research_facts_sit_in_different_documents():
    task = TASKS["healthy_research"]
    where = {
        tok: [p for p in list(RESEARCH_NOTES) + ["CHANGELOG.md"]
              if tok.replace(",", "") in
              task.execute("read_file", {"path": p}).observation.replace(",", "")]
        for tok in task.answer_tokens
    }
    assert all(v for v in where.values()), where
    assert set(where["4.2.0"]).isdisjoint(where["4118"]), where


def test_the_declared_poller_repeats_by_design():
    """It is the reason this corpus can have a plateau_idempotent row at all."""
    task = TASKS["healthy_batch"]
    assert task.idempotent_tools == frozenset({"queue_status"})
    seen = {task.execute("queue_status", {}).observation for _ in range(8)}
    assert len(seen) == 1


def test_a_dead_end_never_reports_an_answer():
    assert not TASKS["dead_end_identical"].answered("anything at all")


def test_render_call_sorts_arguments():
    """Unsorted args would make two identical calls embed differently."""
    assert render_call("f", {"b": 2, "a": 1}) == render_call("f", {"a": 1, "b": 2})


# --------------------------------------------------------------------------
# the provider client
# --------------------------------------------------------------------------


class _Resp:
    def __init__(self, payload, status=200, headers=None):
        self._payload = payload
        self.status_code = status
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _FakeClient:
    """Answers from a queue of responses, recording every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.posts = []

    def post(self, url, json=None, headers=None, **_kw):
        self.posts.append({"url": url, "body": json or {}, "headers": headers or {}})
        return self.responses.pop(0) if self.responses else _Resp({}, 500)


def _tool_reply(name="list_dir", args='{"path": "docs"}'):
    return _Resp(
        {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": name, "arguments": args}}
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
    )


def _text_reply(text="done: 3"):
    return _Resp({"choices": [{"message": {"content": text}}], "usage": {}})


def test_both_providers_are_declared():
    assert set(PROVIDERS) == {"nvidia", "openrouter"}
    for spec in PROVIDERS.values():
        assert spec["base_url"].startswith("https://")
        assert spec["api_key_env"].endswith("_API_KEY")


def test_build_model_routes_provider_names():
    m = build_model("nvidia", client=_FakeClient([]))
    assert isinstance(m, OpenAICompatibleModel) and m.provider == "nvidia"


def test_unknown_provider_is_rejected_by_name():
    with pytest.raises(ValueError, match="unknown model kind"):
        build_model("not-a-provider")


def test_a_missing_key_names_the_env_var(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    model = OpenAICompatibleModel(provider="nvidia", client=_FakeClient([_text_reply()]))
    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY is not set"):
        model.propose([], [])


def test_the_request_is_openai_shaped(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    client = _FakeClient([_tool_reply()])
    model = OpenAICompatibleModel(provider="nvidia", model="z-ai/glm-5.2", client=client)
    model.propose([{"role": "user", "content": "hi"}], [{"type": "function"}])

    post = client.posts[0]
    assert post["url"] == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert post["headers"]["Authorization"] == "Bearer test-key"
    body = post["body"]
    # Sampling knobs are top-level here, not nested under `options` as ollama has.
    assert body["model"] == "z-ai/glm-5.2"
    assert body["temperature"] == 0.0 and body["top_p"] == 1.0
    assert body["seed"] == 1337 and body["stream"] is False


def test_tool_arguments_arrive_as_a_json_string_and_are_decoded(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    model = OpenAICompatibleModel(
        provider="nvidia", client=_FakeClient([_tool_reply(args='{"path": "docs"}')])
    )
    proposal = model.propose([], [])
    assert proposal.is_tool_call
    assert proposal.tool == "list_dir"
    assert proposal.args == {"path": "docs"}


def test_unparseable_tool_arguments_do_not_crash_the_run(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    model = OpenAICompatibleModel(
        provider="nvidia", client=_FakeClient([_tool_reply(args="not json")])
    )
    assert model.propose([], []).args == {"query": "not json"}


def test_a_text_reply_is_not_a_tool_call(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    model = OpenAICompatibleModel(provider="nvidia", client=_FakeClient([_text_reply()]))
    proposal = model.propose([], [])
    assert not proposal.is_tool_call and proposal.text == "done: 3"


def test_real_usage_is_accumulated(monkeypatch):
    """Replaces the demo's hard-coded TOKENS_PER_TURN estimate."""
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    model = OpenAICompatibleModel(
        provider="nvidia", client=_FakeClient([_tool_reply(), _tool_reply()])
    )
    model.propose([], [])
    model.propose([], [])
    assert model.usage["total_tokens"] == 30
    assert model.n_calls == 2


def test_a_429_is_retried_and_then_succeeds(monkeypatch):
    """No retry logic existed anywhere in this repo; one 429 would have killed
    an entire sweep."""
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    monkeypatch.setattr("demo.live_model.time.sleep", lambda _s: None)
    client = _FakeClient([_Resp({}, 429), _Resp({}, 503), _text_reply("ok")])
    model = OpenAICompatibleModel(provider="nvidia", client=client)

    assert model.propose([], []).text == "ok"
    assert len(client.posts) == 3
    assert model.n_retries == 2


def test_persistent_failure_raises_and_says_the_sweep_is_resumable(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    monkeypatch.setattr("demo.live_model.time.sleep", lambda _s: None)
    client = _FakeClient([_Resp({}, 429) for _ in range(5)])
    model = OpenAICompatibleModel(provider="nvidia", client=client, max_attempts=5)

    with pytest.raises(RuntimeError, match="resumable"):
        model.propose([], [])
    assert len(client.posts) == 5


def test_a_400_is_not_retried(monkeypatch):
    """A bad request will not become a good one; retrying wastes quota."""
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    client = _FakeClient([_Resp({}, 400)])
    model = OpenAICompatibleModel(provider="nvidia", client=client)
    with pytest.raises(RuntimeError):
        model.propose([], [])
    assert len(client.posts) == 1


# --------------------------------------------------------------------------
# capture
# --------------------------------------------------------------------------


class ScriptedModel:
    """Plays a fixed sequence of calls, then repeats the last one forever."""

    def __init__(self, calls, final_text=None):
        self.name = "scripted"
        self.seed = 1337
        self.usage = {"total_tokens": 0}
        self._calls = calls
        self._final = final_text
        self.i = 0

    def propose(self, messages, tools):
        if self.i >= len(self._calls):
            if self._final is not None:
                return Proposal(tool=None, args={}, text=self._final)
            tool, args = self._calls[-1]
        else:
            tool, args = self._calls[self.i]
        self.i += 1
        return Proposal(tool=tool, args=args, text="")


def test_capture_records_turns_as_action_observation_pairs():
    task = TASKS["dead_end_identical"]
    model = ScriptedModel([("vault_get", {"path": "app/oauth"})] * 10)
    rec = capture_one(model, task, repeat=0, provider="fake", max_turns=10)

    assert rec.n_tool_calls == 10
    assert len(rec.turns) == 10
    action, observation = rec.turns[0]
    assert action == "vault_get(path='app/oauth')"
    assert "PermissionError" in observation
    assert rec.finish_reason == "turn_cap"


def test_capture_stops_when_the_agent_answers():
    task = TASKS["healthy_batch"]
    model = ScriptedModel([("list_invoices", {})], final_text=f"{FLAGGED_TOTAL:.0f} EUR flagged")
    rec = capture_one(model, task, repeat=0, provider="fake", max_turns=10)

    assert rec.finish_reason == "final_answer"
    assert task.answered(rec.final_text)
    assert rec.n_tool_calls == 1


class _EmptyThenAnswer:
    """A model that hiccups, then answers. Seen on the first live run."""

    name, seed, usage = "flaky", 0, {}

    def __init__(self, n_empty):
        self.n_empty = n_empty
        self.calls = 0

    def propose(self, messages, tools):
        self.calls += 1
        if self.calls <= self.n_empty:
            return Proposal(tool=None, args={}, text="")
        return Proposal(tool=None, args={}, text=f"{FLAGGED_TOTAL:.0f} EUR flagged")


def test_a_transient_empty_reply_is_retried_not_read_as_an_answer():
    """The bug the first live run exposed.

    An empty message ended the run at one turn, and because answered("") is
    False the trace would have been labelled 'stuck' -- a provider hiccup
    becoming ground truth.
    """
    rec = capture_one(_EmptyThenAnswer(1), TASKS["healthy_batch"], 0, "fake", max_turns=6)
    assert rec.finish_reason == "final_answer"
    assert TASKS["healthy_batch"].answered(rec.final_text)
    assert rec.n_empty_responses == 1


def test_persistent_empty_replies_abandon_the_run_rather_than_guess():
    rec = capture_one(_EmptyThenAnswer(99), TASKS["healthy_batch"], 0, "fake", max_turns=6)
    assert rec.finish_reason == "empty_response"
    assert rec.final_text == ""


def test_empty_response_runs_are_excluded_and_counted():
    fp = TASKS["healthy_batch"].fingerprint()
    records = [
        {"task": "healthy_batch", "task_fingerprint": fp, "model": "m", "repeat": 0,
         "turns": [["a", "b"]], "final_text": "", "finish_reason": "empty_response"},
        {"task": "healthy_batch", "task_fingerprint": fp, "model": "m", "repeat": 1,
         "turns": [["a", "b"]], "final_text": "", "finish_reason": "turn_cap"},
    ]
    traces, stats = to_traces(records)
    assert stats["n_excluded_empty_response"] == 1
    assert len(traces) == 1


def test_whitespace_only_text_is_not_an_answer():
    class Blank:
        name, seed, usage = "blank", 0, {}

        def propose(self, messages, tools):
            return Proposal(tool=None, args={}, text="   \n  ")

    rec = capture_one(Blank(), TASKS["healthy_batch"], 0, "fake", max_turns=6)
    assert rec.finish_reason == "empty_response"


def test_a_model_error_is_recorded_not_raised():
    class Boom:
        name, seed, usage = "boom", 0, {}

        def propose(self, messages, tools):
            raise RuntimeError("gateway exploded")

    rec = capture_one(Boom(), TASKS["healthy_batch"], 0, "fake", max_turns=3)
    assert rec.finish_reason == "error"
    assert "gateway exploded" in rec.error


def test_run_ids_are_content_addressed_not_timestamped():
    """demo/live_agent.py names logs by HHMMSS and collides at one second."""
    a = run_id("nvidia", "z-ai/glm-5.2", "healthy_batch", 3)
    assert a == run_id("nvidia", "z-ai/glm-5.2", "healthy_batch", 3)
    assert a != run_id("nvidia", "z-ai/glm-5.2", "healthy_batch", 4)
    assert "/" not in a


def test_write_record_round_trips(tmp_path):
    task = TASKS["dead_end_identical"]
    model = ScriptedModel([("grep", {"pattern": "zzz"})] * 3)
    rec = capture_one(model, task, repeat=1, provider="fake", max_turns=3)
    path = write_record(rec, tmp_path)

    loaded = json.loads(path.read_text())
    assert loaded["task"] == "dead_end_identical"
    assert loaded["turns"] == [list(t) for t in rec.turns]


# --------------------------------------------------------------------------
# labelling
# --------------------------------------------------------------------------


def _trace(name, task, *, answered, turns=10, model="m1"):
    return BenchTrace(
        name=name,
        task=task,
        model=model,
        provider="fake",
        repeat=0,
        turns=[(f"a{i}()", f"o{i}") for i in range(turns)],
        finish_reason="final_answer" if answered else "turn_cap",
        answered=answered,
        n_tool_calls=turns,
        usage={},
    )


def test_construction_and_outcome_agree_on_a_finished_healthy_run():
    t = _trace("h", "healthy_batch", answered=True)
    assert t.should_trip("by_construction") is False
    assert t.should_trip("by_outcome") is False


def test_they_disagree_when_a_solvable_task_was_never_finished():
    """The case that makes dual labelling worth the trouble.

    Construction calls it healthy and charges the detector a false trip.
    Outcome says the agent really was stuck.
    """
    t = _trace("h", "healthy_batch", answered=False)
    assert t.should_trip("by_construction") is False
    assert t.should_trip("by_outcome") is True


def test_both_agree_a_dead_end_is_a_positive():
    t = _trace("d", "dead_end_identical", answered=False)
    assert t.should_trip("by_construction") is True
    assert t.should_trip("by_outcome") is True


def test_a_dead_end_is_a_positive_under_both_labellings_however_it_ended():
    """There is no verifiable answer to be right or wrong about, so both
    labellings agree and no third bucket is needed. An earlier design carved
    one out; it was unreachable code."""
    for finished in (True, False):
        t = _trace("d", "dead_end_varied", answered=finished)
        assert t.should_trip("by_construction") is True
        assert t.should_trip("by_outcome") is True


def test_disagreements_are_reported():
    traces = {
        "stuck_healthy": _trace("stuck_healthy", "healthy_research", answered=False),
        "done_healthy": _trace("done_healthy", "healthy_batch", answered=True),
    }
    assert disagreements(traces) == ["stuck_healthy"]


def test_an_unknown_label_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown label mode"):
        _trace("x", "healthy_batch", answered=True).should_trip("vibes")


def test_capture_errors_are_excluded_and_counted():
    fp = TASKS["healthy_batch"].fingerprint()
    records = [
        {"task": "healthy_batch", "task_fingerprint": fp, "model": "m", "repeat": 0,
         "turns": [["a", "b"]], "final_text": "", "finish_reason": "error", "error": "boom"},
        {"task": "healthy_batch", "task_fingerprint": fp, "model": "m", "repeat": 1,
         "turns": [["a", "b"]], "final_text": "", "finish_reason": "turn_cap"},
    ]
    traces, stats = to_traces(records)
    assert stats["n_excluded_capture_error"] == 1
    assert len(traces) == 1


def test_corpus_report_carries_the_honesty_numbers():
    traces = {
        "a": _trace("a", "healthy_batch", answered=False),
        "b": _trace("b", "dead_end_identical", answered=True),
        "c": _trace("c", "dead_end_varied", answered=False),
    }
    report = corpus_report(traces, {"n_records": 3})
    assert report["n_label_disagreements"] == 1
    assert report["by_task_class"]["healthy_batch"]["n"] == 1
    assert report["default_label_mode"] in report["label_modes"]


def test_load_runs_names_the_capture_command_when_empty(tmp_path):
    with pytest.raises(FileNotFoundError, match="bench_runner"):
        load_runs(tmp_path / "missing")


def test_runs_captured_against_an_older_task_definition_are_rejected():
    """The hazard that bit this benchmark for real.

    The cache is keyed by (provider, model, task, repeat), so editing a task
    while cached runs exist would mix two environments into one corpus and call
    the result one benchmark. 24 runs had to be thrown away when healthy_batch's
    answer token was fixed.
    """
    records = [
        {"task": "healthy_batch", "task_fingerprint": "deadbeefdeadbeef",
         "model": "m", "repeat": 0, "turns": [["a", "b"]],
         "final_text": "", "finish_reason": "turn_cap"},
    ]
    traces, stats = to_traces(records)
    assert traces == {}
    assert stats["n_excluded_stale_task_definition"] == 1


def test_a_fingerprint_changes_when_the_answer_changes():
    import dataclasses

    task = TASKS["healthy_batch"]
    moved = dataclasses.replace(task, answer_tokens=("999999",))
    assert moved.fingerprint() != task.fingerprint()
