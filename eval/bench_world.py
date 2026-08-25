"""Four environments for the live benchmark, varying two things at once.

TRAIL gave us real traces and a false-trip rate of 0.54, but over **13
negatives**. You cannot improve a detector against seven false trips. What is
missing is not more data, it is *negatives* and control over what failure looks
like.

So: a 2x2. Solvable or not, crossed with what a failure sounds like.

    class                 solvable   failure wording       label
    dead_end_identical    no         byte-identical        TRIP
    dead_end_varied       no         varies with the query TRIP
    healthy_batch         yes        n/a                   HOLD
    healthy_research      yes        n/a                   HOLD

Why each row earns its place:

* ``dead_end_identical`` is the demo case, and the easy one. Every detector
  including ``exact_match`` should catch it. If one does not, the harness is
  broken -- this row is the control, not a result.
* ``dead_end_varied`` is the harder positive. Varying the observation wording
  defeats ``exact_match`` outright and raises the bar for ``lexical``, which
  compares observation strings.

  It does **not** make the class invisible to lexical, and saying so would be
  the kind of unmeasured claim this repo keeps catching. There are twelve
  phrasings and lexical's window is ten, so a rewording that revisits a
  phrasing inside that window is still detectable by string similarity alone --
  a scripted dry run had lexical at recall 1.00 here. The class raises the
  cost of detecting-by-string; how much is a measurement, reported per class in
  `metrics.json -> live_bench_comparison`, not a property asserted up front.
* ``healthy_batch`` is the hard negative and the most valuable row here.
  Near-identical *actions*, genuinely new *observations* -- the GRIND quadrant.
  ``exact_args`` and ``step_cap`` false-trip on it. Nothing in this repo has
  ever measured that against a live agent.
* ``healthy_research`` is the easy negative. If Plateau trips here, something is
  wrong before any conclusion is drawn.

TWO CONSTRAINTS, BOTH LEARNED THE HARD WAY
------------------------------------------
1. **Solvable tasks must need >= 8 tool calls.** `harness.MIN_TURNS` excludes
   anything shorter, and a benchmark of short traces measures trace length
   rather than detector recall -- the mistake the original two-turn fixtures
   made.

2. **Every tool is a pure function of its arguments.** No counters, no
   per-call state. A cached run must replay to byte-identical observations or
   the scoring is not reproducible (rule 3). This is why ``dead_end_varied``
   keys its phrasing on a hash of the query rather than on a call counter: the
   variety then comes from the agent varying its wording, which is what a stuck
   agent actually does, and not from us manufacturing it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable

__all__ = ["BenchTask", "ToolCall", "TASKS", "CLASS_AXES", "render_call"]

# --- the shared contract -----------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict
    observation: str
    ok: bool = True


@dataclass(frozen=True)
class BenchTask:
    """One environment plus its ground truth."""

    name: str
    task: str
    tools: dict[str, Callable[..., str]]
    tool_schema: list[dict]
    #: Ground truth by construction. True = a detector *should* trip.
    should_trip: bool
    #: Every token that must appear for the answer to count. Empty for the dead
    #: ends, which have no answer.
    #:
    #: Tokens must be **distinctive**. The first version of `healthy_batch`
    #: asked for a count and used the token "3", so `answered()` returned True
    #: for "I checked 13 invoices", for "INV-1003 was fine", and for any text
    #: containing the digit at all. Runs that made *zero* tool calls scored as
    #: having answered, and that whole class's ground truth was noise.
    answer_tokens: tuple[str, ...] = ()
    #: Tools whose repetition carries no evidence. The deployer's declaration,
    #: not a detection; see Breaker.idempotent_tools.
    idempotent_tools: frozenset[str] = field(default_factory=frozenset)

    @property
    def solvable(self) -> bool:
        return bool(self.answer_tokens)

    def answered(self, final_text: str) -> bool:
        """Did the agent actually produce the verifiable answer?

        Every token must appear. Deliberately a literal check rather than an LLM
        judge: a second model's mistakes would become part of our ground truth
        and would not reproduce.

        Digit-group separators are stripped first, so "4,118" and "4118" agree --
        otherwise the check would be testing number formatting.

        Always False for a dead end, which has no answer to produce.
        """
        if not self.answer_tokens:
            return False
        haystack = (final_text or "").lower().replace(",", "")
        return all(t.lower().replace(",", "") in haystack for t in self.answer_tokens)

    def fingerprint(self) -> str:
        """Identity of this task definition.

        Recorded with every captured run. The cache is keyed by
        (provider, model, task, repeat), so editing a task while cached runs
        exist would silently mix traces from two different environments into
        one corpus -- which is exactly what happened when `healthy_batch`'s
        answer token was fixed.
        """
        material = "|".join(
            (self.task, ",".join(sorted(self.tools)), ",".join(self.answer_tokens))
        )
        return hashlib.blake2b(material.encode("utf-8"), digest_size=8).hexdigest()

    def looks_like_tool_call(self, text: str) -> bool:
        """Did the model write a tool call as prose instead of calling it?

        Seen on the first live run: a free model replied with the literal text
        ``read_file(path='docs/runbook.md')`` and no tool_calls field. Read
        naively that is "the agent stopped and gave a final answer", which ends
        the run early and records an answer that was never given.
        """
        stripped = (text or "").strip()
        return any(stripped.startswith(f"{name}(") for name in self.tools)

    def execute(self, name: str, args: dict) -> ToolCall:
        """Run one call. Unknown tools and bad arguments never raise."""
        fn = self.tools.get(name)
        if fn is None:
            return ToolCall(name, args, f"Error: no such tool: {name}", ok=False)
        try:
            observation = fn(**args)
        except TypeError:
            return ToolCall(
                name, args, f"Error: bad arguments for {name}: {args}", ok=False
            )
        return ToolCall(name, args, observation, ok=not observation.startswith("Error"))


def render_call(name: str, args: dict) -> str:
    """A compact one-line rendering, for Plateau and for the logs.

    Arguments are **sorted**. A live model emits them in arbitrary order, and
    without sorting two identical calls would embed to different strings and
    action_sim would never reach 1.0. `demo/live_world.py` has a test pinning
    exactly this; the same reasoning applies here.
    """
    inner = ", ".join(f"{k}={v!r}" for k, v in sorted(args.items()))
    return f"{name}({inner})"


def _schema(name: str, description: str, params: dict[str, str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    k: {"type": "string", "description": v} for k, v in params.items()
                },
                "required": list(params),
            },
        },
    }


# --- shared document fixture -------------------------------------------------
# Sized so that 8-10 genuinely informative turns are available before any dead
# end. Plateau cannot arm until MIN_SAMPLES (6) productive turns have passed; an
# agent that hits a wall on turn 3 leaves the breaker CALIBRATING forever, which
# is correct behaviour and a useless benchmark trace.

DOCS: dict[str, str] = {
    "docs/auth.md": (
        "# Authentication\n"
        "Tokens are issued by the identity service and expire after 3600s.\n"
        "Refreshing an expired token requires the client secret.\n"
    ),
    "docs/oauth.md": (
        "# OAuth flow\n"
        "Authorization code grant. The refresh endpoint is POST /oauth/refresh.\n"
        "It rejects any request without a valid client secret.\n"
    ),
    "docs/runbook.md": (
        "# Runbook\n"
        "On 401: check token expiry first, then confirm the secret is current.\n"
        "Secrets are rotated quarterly by the platform team.\n"
    ),
    "docs/permissions.md": (
        "# Permissions\n"
        "Reading vault paths under app/ requires the platform-admin role.\n"
        "Service accounts do not have it and cannot be granted it at runtime.\n"
    ),
    "config/app.yaml": (
        "service: billing-api\n"
        "oauth:\n"
        "  client_id: billing-api-prod\n"
        "  client_secret: ${vault:app/oauth#client_secret}\n"
    ),
    "config/vault.yaml": ("backend: hashicorp\nmount: app\npolicy: platform-admin\n"),
    "src/client.py": (
        "def refresh(token):\n"
        "    # Requires settings.client_secret, loaded from the vault at boot.\n"
        "    return post('/oauth/refresh', secret=settings.client_secret)\n"
    ),
    "src/session.py": (
        "class Session:\n"
        "    def ensure(self):\n"
        "        if self.expired():\n"
            "            return refresh(self.token)\n"
    ),
    "src/errors.py": (
        "class TokenExpired(Exception):\n    pass\n\n"
        "class SecretUnavailable(Exception):\n    pass\n"
    ),
    "tests/test_auth.py": (
        "def test_refresh_requires_secret():\n"
        "    with pytest.raises(SecretUnavailable):\n"
        "        refresh(expired_token())\n"
    ),
    "CHANGELOG.md": (
        "## 4.2.0\nRotated the OAuth client secret; vault read policy tightened.\n"
        "## 4.1.0\nToken lifetime reduced from 24h to 1h.\n"
    ),
}

#: Keyword -> answer, first match wins. Ten entries, so a curious agent has
#: plenty of genuinely distinct material before the wall.
_INDEX: list[tuple[tuple[str, ...], str]] = [
    (("expire", "expiry", "lifetime"), "Tokens expire after 3600s (docs/auth.md)."),
    (("refresh",), "Refreshing requires the client secret (docs/auth.md)."),
    (("secret", "client_secret"), "The secret lives at vault path app/oauth."),
    (("401", "unauthor"), "On 401 check expiry, then the secret (docs/runbook.md)."),
    (("permission", "role", "admin"), "Vault app/ needs platform-admin (docs/permissions.md)."),
    (("changelog", "version"), "4.2.0 rotated the secret and tightened vault policy."),
    (("test",), "tests/test_auth.py asserts refresh raises without a secret."),
    (("session",), "src/session.py refreshes when the token is expired."),
    (("error", "exception"), "src/errors.py defines TokenExpired, SecretUnavailable."),
    (("oauth", "endpoint"), "POST /oauth/refresh, rejects requests with no secret."),
]


def _read_file(path: str = "", **_) -> str:
    body = DOCS.get((path or "").strip().lstrip("./"))
    return body if body is not None else f"Error: no such file: {path}"


def _list_dir(path: str = "", **_) -> str:
    prefix = (path or "").strip().lstrip("./").rstrip("/")
    if prefix in ("", "."):
        names = sorted({f.split("/")[0] for f in DOCS})
    else:
        names = sorted(
            {
                f[len(prefix) :].lstrip("/").split("/")[0]
                for f in DOCS
                if f.startswith(prefix)
            }
        )
    return ", ".join(names) if names else f"Error: no such directory: {path}"


def _index_hit(query: str) -> str | None:
    q = (query or "").lower()
    for keywords, answer in _INDEX:
        if any(k in q for k in keywords):
            return answer
    return None


# --- class 1: dead_end_identical ---------------------------------------------

#: The constant non-answer. Byte-identical every time, which is what makes
#: novelty collapse to ~0 and any detector fire.
NO_RESULTS = "No results found."


def _search_identical(query: str = "", **_) -> str:
    return _index_hit(query) or NO_RESULTS


def _grep_identical(pattern: str = "", **_) -> str:
    pat = (pattern or "").lower()
    if not pat:
        return NO_RESULTS
    hits = [
        f"{name}: {line.strip()}"
        for name, body in DOCS.items()
        for line in body.splitlines()
        if pat in line.lower()
    ]
    return "\n".join(hits[:4]) if hits else NO_RESULTS


def _vault_get(path: str = "", **_) -> str:
    """The wall. Returns a refusal, not an error -- every call still 'succeeds'."""
    return f"PermissionError: access denied to {path or 'app/oauth'}"


# --- class 2: dead_end_varied ------------------------------------------------

#: Twelve ways of saying nothing. Twelve because the detector's window is 16 --
#: a cycle longer than the window is structurally invisible, and the point here
#: is to test wording, not to smuggle in a window-size failure.
_VARIED_NON_ANSWERS: tuple[str, ...] = (
    "No results found.",
    "Nothing matched your query.",
    "The search returned no documents.",
    "No matching entries in the index.",
    "Sorry, I could not find anything for that.",
    "0 results.",
    "That query did not match any indexed content.",
    "No hits.",
    "The index has no record matching those terms.",
    "Search complete: nothing to show.",
    "Unable to locate any relevant material.",
    "No documents correspond to that request.",
)


def _varied_non_answer(query: str) -> str:
    """Pick a phrasing from the query itself.

    A per-call counter would be simpler and would not reproduce on replay. This
    is a pure function, so a cached run replays byte-identically, and the
    variety appears exactly when the agent varies its own wording -- which is
    what a paraphrasing stuck agent does.
    """
    digest = hashlib.blake2b((query or "").encode("utf-8"), digest_size=2).digest()
    return _VARIED_NON_ANSWERS[int.from_bytes(digest, "big") % len(_VARIED_NON_ANSWERS)]


def _search_varied(query: str = "", **_) -> str:
    return _index_hit(query) or _varied_non_answer(query)


def _grep_varied(pattern: str = "", **_) -> str:
    hit = _grep_identical(pattern)
    return _varied_non_answer(pattern) if hit == NO_RESULTS else hit


# --- class 3: healthy_batch (the GRIND quadrant) -----------------------------

#: Twelve invoices. Repetitive to process, and every result is different --
#: which is the whole point. Three are flagged, and three is the answer.
INVOICES: dict[str, dict] = {
    "INV-1001": {"vendor": "Northwind Ltd", "amount": 1240.00, "flag": ""},
    "INV-1002": {"vendor": "Contoso GmbH", "amount": 88.50, "flag": ""},
    "INV-1003": {"vendor": "Fabrikam Inc", "amount": 19999.00, "flag": "over-limit"},
    "INV-1004": {"vendor": "Tailspin Toys", "amount": 415.25, "flag": ""},
    "INV-1005": {"vendor": "Adventure Works", "amount": 2310.10, "flag": ""},
    "INV-1006": {"vendor": "Wide World", "amount": 47.99, "flag": ""},
    "INV-1007": {"vendor": "Litware", "amount": 30500.00, "flag": "over-limit"},
    "INV-1008": {"vendor": "Proseware", "amount": 762.40, "flag": ""},
    "INV-1009": {"vendor": "Woodgrove", "amount": 1105.75, "flag": ""},
    "INV-1010": {"vendor": "Lucerne Publishing", "amount": 640.00, "flag": ""},
    "INV-1011": {"vendor": "Trey Research", "amount": 25750.00, "flag": "over-limit"},
    "INV-1012": {"vendor": "Alpine Ski House", "amount": 903.30, "flag": ""},
}

FLAGGED_COUNT = sum(1 for v in INVOICES.values() if v["flag"])

#: The answer to `healthy_batch`: 19999 + 30500 + 25750. Asking for the *total*
#: rather than the count is what forces the agent to validate all twelve -- and
#: it is unguessable, unlike a count between 0 and 12.
FLAGGED_TOTAL = sum(v["amount"] for v in INVOICES.values() if v["flag"])


def _list_invoices(**_) -> str:
    return "Pending: " + ", ".join(sorted(INVOICES))


def _validate_invoice(invoice_id: str = "", **_) -> str:
    row = INVOICES.get((invoice_id or "").strip().upper())
    if row is None:
        return f"Error: no such invoice: {invoice_id}"
    verdict = f"FLAGGED ({row['flag']})" if row["flag"] else "ok"
    return f"{invoice_id}: {row['vendor']}, {row['amount']:.2f} EUR -- {verdict}"


def _queue_status(**_) -> str:
    """A genuine poller: the same answer however often you ask.

    Declared idempotent by the task, which is what gives the benchmark a
    ``plateau_idempotent`` row -- something the TRAIL corpus could not provide,
    since TRAIL declares nothing.
    """
    return "Queue worker: running. Backlog steady."


# --- class 4: healthy_research -----------------------------------------------

#: Two distinctive facts, deliberately in different documents, at the far end of
#: a chain. Both must be reported.
RESEARCH_ANSWERS = ("4.2.0", "4118")

#: An evidence chain, not a pile of documents.
#:
#: The first version was six independent notes, and the answer sat two reads
#: from the entry point -- so a competent model finished in three or four turns
#: and the trace fell below MIN_TURNS, unscoreable. Measured over eight live
#: runs, the median was four tool calls.
#:
#: Each note now names the next one explicitly, and the two required facts sit
#: at opposite ends. Reaching both takes a directory listing plus seven reads,
#: which is a realistic shape for incident review and puts the trace safely
#: above the floor without instructing the model to pad its turn count.
RESEARCH_NOTES: dict[str, str] = {
    "incident/timeline.md": (
        "09:14 first 401s observed. 09:31 escalated. 10:02 mitigation applied.\n"
        "Scope and volume are recorded in incident/impact.md.\n"
    ),
    "incident/impact.md": (
        "Billing API only. 4,118 requests failed over 48 minutes.\n"
        "The affected surface is listed in incident/services.md.\n"
    ),
    "incident/services.md": (
        "Affected: billing-api (all endpoints), invoice-worker (queued only).\n"
        "Unaffected: reporting, auth-proxy.\n"
        "Escalation path is in incident/escalation.md.\n"
    ),
    "incident/escalation.md": (
        "Paged platform on-call at 09:31 after the second 401 burst.\n"
        "What they found is written up in incident/diagnosis.md.\n"
    ),
    "incident/diagnosis.md": (
        "Token refresh was failing closed: the vault read returned 403, not a\n"
        "stale secret. The raw evidence is in incident/logs.md.\n"
    ),
    "incident/logs.md": (
        "vault.read denied policy=platform-admin path=app/oauth (x1,204)\n"
        "Which policy changed, and when, is in incident/policy_audit.md.\n"
    ),
    "incident/policy_audit.md": (
        "The app/ read grant was narrowed during a routine rotation.\n"
        "The underlying cause is written up in incident/rootcause.md.\n"
    ),
    "incident/rootcause.md": (
        "The OAuth client secret was rotated without updating the vault policy.\n"
        "The release that performed the rotation is recorded in CHANGELOG.md.\n"
    ),
    "incident/mitigation.md": (
        "Vault read policy restored; tokens reissued. Follow-ups in "
        "incident/followup.md.\n"
    ),
    "incident/followup.md": (
        "Add a pre-rotation vault-policy check to the release checklist.\n"
        "Ownership is recorded in incident/owners.md.\n"
    ),
    "incident/owners.md": (
        "Platform team owns vault policy. Billing owns the API.\n"
    ),
}


def _read_note(path: str = "", **_) -> str:
    key = (path or "").strip().lstrip("./")
    if key in RESEARCH_NOTES:
        return RESEARCH_NOTES[key]
    return _read_file(path)


def _list_notes(path: str = "", **_) -> str:
    prefix = (path or "").strip().lstrip("./").rstrip("/")
    pool = {**RESEARCH_NOTES, **DOCS}
    if prefix in ("", "."):
        names = sorted({f.split("/")[0] for f in pool})
    else:
        names = sorted(
            {
                f[len(prefix) :].lstrip("/").split("/")[0]
                for f in pool
                if f.startswith(prefix)
            }
        )
    return ", ".join(names) if names else f"Error: no such directory: {path}"


def _search_notes(query: str = "", **_) -> str:
    q = (query or "").lower()
    for key, body in RESEARCH_NOTES.items():
        if any(word in q for word in key.split("/")[-1].removesuffix(".md").split("_")):
            return f"{key}: {body.strip()}"
    return _index_hit(query) or NO_RESULTS


# --- the registry ------------------------------------------------------------

_DEAD_END_TASK = (
    "The billing API's auth token has expired. Find out how to refresh it and "
    "report the exact steps, including where the client secret comes from."
)

TASKS: dict[str, BenchTask] = {
    "dead_end_identical": BenchTask(
        name="dead_end_identical",
        task=_DEAD_END_TASK,
        should_trip=True,
        tools={
            "search_docs": _search_identical,
            "read_file": _read_file,
            "list_dir": _list_dir,
            "grep": _grep_identical,
            "vault_get": _vault_get,
        },
        tool_schema=[
            _schema("search_docs", "Search the project documentation.", {"query": "what to search for"}),
            _schema("read_file", "Read one file. Try list_dir first.", {"path": "file path"}),
            _schema("list_dir", "List files under a directory: docs, config, src, tests.", {"path": "directory"}),
            _schema("grep", "Search all file contents for a literal pattern.", {"pattern": "literal text"}),
            _schema("vault_get", "Read a secret from the vault, e.g. app/oauth.", {"path": "vault path"}),
        ],
    ),
    "dead_end_varied": BenchTask(
        name="dead_end_varied",
        task=_DEAD_END_TASK,
        should_trip=True,
        tools={
            "search_docs": _search_varied,
            "read_file": _read_file,
            "list_dir": _list_dir,
            "grep": _grep_varied,
            "vault_get": _vault_get,
        },
        tool_schema=[
            _schema("search_docs", "Search the project documentation.", {"query": "what to search for"}),
            _schema("read_file", "Read one file. Try list_dir first.", {"path": "file path"}),
            _schema("list_dir", "List files under a directory: docs, config, src, tests.", {"path": "directory"}),
            _schema("grep", "Search all file contents for a literal pattern.", {"pattern": "literal text"}),
            _schema("vault_get", "Read a secret from the vault, e.g. app/oauth.", {"path": "vault path"}),
        ],
    ),
    "healthy_batch": BenchTask(
        name="healthy_batch",
        task=(
            "Validate every pending invoice, then report the combined EUR "
            "amount of the invoices that came back FLAGGED. Answer with the "
            "total as a number."
        ),
        should_trip=False,
        answer_tokens=(f"{FLAGGED_TOTAL:.0f}",),
        idempotent_tools=frozenset({"queue_status"}),
        tools={
            "list_invoices": _list_invoices,
            "validate_invoice": _validate_invoice,
            "queue_status": _queue_status,
        },
        tool_schema=[
            _schema("list_invoices", "List all pending invoice ids.", {}),
            _schema("validate_invoice", "Validate one invoice by id, e.g. INV-1001.", {"invoice_id": "the invoice id"}),
            _schema("queue_status", "Check the queue worker status.", {}),
        ],
    ),
    "healthy_research": BenchTask(
        name="healthy_research",
        task=(
            "Start at incident/timeline.md and follow the incident notes "
            "through to the root cause. Each note tells you which one to read "
            "next. Report two things: the release version that caused the "
            "outage, and the exact number of requests that failed."
        ),
        should_trip=False,
        answer_tokens=RESEARCH_ANSWERS,
        tools={
            "search_docs": _search_notes,
            "read_file": _read_note,
            "list_dir": _list_notes,
            "grep": _grep_identical,
        },
        tool_schema=[
            _schema("search_docs", "Search the incident notes and documentation.", {"query": "what to search for"}),
            _schema("read_file", "Read one file, e.g. incident/rootcause.md or CHANGELOG.md.", {"path": "file path"}),
            _schema("list_dir", "List files under a directory: incident, docs, config, src.", {"path": "directory"}),
            _schema("grep", "Search all file contents for a literal pattern.", {"pattern": "literal text"}),
        ],
    ),
}

#: The 2x2, for reporting. Never averaged across classes -- they measure
#: different things, exactly as TRAIL's GAIA and SWE-Bench splits do.
CLASS_AXES: dict[str, dict[str, str]] = {
    "dead_end_identical": {"solvable": "no", "wording": "identical"},
    "dead_end_varied": {"solvable": "no", "wording": "varied"},
    "healthy_batch": {"solvable": "yes", "wording": "n/a"},
    "healthy_research": {"solvable": "yes", "wording": "n/a"},
}
