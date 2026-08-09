"""The model behind the live agents.

Deliberately a thin seam. Tonight it is ollama on localhost; tomorrow it is
Bedrock. Swapping is one class, not a rewrite — which is the point, because the
agent loop and Plateau itself do not care where the tokens come from.

DETERMINISM
-----------
Both agents must make the same decisions until Plateau intervenes, or the
comparison proves nothing. So: temperature 0, top_p 1, a fixed seed, and the
same model tag on both machines. That makes divergence *unlikely*, not
impossible — two machines can differ in ollama build or quantisation digest.
`scripts/check_model_digest.py` prints the digest so both laptops can be
compared before recording, and every agent writes a JSONL of its actions so the
runs can be diffed afterwards rather than assumed identical.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.1:8b"
SEED = 1337


@dataclass
class Proposal:
    """What the model decided to do this turn."""

    tool: str | None
    args: dict
    text: str = ""
    raw: dict = field(default_factory=dict)

    @property
    def is_tool_call(self) -> bool:
        return bool(self.tool)


class Model(Protocol):
    name: str

    def propose(self, messages: list[dict], tools: list[dict]) -> Proposal: ...


class OllamaModel:
    """Local ollama. No network beyond localhost, no API key, no cost."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        url: str = OLLAMA_URL,
        seed: int = SEED,
        timeout: float = 180.0,
    ) -> None:
        self.name = model
        self.url = url.rstrip("/")
        self.seed = seed
        self._client = httpx.Client(timeout=timeout)

    def digest(self) -> str:
        """The model's content digest, so two machines can prove they match.

        Read from /api/tags, which is where ollama actually reports it. /api/show
        has no `digest` key at all, so the old lookup fell through to
        details.parent_model — empty string for every non-derived model — and the
        banner printed a blank the RUNBOOK then asked two laptops to compare.

        The quantisation level rides along: same tag with a different quant is
        the divergence that would otherwise be invisible.
        """
        try:
            r = self._client.get(f"{self.url}/api/tags")
            r.raise_for_status()
            for entry in r.json().get("models", []):
                if entry.get("name") == self.name or entry.get("model") == self.name:
                    quant = (entry.get("details") or {}).get("quantization_level") or "?"
                    return f"{(entry.get('digest') or '')[:12]} {quant}"
            return f"not pulled on this machine ({self.name})"
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            return f"unavailable ({exc.__class__.__name__})"

    def propose(self, messages: list[dict], tools: list[dict]) -> Proposal:
        payload = {
            "model": self.name,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "options": {
                # The determinism knobs. All three matter.
                "temperature": 0,
                "top_p": 1,
                "seed": self.seed,
            },
        }
        r = self._client.post(f"{self.url}/api/chat", json=payload)
        r.raise_for_status()
        body = r.json()
        message = body.get("message", {}) or {}

        calls = message.get("tool_calls") or []
        if calls:
            fn = calls[0].get("function", {}) or {}
            args = fn.get("arguments", {}) or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"query": args}
            if not isinstance(args, dict):
                args = {}
            return Proposal(
                tool=fn.get("name"),
                args=args,
                text=message.get("content", "") or "",
                raw=body,
            )

        return Proposal(tool=None, args={}, text=message.get("content", "") or "", raw=body)


#: OpenAI-compatible providers, by preset name. Both speak the same wire format,
#: so one class covers them; only the base URL and the key's env var differ.
#:
#: Using two providers is not redundancy for its own sake -- a benchmark run
#: against a single vendor measures that vendor's models as much as it measures
#: the detector.
PROVIDERS: dict[str, dict[str, str]] = {
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": "NVIDIA_API_KEY",
        "default_model": "z-ai/glm-5.2",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "default_model": "google/gemma-4-26b-a4b-it:free",
    },
}

#: Retried. 429 is rate limiting; 5xx from these gateways is usually a transient
#: upstream provider failure, not a bad request.
RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
MAX_ATTEMPTS = 5
BACKOFF_BASE = 2.0


class OpenAICompatibleModel:
    """Any OpenAI-shaped /chat/completions endpoint. NVIDIA NIM, OpenRouter, ...

    Differences from :class:`OllamaModel`, all mechanical:

    * ``POST {base_url}/chat/completions`` rather than ``/api/chat``
    * the sampling knobs are top-level, not nested under ``options``
    * the reply is at ``choices[0].message``, not ``message``
    * ``tool_calls[].function.arguments`` is a JSON **string**, not a dict

    Unlike the ollama path this one retries. A sweep is hundreds of calls
    against a shared gateway, and ``raise_for_status()`` on the first 429 would
    throw away every run that came before it.

    The key is read from the environment and never accepted as an argument, so
    it cannot end up in a traceback, a run record, or this repository.
    """

    def __init__(
        self,
        model: str | None = None,
        provider: str = "nvidia",
        seed: int = SEED,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int | None = None,
        timeout: float = 120.0,
        max_attempts: int = MAX_ATTEMPTS,
        client: Any | None = None,
    ) -> None:
        if provider not in PROVIDERS:
            raise ValueError(
                f"unknown provider: {provider!r}; expected one of {sorted(PROVIDERS)}"
            )
        spec = PROVIDERS[provider]
        self.provider = provider
        self.base_url = spec["base_url"].rstrip("/")
        self.api_key_env = spec["api_key_env"]
        self.name = model or spec["default_model"]
        self.seed = seed
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.max_attempts = max_attempts

        #: Real token usage, accumulated across calls. Replaces the agent loop's
        #: hard-coded TOKENS_PER_TURN estimate, which is labelled illustrative.
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.n_calls = 0
        self.n_retries = 0

        # Split timeouts: a slow first token is normal on a loaded gateway, a
        # slow connect is not.
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(timeout, connect=10.0)
        )

    # -- auth -----------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(
                f"{self.api_key_env} is not set.\n"
                f"Export it before running:  export {self.api_key_env}=...\n"
                "It is read from the environment only and is never written to "
                "this repository."
            )
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        if self.provider == "openrouter":
            # Optional, and only affects OpenRouter's public leaderboards.
            headers["HTTP-Referer"] = "https://github.com/AkulRanjan/Plateau-obs"
            headers["X-Title"] = "Plateau"
        return headers

    def digest(self) -> str:
        return f"{self.provider}:{self.name}"

    # -- the call -------------------------------------------------------------

    def _post(self, payload: dict) -> dict:
        """POST with exponential backoff. Raises on the last attempt."""
        url = f"{self.base_url}/chat/completions"
        delay = 1.0
        last_error = "no attempt was made"

        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self._client.post(
                    url, json=payload, headers=self._headers()
                )
            except httpx.HTTPError as exc:  # network-level; worth one more try
                last_error = f"{exc.__class__.__name__}: {exc}"
            else:
                status = getattr(response, "status_code", 200)
                if status not in RETRY_STATUS:
                    response.raise_for_status()
                    return response.json()
                last_error = f"HTTP {status}"
                # Honour Retry-After when the gateway sends one.
                retry_after = (getattr(response, "headers", None) or {}).get(
                    "retry-after"
                )
                if retry_after:
                    try:
                        delay = max(delay, float(retry_after))
                    except ValueError:
                        pass

            if attempt == self.max_attempts:
                break
            self.n_retries += 1
            time.sleep(delay)
            delay *= BACKOFF_BASE

        raise RuntimeError(
            f"{self.provider} request failed after {self.max_attempts} attempts "
            f"({last_error}). The sweep is resumable -- rerun and completed runs "
            "are skipped."
        )

    def propose(self, messages: list[dict], tools: list[dict]) -> Proposal:
        payload: dict[str, Any] = {
            "model": self.name,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens

        body = self._post(payload)
        self.n_calls += 1

        for field_name, value in (body.get("usage") or {}).items():
            if field_name in self.usage and isinstance(value, int):
                self.usage[field_name] += value

        choices = body.get("choices") or []
        message = (choices[0].get("message") if choices else None) or {}

        calls = message.get("tool_calls") or []
        if calls:
            fn = (calls[0] or {}).get("function", {}) or {}
            args = fn.get("arguments", {}) or {}
            # OpenAI-compatible providers always send a JSON *string* here.
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"query": args}
            if not isinstance(args, dict):
                args = {}
            return Proposal(
                tool=fn.get("name"),
                args=args,
                text=message.get("content", "") or "",
                raw=body,
            )

        return Proposal(
            tool=None, args={}, text=message.get("content", "") or "", raw=body
        )


class BedrockModel:
    """Tomorrow's path. Same interface, so nothing above it changes.

    Left unimplemented rather than half-written: a stub that silently returns
    nothing would be worse than one that says it is not wired yet.
    """

    def __init__(self, model_id: str = "anthropic.claude-3-5-haiku-20241022-v1:0") -> None:
        self.name = model_id

    def propose(self, messages: list[dict], tools: list[dict]) -> Proposal:
        raise NotImplementedError(
            "BedrockModel is not wired yet. Tonight's demo runs on OllamaModel. "
            "To switch: implement propose() with bedrock-runtime converse() and "
            "map its toolUse block onto Proposal. The agent loop needs no changes."
        )


def build_model(kind: str = "ollama", **kwargs: Any) -> Model:
    if kind == "ollama":
        return OllamaModel(**kwargs)
    if kind in PROVIDERS:
        return OpenAICompatibleModel(provider=kind, **kwargs)
    if kind == "bedrock":
        return BedrockModel(**kwargs)
    raise ValueError(
        f"unknown model kind: {kind}; expected 'ollama', 'bedrock', "
        f"or one of {sorted(PROVIDERS)}"
    )
