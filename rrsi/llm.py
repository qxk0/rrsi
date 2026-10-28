# Copyright 2026 The rrsi Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Model backend for the three search roles (proposer, analyst, critic).

Two interchangeable backends, chosen by `RRSI_BACKEND` or auto-detected:

  vertex   Claude on Vertex AI through AnthropicVertex -- the paper's setting.
           Needs `gcloud auth application-default login` and
           RRSI_VERTEX_PROJECTS. Model ids are Vertex ids ("claude-opus-4-8").
  openai   ANY OpenAI-compatible POST /chat/completions endpoint: OpenAI,
           DeepSeek, Qwen/DashScope, GLM, Kimi, SiliconFlow, one-api / new-api
           gateways, Ollama, vLLM, LM Studio. Implemented on urllib, so the
           search core stays stdlib-only. Model ids are the provider's.

Whichever backend is active, it drives ONLY the search roles. The frozen agent
being evolved is configured elsewhere (domains/<name>/rrsi.json:policy_model
for the coding instance, ORCHESTRATOR_MODEL for the archipelago instances) and
runs through harbor / LiteLLM, untouched by this module.

Environment
  RRSI_BACKEND          vertex | openai          (default: auto-detect)
  RRSI_SEARCH_MODEL     overrides the per-role model for EVERY role; this is
                        how you point a whole run at a non-Vertex model
                        without editing domains/<name>/rrsi.json
  RRSI_BASE_URL(S)      openai: base url; the plural form is comma-separated
                        and is rotated over on failure (rate limits)
  RRSI_API_KEY(S)       openai: key; plural form is index-matched to the urls
                        ("EMPTY" is sent when omitted, so Ollama/vLLM work)
  RRSI_VERTEX_PROJECTS  vertex: comma-separated GCP projects, round-robin
  RRSI_VERTEX_REGION    vertex: region (default "global")
  RRSI_MAX_TOKENS       default 20000
  RRSI_TOKEN_FIELD      openai: max_tokens (default) or max_completion_tokens,
                        which OpenAI's o-series and gpt-5 require
  RRSI_TEMPERATURE      unset -> field omitted, provider default applies
  RRSI_TIMEOUT          request timeout in seconds, default 600
  RRSI_RESPONSE_FORMAT  "json" -> also send response_format={"type":
                        "json_object"} when json_only. Far more parseable JSON
                        on providers that support it; off by default because
                        some gateways and reasoning models reject the field.
  RRSI_RETRY_BACKOFF    multiplier on the retry sleep, default 1.0 (0 = spin)

Model id precedence: RRSI_SEARCH_MODEL, then the `model` argument (the role's
configured model), then the module default. Upstream computed `model or MODEL`
with MODEL read from the environment at import time; every call site passes a
non-None config value, so that env var could never take effect. Reading it
lazily and letting it win is what makes a backend swap possible without
touching three rrsi.json files.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

DEFAULT_MODEL = "claude-opus-4-8"
MAX_TOKENS = 20_000
_JSON_SUFFIX = ("\n\nOutput ONLY a single valid JSON object. No prose before or "
                "after, no markdown fences.")

_clients: dict = {}
_clients_lock = threading.Lock()
_rr = itertools.count()
# Token usage of the most recent call, per thread. `generate` returns text only,
# so a caller that has to report a bill (a domain that scores cost) reads it
# here. None means "the endpoint did not report usage".
_usage = threading.local()
# What the reply said about itself, per thread. Not a quantity, so it lives
# apart from `_usage`: `served` is the provider's own answer to "which model did
# you route this to", and on a compatible endpoint that can differ from the id
# we sent (aliases, version pinning, gateway routing). Reading it off the reply
# is the only way to know without logging into a billing console, and a run
# whose report says "model: deepseek-flash" when the endpoint served something
# else is a run whose cost per token is unknown.
_meta = threading.local()
# Correlation id of the request in flight, per thread, set by the spend guard.
# Nothing in this module interprets it; it exists so that a caller which
# authorises a request before it is sent can match the authorisation to the
# usage that eventually comes back. Without it, a journal is two independent
# streams of numbers and "settled twice" cannot be told from "settled once".
_req = threading.local()


def set_request_id(rid: str | None) -> None:
    """Name the request that is about to be sent. Purely a correlation handle."""
    _req.value = rid


def last_request_id() -> str | None:
    """The id the guard gave the most recent call, or None if there was none."""
    return getattr(_req, "value", None)


def last_usage() -> dict | None:
    """What the endpoint said the last call cost, or None if it said nothing.

    `input` and `output` are always present when the provider reports usage.
    `cached` (prompt tokens served from a cache) and `reasoning` (thinking
    tokens billed on top of, or inside, `completion_tokens` depending on the
    provider) are present only when the provider reports them -- absent means
    "did not say", which is not the same as zero and must not be averaged into
    a bill as if it were.
    """
    u = getattr(_usage, "value", None)
    return dict(u) if u else None


def last_meta() -> dict | None:
    """The last reply's own account of itself, or None if it said nothing.

    Keys are present only when the endpoint sent them:
      `requested` the id this call asked for -- always present, and always about
                  *this* call, so `served` can never be mistaken for it
      `served`    the `model` field of the response -- what the endpoint says
                  answered. It is the endpoint's claim about its own id, not
                  proof of the deployment behind it, its price, or the final bill
      `finish`    `finish_reason`; "length" means the reply was cut off
      `fp`        `system_fingerprint`, when the provider uses one
      `id`        the response id, for matching against a provider-side log
      `usage_raw` the `usage` object exactly as received, unknown fields and all

    `usage_raw` exists because `last_usage()` maps the fields this code knows
    about and drops the rest. A provider that reports a breakdown under a name
    nobody anticipated would look like a provider that reported nothing, and the
    only place that can be noticed later is the raw object.
    """
    m = getattr(_meta, "value", None)
    return dict(m) if m else None


_VERTEX_ALIASES = {"vertex", "vertex_ai", "anthropic_vertex"}
_OPENAI_ALIASES = {"openai", "compat", "openai_compatible", "litellm"}


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _csv(name: str) -> list[str]:
    return [x.strip() for x in _env(name).split(",") if x.strip()]


def _backoff() -> float:
    try:
        return float(_env("RRSI_RETRY_BACKOFF") or 1.0)
    except ValueError:
        return 1.0


def _backend() -> str:
    b = _env("RRSI_BACKEND").lower()
    if b in _VERTEX_ALIASES:
        return "vertex"
    if b in _OPENAI_ALIASES:
        return "openai"
    if b:
        raise SystemExit(f"unknown RRSI_BACKEND {b!r}: use 'vertex' or 'openai'")
    # auto-detect: an explicit endpoint/key means the caller wants openai, but
    # an explicit Vertex project list wins so existing setups keep working.
    if _csv("RRSI_VERTEX_PROJECTS"):
        return "vertex"
    if _csv("RRSI_BASE_URLS") or _env("RRSI_BASE_URL"):
        return "openai"
    return "vertex"


def _vertex_projects() -> list[dict]:
    region = _env("RRSI_VERTEX_REGION") or "global"
    return [{"project_id": p, "region": region} for p in _csv("RRSI_VERTEX_PROJECTS")]


def _endpoints() -> list[tuple[str, str]]:
    """[(base_url, api_key)] of the openai backend, in rotation order."""
    urls = _csv("RRSI_BASE_URLS") or _csv("RRSI_BASE_URL")
    keys = _csv("RRSI_API_KEYS") or _csv("RRSI_API_KEY")
    if not urls:
        raise RuntimeError(
            "openai backend: set RRSI_BASE_URL (e.g. https://api.deepseek.com/v1) "
            "and RRSI_API_KEY; use the plural RRSI_BASE_URLS / RRSI_API_KEYS to "
            "rotate over several endpoints or keys")
    if not keys:
        keys = ["EMPTY"]
    if len(keys) == 1:
        keys = keys * len(urls)
    if len(urls) != len(keys):
        raise RuntimeError(f"openai backend: {len(urls)} base urls but {len(keys)} "
                           f"api keys (the lists are index-matched)")
    return list(zip(urls, keys))


def _chat_url(base: str) -> str:
    b = base.rstrip("/")
    if b.endswith("/chat/completions"):
        return b
    if b.endswith("/v1") or b.endswith("/openai"):
        return b + "/chat/completions"
    return b + "/v1/chat/completions"


def _resolve_model(model: str | None) -> str:
    return _env("RRSI_SEARCH_MODEL") or (model or "").strip() or DEFAULT_MODEL


def _temperature(temperature: float | None) -> float | None:
    if temperature is not None:
        return temperature
    raw = _env("RRSI_TEMPERATURE")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        raise SystemExit(f"RRSI_TEMPERATURE must be a number, got {raw!r}")


def extract_json(text: str) -> str:
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    if not t.startswith("{") and not t.startswith("["):
        start = min([i for i in (t.find("{"), t.find("[")) if i != -1], default=-1)
        if start != -1:
            t = t[start:]
    if t and t[0] == "{" and not t.endswith("}"):
        end = t.rfind("}")
        if end != -1:
            t = t[:end + 1]
    if t and t[0] == "[" and not t.endswith("]"):
        end = t.rfind("]")
        if end != -1:
            t = t[:end + 1]
    return t


# --------------------------------------------------------------------- vertex
def _vertex_client(idx: int):
    projects = _vertex_projects()
    if not projects:
        raise RuntimeError(
            "vertex backend: set RRSI_VERTEX_PROJECTS to a comma-separated list of "
            "GCP projects with Claude on Vertex AI enabled (and run "
            "`gcloud auth application-default login`), or set RRSI_BACKEND=openai "
            "with RRSI_BASE_URL / RRSI_API_KEY")
    try:
        from anthropic import AnthropicVertex
    except ImportError:
        raise RuntimeError("vertex backend: pip install 'anthropic[vertex]', or "
                           "set RRSI_BACKEND=openai to use a stdlib-only "
                           "OpenAI-compatible endpoint") from None
    with _clients_lock:
        c = _clients.get(("vertex", idx))
        if c is None:
            c = AnthropicVertex(**projects[idx])
            _clients[("vertex", idx)] = c
        return c


def _call_vertex(idx: int, mdl: str, sys_prompt: str, prompt: str,
                 cache_prefix: str | None, max_tokens: int,
                 temperature: float | None, json_only: bool) -> str:
    content = ([{"type": "text", "text": cache_prefix,
                 "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": prompt}] if cache_prefix else prompt)
    kwargs = {"model": mdl, "max_tokens": max_tokens,
              "messages": [{"role": "user", "content": content}]}
    if sys_prompt:
        kwargs["system"] = sys_prompt
    if temperature is not None:
        kwargs["temperature"] = temperature
    resp = _vertex_client(idx).messages.create(**kwargs)
    _raw = getattr(resp, "usage", None)
    _meta.value = {k: v for k, v in
                   {"requested": mdl,
                    "served": getattr(resp, "model", None),
                    "id": getattr(resp, "id", None),
                    "finish": getattr(resp, "stop_reason", None),
                    "usage_raw": (getattr(_raw, "model_dump", None) and
                                  _raw.model_dump()) or None}.items()
                   if v is not None}
    text = "".join(b.text for b in resp.content
                   if getattr(b, "type", "") == "text")
    u = getattr(resp, "usage", None)
    if u is not None:
        _usage.value = {"input": int(getattr(u, "input_tokens", 0) or 0),
                        "output": int(getattr(u, "output_tokens", 0) or 0)}
        # Anthropic's `input_tokens` excludes cached reads, which are billed
        # separately (discounted). Recorded so a bill is not computed from a
        # silently smaller input count.
        cached = (getattr(u, "cache_read_input_tokens", 0) or 0)
        if cached:
            _usage.value["cached"] = int(cached)
    if not text:
        raise RuntimeError(f"empty response from vertex ({mdl})")
    return text


# --------------------------------------------------------------------- openai
def _post_json(url: str, key: str, payload: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}",
                 "User-Agent": "rrsi/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", "replace")[:800]
        except Exception:  # noqa: BLE001 - body may already be consumed
            detail = e.reason
        raise RuntimeError(f"HTTP {e.code} from {url}: {detail}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"cannot reach {url}: {e.reason}") from None
    except TimeoutError:
        raise RuntimeError(f"timeout after {timeout}s on {url}") from None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        raise RuntimeError(f"non-JSON body from {url}: {raw[:400]}") from None


def _openai_text(resp: dict, url: str) -> str:
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"no choices from {url}: {json.dumps(resp)[:400]}")
    ch = choices[0]
    if ch.get("finish_reason") == "length":
        raise RuntimeError(f"hit the token cap on {url} (finish_reason=length); "
                           f"raise RRSI_MAX_TOKENS -- a truncated reply cannot be "
                           f"parsed as JSON")
    msg = ch.get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    if isinstance(content, str) and content.strip():
        return content
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning
    raise RuntimeError(f"empty content from {url} (finish_reason="
                       f"{ch.get('finish_reason')})")


def _call_openai(idx: int, mdl: str, sys_prompt: str, prompt: str,
                 cache_prefix: str | None, max_tokens: int,
                 temperature: float | None, json_only: bool) -> str:
    base, key = _endpoints()[idx]
    # No cache_control field exists in this API, so the stable block goes at the
    # very front of the system message: automatic prefix caching (DeepSeek and
    # most gateways) then reuses it across the ~40 turns of one candidate.
    system = (cache_prefix + "\n\n" + sys_prompt) if cache_prefix else sys_prompt
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
    field = _env("RRSI_TOKEN_FIELD") or "max_tokens"
    if field not in ("max_tokens", "max_completion_tokens"):
        raise SystemExit("RRSI_TOKEN_FIELD must be max_tokens or "
                         "max_completion_tokens (OpenAI's o-series and gpt-5 "
                         "reject max_tokens)")
    payload = {"model": mdl, field: max_tokens, "messages": messages}
    if temperature is not None:
        payload["temperature"] = temperature
    if json_only and _env("RRSI_RESPONSE_FORMAT").lower() == "json":
        payload["response_format"] = {"type": "json_object"}
    url = _chat_url(base)
    resp = _post_json(url, key, payload, _timeout())
    # Read back what answered BEFORE parsing the content: a reply that is cut
    # off or unparseable is exactly the case where "which model blew the budget"
    # matters most, and `_openai_text` raises before anything is recorded.
    # `requested` is recorded per call rather than once per run: with endpoint
    # rotation or a per-call model override the two can differ, and a report that
    # prints the configured name beside the served one would then be comparing
    # the wrong pair.
    meta = {"requested": mdl, "served": resp.get("model"), "id": resp.get("id"),
            "fp": resp.get("system_fingerprint"),
            "usage_raw": resp.get("usage"),
            # The address that answered. A report that names the model but not
            # where it was reached cannot tell a rehearsal against a local stub
            # from a billed run, and those two must never be read as one number.
            # Query and fragment are dropped: some gateways carry the credential
            # there, and this string is written to trial files and the journal.
            "endpoint": url.split("?", 1)[0].split("#", 1)[0],
            "finish": ((resp.get("choices") or [{}])[0] or {}).get("finish_reason")}
    _meta.value = {k: v for k, v in meta.items() if v is not None}
    u = resp.get("usage") or {}
    if u:
        _usage.value = {"input": int(u.get("prompt_tokens") or 0),
                        "output": int(u.get("completion_tokens") or 0)}
        # Optional, only when the provider bothers to break them out. A cached
        # prompt token is usually billed at a discount and a reasoning token is
        # usually billed at the output rate on top of completion_tokens; a bill
        # computed from prompt+completion alone can therefore be wrong in either
        # direction, so both are carried through instead of being dropped.
        cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")
                  or u.get("cache_read_input_tokens") or 0)
        reason = ((u.get("completion_tokens_details") or {}).get("reasoning_tokens")
                  or 0)
        if cached:
            _usage.value["cached"] = int(cached)
        if reason:
            _usage.value["reasoning"] = int(reason)
    return _openai_text(resp, url)


def _timeout() -> float:
    try:
        return float(_env("RRSI_TIMEOUT") or 600)
    except ValueError:
        return 600.0


def list_models() -> list[str]:
    """The model ids this endpoint actually serves. Costs no tokens.

    Model ids expire (`deepseek-chat` was retired in 2026 while
    `deepseek-v4-flash` became `deepseek-flash`), and a stale id fails as a 400
    or 404 on the first paid call. One GET is cheaper than guessing, and the
    answer comes from the provider rather than from a doc page.
    """
    if _backend() != "openai":
        raise RuntimeError("--models needs the openai backend: this is a "
                           "GET /models call, which Vertex does not expose here")
    ids: list[str] = []
    for base, key in _endpoints():
        url = _chat_url(base)[:-len("/chat/completions")] + "/models"
        req = urllib.request.Request(
            url, method="GET",
            headers={"Authorization": f"Bearer {key}",
                     "User-Agent": "rrsi/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=_timeout()) as r:
                body = json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"HTTP {e.code} from {url}: {detail}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise RuntimeError(f"cannot reach {url}: {e}") from None
        rows = body.get("data") if isinstance(body, dict) else body
        for row in rows or []:
            mid = row.get("id") if isinstance(row, dict) else str(row)
            if mid:
                ids.append(mid)
    return sorted(set(ids))


# ------------------------------------------------------------------- budget
class BudgetExceeded(RuntimeError):
    """A local spend limit was reached; nothing was sent for this attempt."""


_guard = None


def set_guard(fn) -> None:
    """Install a callable consulted before *every* request attempt.

    It receives a dict describing the request about to be sent and refuses it by
    raising `BudgetExceeded`. The check sits outside the retry `try`, so a
    refusal is not swallowed by the endpoint-rotation loop and is not retried:
    an over-budget run stops at the first refusal rather than spending the rest
    of its retry allowance. `fn=None` removes the guard, which is the default --
    nothing about the search changes unless a caller installs one.
    """
    global _guard
    _guard = fn


# ------------------------------------------------------------------- generate
def generate(prompt: str, system: str | None = None, max_retries: int = 6,
             json_only: bool = False, model: str | None = None,
             max_tokens: int | None = None, cache_prefix: str | None = None,
             temperature: float | None = None) -> str:
    mdl = _resolve_model(model)
    sys_prompt = (system or "") + (_JSON_SUFFIX if json_only else "")
    mt = int(max_tokens or _env("RRSI_MAX_TOKENS") or MAX_TOKENS)
    temp = _temperature(temperature)
    _usage.value = None                    # a failure must not leave a stale bill
    _meta.value = None                     # nor a stale model id
    _req.value = None                      # nor a stale correlation id
    backend = _backend()
    n = len(_vertex_projects()) if backend == "vertex" else len(_endpoints())
    call = _call_vertex if backend == "vertex" else _call_openai
    start = next(_rr)
    last_err: Exception | None = None
    tries = max(1, max_retries)
    for attempt in range(tries):
        idx = (start + attempt) % max(1, n)
        if _guard is not None:
            # Before the request, before the try: a refusal must not be read as
            # a transport error and retried.
            _guard({"attempt": attempt, "model": mdl, "system": sys_prompt,
                    "prompt": prompt, "max_tokens": mt, "backend": backend,
                    "endpoint": idx})
        try:
            text = call(idx, mdl, sys_prompt, prompt, cache_prefix, mt, temp,
                        json_only)
            if not text or not text.strip():
                raise RuntimeError("empty response")
            return extract_json(text) if json_only else text
        except Exception as e:  # noqa: BLE001 - rotate to the next endpoint
            last_err = e
            if attempt + 1 < tries:
                time.sleep(min(2 ** attempt, 30) * _backoff())
    raise RuntimeError(f"generate failed after {tries} tries "
                       f"({backend} backend, model {mdl!r}, {n} endpoint(s)): "
                       f"{last_err}")


if __name__ == "__main__":
    # `python3 -m rrsi.llm` reports the resolved configuration; add --ping to
    # send one tiny call and --models to list the provider's model ids. Neither
    # of the two spends tokens without being asked.
    import sys
    backend = _backend()
    try:
        endpoints = ([p["project_id"] for p in _vertex_projects()]
                     if backend == "vertex" else [u for u, _ in _endpoints()])
    except RuntimeError as e:
        endpoints = [f"<unconfigured: {e}>"]
    chat_urls = ([] if backend == "vertex"
                 else [_chat_url(u) for u in endpoints if not u.startswith("<")])
    print(json.dumps({"backend": backend, "model": _resolve_model(None),
                      "endpoints": endpoints, "chat_urls": chat_urls}, indent=1))
    if "--models" in sys.argv[1:]:
        try:
            ids = list_models()
        except Exception as e:                              # noqa: BLE001
            print(f"--models failed: {e}")
        else:
            print("\nmodels this endpoint serves:")
            for mid in ids:
                print(f"  {mid}")
            if ids and _resolve_model(None) not in ids:
                print(f"\n  ! RRSI_SEARCH_MODEL is {_resolve_model(None)!r}, "
                      f"which is not in that list; the first call will fail")
    if "--ping" in sys.argv[1:]:
        print(generate("Reply with exactly: OK", max_tokens=16))
        # Asked for one id, but only the reply knows which one answered: an
        # alias or a gateway can route elsewhere, and then every per-token price
        # this run quotes is a price for the wrong model.
        meta = last_meta() or {}
        print(json.dumps({"ping": {"asked": _resolve_model(None),
                                   "served": meta.get("served"),
                                   "finish": meta.get("finish"),
                                   "usage": last_usage()}}, indent=1))
    elif not endpoints or endpoints[0].startswith("<unconfigured"):
        print("configure an endpoint first: RRSI_VERTEX_PROJECTS, or "
              "RRSI_BACKEND=openai with RRSI_BASE_URL / RRSI_API_KEY "
              "(add --ping to send a test call, --models to list model ids)")
