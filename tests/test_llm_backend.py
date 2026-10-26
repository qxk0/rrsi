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
"""Tests for the model backend layer: no network, no API key, no benchmark.

    python3 tests/test_llm_backend.py

A throwaway HTTP server speaks the OpenAI /chat/completions shape, so the
openai backend is exercised end to end -- request shape, auth header, endpoint
rotation, retry on an HTTP error, retry on a truncated reply, prefix-cache
placement -- without spending a token. The vertex path is checked for its
configuration error only, since reaching it needs GCP credentials.
"""

import contextlib
import itertools
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rrsi import llm                                            # noqa: E402

_LLM_ENV = ("RRSI_BACKEND", "RRSI_SEARCH_MODEL", "RRSI_BASE_URL", "RRSI_BASE_URLS",
            "RRSI_API_KEY", "RRSI_API_KEYS", "RRSI_VERTEX_PROJECTS",
            "RRSI_VERTEX_REGION", "RRSI_MAX_TOKENS", "RRSI_TEMPERATURE",
            "RRSI_TIMEOUT", "RRSI_RESPONSE_FORMAT", "RRSI_RETRY_BACKOFF",
            "RRSI_TOKEN_FIELD")


@contextlib.contextmanager
def env(**kw):
    """Set the given environment for the block; every other RRSI_* key is
    cleared first so a developer's shell cannot change the outcome."""
    saved = {k: os.environ.get(k) for k in _LLM_ENV}
    try:
        for k in _LLM_ENV:
            os.environ.pop(k, None)
        for k, v in kw.items():
            if v is not None:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _reset_rotation():
    llm._rr = itertools.count(0)


def _reply(content, finish_reason="stop"):
    return {"choices": [{"message": {"role": "assistant", "content": content},
                         "finish_reason": finish_reason}]}


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):                                     # noqa: N802
        self.server.seen.append({"path": self.path, "method": "GET",
                                 "auth": self.headers.get("Authorization"),
                                 "body": None})
        out = json.dumps(self.server.models).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_POST(self):                                    # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n)
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            body = {"_unparsed": raw[:200].decode("utf-8", "replace")}
        self.server.seen.append({"path": self.path, "method": "POST",
                                 "auth": self.headers.get("Authorization"),
                                 "body": body})
        i = min(len(self.server.seen) - 1, len(self.server.replies) - 1)
        status, payload = self.server.replies[i]
        out = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):                          # silence the server
        pass


@contextlib.contextmanager
def serving(replies, models=None):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.replies, srv.seen = list(replies), []
    srv.models = models or {"data": [{"id": "deepseek-flash"},
                                     {"id": "deepseek-v4-pro"}]}
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}/v1", srv
    finally:
        srv.shutdown()
        srv.server_close()


def test_extract_json_strips_fences_and_prose():
    assert llm.extract_json('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert llm.extract_json('Sure, here you go: {"a": 1}') == '{"a": 1}'
    assert llm.extract_json('[{"a": 1}]') == '[{"a": 1}]'
    assert json.loads(llm.extract_json('{"a": 1} trailing junk')) == {"a": 1}
    assert json.loads(llm.extract_json('blah [{"a": 1}] blah')) == [{"a": 1}]


def test_chat_url_normalization():
    assert llm._chat_url("https://api.deepseek.com") == \
        "https://api.deepseek.com/v1/chat/completions"
    assert llm._chat_url("https://api.deepseek.com/v1/") == \
        "https://api.deepseek.com/v1/chat/completions"
    assert llm._chat_url("https://host/openai") == \
        "https://host/openai/chat/completions"
    bare = "https://host/v1/chat/completions"
    assert llm._chat_url(bare) == bare


def test_backend_autodetect_and_explicit_override():
    with env():
        assert llm._backend() == "vertex"
    with env(RRSI_BASE_URL="https://x/v1"):
        assert llm._backend() == "openai"
    with env(RRSI_VERTEX_PROJECTS="p1"):
        assert llm._backend() == "vertex"
    with env(RRSI_BASE_URL="https://x/v1", RRSI_VERTEX_PROJECTS="p1"):
        assert llm._backend() == "vertex"
    with env(RRSI_BACKEND="openai", RRSI_VERTEX_PROJECTS="p1"):
        assert llm._backend() == "openai"
    with env(RRSI_BACKEND="vertex", RRSI_BASE_URL="https://x/v1"):
        assert llm._backend() == "vertex"


def test_model_precedence():
    with env():
        assert llm._resolve_model("claude-opus-4-8") == "claude-opus-4-8"
        assert llm._resolve_model(None) == llm.DEFAULT_MODEL
    with env(RRSI_SEARCH_MODEL="deepseek-chat"):
        assert llm._resolve_model("claude-opus-4-8") == "deepseek-chat"


def test_openai_end_to_end_request_shape():
    with serving([(200, _reply('```json\n{"action": "list_files"}\n```'))]) as (url, srv):
        with env(RRSI_BACKEND="openai", RRSI_BASE_URL=url, RRSI_API_KEY="sk-test",
                 RRSI_SEARCH_MODEL="deepseek-chat", RRSI_RETRY_BACKOFF="0",
                 RRSI_MAX_TOKENS="4096"):
            out = llm.generate("hi", system="be terse", json_only=True)
        assert json.loads(out) == {"action": "list_files"}
        req = srv.seen[0]
        assert req["path"] == "/v1/chat/completions"
        assert req["auth"] == "Bearer sk-test"
        assert req["body"]["model"] == "deepseek-chat"
        assert req["body"]["max_tokens"] == 4096
        assert "temperature" not in req["body"]
        assert req["body"]["messages"][0]["role"] == "system"
        assert req["body"]["messages"][0]["content"].startswith("be terse")
        assert req["body"]["messages"][0]["content"].endswith(
            llm._JSON_SUFFIX.strip())
        assert req["body"]["messages"][1] == {"role": "user", "content": "hi"}


def test_openai_cache_prefix_leads_the_system_message():
    with serving([(200, _reply('{"ok": 1}'))]) as (url, srv):
        with env(RRSI_BACKEND="openai", RRSI_BASE_URL=url, RRSI_API_KEY="k",
                 RRSI_RETRY_BACKOFF="0"):
            llm.generate("turn", system="role text", json_only=True,
                         cache_prefix="CONSTITUTION\nharness source")
        system = srv.seen[0]["body"]["messages"][0]["content"]
        assert system.startswith("CONSTITUTION\nharness source\n\nrole text")


def test_openai_rotates_to_the_next_endpoint_on_http_error():
    with serving([(500, {"error": {"message": "overloaded"}})]) as (url_a, a), \
         serving([(200, _reply('{"ok": 1}'))]) as (url_b, b):
        with env(RRSI_BACKEND="openai", RRSI_BASE_URLS=f"{url_a},{url_b}",
                 RRSI_API_KEYS="key-a,key-b", RRSI_RETRY_BACKOFF="0"):
            _reset_rotation()
            out = llm.generate("hi", json_only=True)
        assert json.loads(out) == {"ok": 1}
        assert len(a.seen) == 1 and a.seen[0]["auth"] == "Bearer key-a"
        assert len(b.seen) == 1 and b.seen[0]["auth"] == "Bearer key-b"


def test_openai_retries_a_truncated_reply():
    with serving([(200, _reply('{"partial": tr', finish_reason="length")),
                  (200, _reply('{"ok": 1}'))]) as (url, srv):
        with env(RRSI_BACKEND="openai", RRSI_BASE_URL=url, RRSI_API_KEY="k",
                 RRSI_RETRY_BACKOFF="0"):
            out = llm.generate("hi", json_only=True)
        assert json.loads(out) == {"ok": 1}
        assert len(srv.seen) == 2


def test_openai_reports_the_error_body_after_the_last_try():
    with serving([(401, {"error": {"message": "invalid api key"}})]) as (url, _srv):
        with env(RRSI_BACKEND="openai", RRSI_BASE_URL=url, RRSI_API_KEY="bad",
                 RRSI_RETRY_BACKOFF="0"):
            try:
                llm.generate("hi", max_retries=2)
            except RuntimeError as e:
                assert "HTTP 401" in str(e) and "invalid api key" in str(e)
            else:
                raise AssertionError("expected RuntimeError")


def test_openai_token_field_switch_for_reasoning_models():
    with serving([(200, _reply('{"ok": 1}'))]) as (url, srv):
        with env(RRSI_BACKEND="openai", RRSI_BASE_URL=url, RRSI_API_KEY="k",
                 RRSI_RETRY_BACKOFF="0", RRSI_TOKEN_FIELD="max_completion_tokens"):
            llm.generate("hi", json_only=True, max_tokens=64)
        body = srv.seen[0]["body"]
        assert body["max_completion_tokens"] == 64 and "max_tokens" not in body


def test_response_format_json_is_opt_in():
    with serving([(200, _reply('{"ok": 1}')), (200, _reply('{"ok": 1}'))]) as (url, srv):
        with env(RRSI_BACKEND="openai", RRSI_BASE_URL=url, RRSI_API_KEY="k",
                 RRSI_RETRY_BACKOFF="0"):
            llm.generate("hi", json_only=True)
        with env(RRSI_BACKEND="openai", RRSI_BASE_URL=url, RRSI_API_KEY="k",
                 RRSI_RETRY_BACKOFF="0", RRSI_RESPONSE_FORMAT="json"):
            llm.generate("hi", json_only=True)
        assert "response_format" not in srv.seen[0]["body"]
        assert srv.seen[1]["body"]["response_format"] == {"type": "json_object"}


def test_ollama_style_empty_key_and_vertex_config_error():
    with serving([(200, _reply('{"ok": 1}'))]) as (url, srv):
        with env(RRSI_BACKEND="openai", RRSI_BASE_URL=url, RRSI_RETRY_BACKOFF="0"):
            assert json.loads(llm.generate("hi", json_only=True)) == {"ok": 1}
        assert srv.seen[0]["auth"] == "Bearer EMPTY"

    with env(RRSI_BACKEND="vertex", RRSI_RETRY_BACKOFF="0"):
        try:
            llm.generate("hi", max_retries=1)
        except RuntimeError as e:
            assert "RRSI_VERTEX_PROJECTS" in str(e)
        else:
            raise AssertionError("expected RuntimeError")


def test_models_are_listed_and_a_stale_model_is_flagged():
    """Model ids expire (`deepseek-chat` was retired in 2026 while
    `deepseek-v4-flash` became `deepseek-flash`), and a stale id only shows up as
    a 400 on the first paid call. One GET /models must answer it locally, and the
    CLI must say so when the configured id is not in the provider's list."""
    import subprocess
    root = str(Path(__file__).resolve().parent.parent)
    with serving([(200, {"choices": []})]) as (url, srv):
        with env(RRSI_BACKEND="openai", RRSI_BASE_URL=url, RRSI_API_KEY="k",
                 RRSI_SEARCH_MODEL="deepseek-chat"):
            ids = llm.list_models()
            assert ids == ["deepseek-flash", "deepseek-v4-pro"], ids
            assert srv.seen[-1]["path"].endswith("/models"), srv.seen[-1]
            assert srv.seen[-1]["auth"] == "Bearer k", srv.seen[-1]

            e = dict(os.environ)
            e.update({"RRSI_BACKEND": "openai", "RRSI_BASE_URL": url,
                      "RRSI_API_KEY": "k", "RRSI_SEARCH_MODEL": "deepseek-chat"})
            out = subprocess.run(
                [sys.executable, "-m", "rrsi.llm", "--models"], cwd=root, env=e,
                capture_output=True, text=True, encoding="utf-8",
                errors="replace")
            text = out.stdout + out.stderr
            assert "chat_urls" in text, text[:400]
            assert "deepseek-flash" in text, text[:400]
            assert "not in that list" in text, text[:600]


def test_the_served_model_is_read_from_the_reply():
    """The id you send is a request; `response.model` is the answer.

    A compatible endpoint can serve an alias, pin a different version, or route
    by load, and every per-token price quoted for a run belongs to the model
    that actually answered. So the reply's own field is recorded, must not be
    confused with the configured id, and must not survive into the next call.
    """
    import subprocess
    root = str(Path(__file__).resolve().parent.parent)
    replies = [(200, {"model": "served-x", "id": "chatcmpl-1",
                      "system_fingerprint": "fp_1",
                      "choices": [{"message": {"role": "assistant",
                                               "content": "OK"},
                                   "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 11, "completion_tokens": 2,
                                "completion_tokens_details":
                                    {"reasoning_tokens": 1},
                                "prompt_tokens_details":
                                    {"cached_tokens": 4},
                                "something_new": {"sub": 1}}}),
               (200, {"id": "chatcmpl-2",
                      "choices": [{"message": {"role": "assistant",
                                               "content": "OK"},
                                   "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 11, "completion_tokens": 2}})]
    with serving(replies) as (url, srv):
        with env(RRSI_BACKEND="openai", RRSI_BASE_URL=url, RRSI_API_KEY="k",
                 RRSI_SEARCH_MODEL="asked-x"):
            llm.generate("hi", max_retries=1, max_tokens=8)
            meta = llm.last_meta()
            assert meta["served"] == "served-x", meta
            assert meta["requested"] == "asked-x", meta
            assert meta["finish"] == "stop", meta
            assert meta["fp"] == "fp_1", meta
            assert meta["id"] == "chatcmpl-1", meta
            assert llm.last_usage()["input"] == 11, llm.last_usage()
            # The raw object keeps what the mapper drops: a breakdown under a
            # field nobody predicted must still be readable afterwards.
            raw = meta["usage_raw"]
            assert raw["completion_tokens_details"]["reasoning_tokens"] == 1, raw
            assert raw["something_new"] == {"sub": 1}, raw

            # A reply that omits `model` must leave nothing behind: reporting
            # the previous call's model for this one would be the same class of
            # error as reporting the requested id.
            llm.generate("hi", max_retries=1, max_tokens=8)
            meta = llm.last_meta() or {}
            assert "served" not in meta, meta
            assert meta["requested"] == "asked-x", meta
            assert meta["finish"] == "stop", meta

            e = dict(os.environ)
            e.update({"RRSI_BACKEND": "openai", "RRSI_BASE_URL": url,
                      "RRSI_API_KEY": "k", "RRSI_SEARCH_MODEL": "asked-x"})
            out = subprocess.run(
                [sys.executable, "-m", "rrsi.llm", "--ping"], cwd=root, env=e,
                capture_output=True, text=True, encoding="utf-8",
                errors="replace")
            text = out.stdout + out.stderr
            assert "asked" in text and "served" in text, text[:500]


if __name__ == "__main__":
    import inspect
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)
