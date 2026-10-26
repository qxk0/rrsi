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
"""The spend limit is enforced, not printed.

    python3 tests/test_cs_probe_budget.py

`domains/cs/probe.py` exists to answer one question ("does the scaffold still
help when a real model is behind the protocol") without the answer costing more
than the operator agreed to. That claim rests on three properties, and each one
is a place where the code could look correct and still spend money:

  1. the check runs BEFORE the request, so a refused attempt sends nothing;
  2. a refusal is not a transport error, so it is not retried -- the retry loop
     catches `Exception`, and six retries of a 429 would cost six calls;
  3. a stop does not become a trial. Recording a spend stop as a ticket scoring
     0 would manufacture evidence, and the file would then be reused on the next
     run as if it had been measured.

Verified against a fake /chat/completions endpoint that counts requests, because
the only trustworthy unit here is "how many HTTP requests left the process".
"""

import contextlib
import io
import itertools
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "domains" / "cs"))

from rrsi import llm                                            # noqa: E402
import policy as P                                              # noqa: E402
import probe                                                    # noqa: E402
import tasks as T                                               # noqa: E402
from world import World                                         # noqa: E402

_ENV = ("RRSI_BACKEND", "RRSI_SEARCH_MODEL", "RRSI_BASE_URL", "RRSI_BASE_URLS",
        "RRSI_API_KEY", "RRSI_API_KEYS", "RRSI_VERTEX_PROJECTS",
        "RRSI_VERTEX_REGION", "RRSI_MAX_TOKENS", "RRSI_TEMPERATURE",
        "RRSI_TIMEOUT", "RRSI_RESPONSE_FORMAT", "RRSI_RETRY_BACKOFF",
        "RRSI_TOKEN_FIELD", "RRSI_CS_POLICY", "RRSI_CS_MODEL",
        "RRSI_CS_RETRIES", "RRSI_CS_MAX_TOKENS", "RRSI_CS_TASKSET")

FAILED = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


@contextlib.contextmanager
def env(**kw):
    saved = {k: os.environ.get(k) for k in _ENV}
    try:
        for k in _ENV:
            os.environ.pop(k, None)
        os.environ["RRSI_RETRY_BACKOFF"] = "0"          # no sleeping in tests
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


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):                                        # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        self.server.seen.append(body)
        i = min(len(self.server.seen) - 1, len(self.server.replies) - 1)
        status, payload = self.server.replies[i]
        out = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


@contextlib.contextmanager
def serving(replies):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.seen, srv.replies = [], replies
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()


def _base(srv) -> str:
    return f"http://127.0.0.1:{srv.server_address[1]}/v1"


def _ok(content="好的"):
    return (200, {"choices": [{"message": {"role": "assistant",
                                          "content": content},
                              "finish_reason": "stop"}],
                  "usage": {"prompt_tokens": 900, "completion_tokens": 20}})


def _act(brain=None, text="帮我查一下订单 O1001 到哪了。", system="S"):
    return (brain or P.LLMPolicy(T.SESSION)).act(
        text, [], tools=World().schema(), system=system)


# --------------------------------------------------------------- the guard --
def test_a_refused_attempt_sends_nothing():
    """max_calls=0: the very first request must be refused by the guard, and the
    server must see zero requests. This is the property the whole probe rests
    on -- if the guard ran after the request, the report would be an obituary."""
    with serving([_ok() for _ in range(4)]) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
        led = probe.Ledger(max_calls=0, max_tokens=10 ** 9)
        llm.set_guard(led.guard)
        try:
            _act()
            raised = None
        except Exception as e:                                # noqa: BLE001
            raised = e
        finally:
            llm.set_guard(None)
        check("guard: the first request is refused", isinstance(
            raised, llm.BudgetExceeded), type(raised).__name__)
        check("guard: nothing reached the endpoint", srv.seen == [],
              f"{len(srv.seen)} request(s)")
        check("guard: the message says which limit", "call limit" in str(raised),
              str(raised)[:70])
        check("guard: a refusal is not a PolicyError, so the caller can tell "
              "them apart", not isinstance(raised, P.PolicyError))


def test_a_refusal_is_consulted_once_and_not_retried():
    """The retry loop catches `Exception`. If the guard sat inside it, a budget
    refusal would be retried as if it were a flaky endpoint: six sleeps, six
    consultations, and -- with a guard that allowed the first N -- six purchases.
    """
    seen = []
    with serving([_ok() for _ in range(4)]) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
        led = probe.Ledger(max_calls=0, max_tokens=10 ** 9)

        def counting(info):
            seen.append(info)
            led.guard(info)

        llm.set_guard(counting)
        t0 = time.monotonic()
        try:
            _act(P.LLMPolicy(T.SESSION, retries=6))
        except llm.BudgetExceeded:
            pass
        finally:
            llm.set_guard(None)
        elapsed = time.monotonic() - t0
        check("retry: the guard is consulted exactly once, not six times",
              len(seen) == 1, f"{len(seen)} consultation(s)")
        check("retry: still zero requests", srv.seen == [], str(len(srv.seen)))
        check("retry: no backoff sleep happened", elapsed < 1.0, f"{elapsed:.2f}s")


def test_the_call_cap_stops_at_the_cap():
    """A cap of 2 means two requests, then a stop -- not two, then three."""
    replies = [_ok(json.dumps({"final": "第一次"})),
               _ok(json.dumps({"final": "第二次"})),
               _ok(json.dumps({"final": "第三次"}))]
    with serving(replies) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
        led = probe.Ledger(max_calls=2, max_tokens=10 ** 9)
        llm.set_guard(led.guard)
        outcomes = []
        try:
            for _ in range(3):
                try:
                    outcomes.append(_act())
                except llm.BudgetExceeded:
                    outcomes.append("refused")
        finally:
            llm.set_guard(None)
        check("cap: two calls allowed, the third refused",
              outcomes == [{"final": "第一次"}, {"final": "第二次"}, "refused"],
              str(outcomes))
        check("cap: exactly two requests left the process",
              len(srv.seen) == 2, str(len(srv.seen)))
        check("cap: the ledger agrees", led.calls == 2, str(led.calls))


def test_the_token_cap_uses_the_number_the_request_carries():
    """The estimate is only meaningful if the `max_tokens` it charges is the one
    the payload actually sends. Charging a small number while sending a large one
    is how a budget silently overruns."""
    seen = {}
    with serving([_ok(json.dumps({"final": "好"}))]) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
        llm.set_guard(lambda info: seen.update(info))
        try:
            brain = P.LLMPolicy(T.SESSION)
            _act(brain)
        finally:
            llm.set_guard(None)
        check("cost: the guard sees the request's own max_tokens",
              seen.get("max_tokens") == srv.seen[0].get("max_tokens"),
              f"guard={seen.get('max_tokens')} wire={srv.seen[0].get('max_tokens')}")
        check("cost: the policy asks for a small action budget, not the 20k "
              "search default", srv.seen[0].get("max_tokens") == 512,
              str(srv.seen[0].get("max_tokens")))
        check("cost: temperature is pinned to 0", srv.seen[0].get("temperature") == 0.0)


def test_the_token_cap_is_checked_before_the_request_and_is_conservative():
    """Measure one call's pessimistic cost, then show that a budget one token
    below it refuses *without sending*, and a budget at it allows exactly one
    request. That is the difference between a cap and a warning."""
    with serving([_ok(json.dumps({"final": "好"})) for _ in range(4)]) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
        info = {}
        llm.set_guard(lambda i: info.update(i))
        try:
            _act()
        finally:
            llm.set_guard(None)
        one = (probe.est_tokens(info["system"]) + probe.est_tokens(info["prompt"])
               + info["max_tokens"])

        before = len(srv.seen)
        led = probe.Ledger(max_calls=100, max_tokens=int(one) - 1)
        llm.set_guard(led.guard)
        try:
            _act()
            raised = None
        except Exception as e:                                # noqa: BLE001
            raised = e
        finally:
            llm.set_guard(None)
        check("budget: one token short refuses before sending",
              isinstance(raised, llm.BudgetExceeded)
              and len(srv.seen) == before, f"{len(srv.seen) - before} request(s)")
        check("budget: the refusal names the token limit",
              "token limit" in str(raised), str(raised)[:70])

        led = probe.Ledger(max_calls=100, max_tokens=int(one) + 1)
        llm.set_guard(led.guard)
        try:
            _act()
        finally:
            llm.set_guard(None)
        check("budget: the same budget exactly covers one call",
              len(srv.seen) == before + 1, str(len(srv.seen) - before))

        check("budget: the estimate charges full max_tokens of output, so it can "
              "only stop early", led.est <= info["max_tokens"] * 2 + 1,
              f"est={led.est:.0f}")


def test_a_429_costs_exactly_one_call():
    """`retries=1` is the default for a reason: a probe that retries a rate limit
    six times spends six times what it reports. The knob still works, but the
    default must be the cheap one, and one failure must be one call."""
    with serving([(429, {"error": "rate limited"})] * 8) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
        try:
            _act()
            raised = None
        except Exception as e:                                # noqa: BLE001
            raised = e
        check("429: the default budget is one attempt",
              P.LLMPolicy(T.SESSION).retries == 1)
        check("429: a policy failure surfaces as PolicyError",
              isinstance(raised, P.PolicyError), type(raised).__name__)
        check("429: exactly one request was sent", len(srv.seen) == 1,
              str(len(srv.seen)))
        check("429: the status code is kept", "429" in str(raised), str(raised)[:70])

    with serving([(429, {"error": "rate limited"})] * 8) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
        try:
            _act(P.LLMPolicy(T.SESSION, retries=3))
        except P.PolicyError:
            pass
        check("429: retries=3 sends three, which is why the probe uses one",
              len(srv.seen) == 3, str(len(srv.seen)))


def test_the_env_knobs_reach_the_policy():
    """`RRSI_CS_MAX_TOKENS` and `RRSI_CS_RETRIES` are what the operator sets;
    `build()` is what the adapter calls. A knob that stops at build() would let a
    run inherit the 20k search default and bill it per decision."""
    with env(RRSI_CS_POLICY="llm", RRSI_CS_MAX_TOKENS=64, RRSI_CS_RETRIES=2):
        b = P.build(session=T.SESSION)
        check("knobs: max_tokens reaches the policy", b.max_tokens == 64,
              str(b.max_tokens))
        check("knobs: retries reaches the policy", b.retries == 2, str(b.retries))
    with env(RRSI_CS_POLICY="llm"):
        b = P.build(session=T.SESSION)
        check("knobs: the defaults are the cheap ones",
              (b.max_tokens, b.retries) == (512, 1), str((b.max_tokens, b.retries)))
        check("knobs: build(session) positionally is a session, not a name",
              P.build(T.SESSION).name == "llm")


# -------------------------------------------------------------- the domain --
def test_a_spend_stop_does_not_become_a_zero_trial():
    """A budget stop inside `Domain.run` used to be caught by the same
    `except Exception` that records a crashed harness, i.e. written to disk as a
    ticket that failed. Two things went wrong with that: the report gained a
    fabricated 0, and the next run found the file, called it resume-safe, and
    never measured the ticket at all."""
    calls = [{"tool": "get_order", "args": {"order_id": "O1001"}},
             {"final": "订单 O1001 已签收。"}]
    with serving([_ok(json.dumps(c)) for c in calls]) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake",
             RRSI_CS_POLICY="llm", RRSI_CS_TASKSET="legacy"):
        from rrsi.domain import load_domain
        dom = load_domain("cs")
        tmp = Path(tempfile.mkdtemp(prefix="probe_budget_"))
        # One call allowed; this ticket needs two decisions, so the stop lands
        # in the middle of the episode with a real bill already on the meter.
        led = probe.Ledger(max_calls=1, max_tokens=10 ** 9)
        llm.set_guard(led.guard)
        try:
            dom.run(ROOT, tmp, "budgettest", ["cs-order-status"], 1)
            raised = None
        except Exception as e:                                # noqa: BLE001
            raised = e
        finally:
            llm.set_guard(None)
        trial = tmp / "jobs" / "budgettest" / "cs-order-status" / "t0.json"
        bill = getattr(raised, "policy_spent", None) or {}
        check("domain: the stop propagates out of run()",
              isinstance(raised, llm.BudgetExceeded), type(raised).__name__)
        check("domain: no trial file was written for the interrupted ticket",
              not trial.exists())
        check("domain: exactly the allowed call was sent", len(srv.seen) == 1,
              str(len(srv.seen)))
        check("domain: the bill so far travels with the exception",
              bill.get("calls") == 1 and bill.get("input") == 900, str(bill))
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------- the entry --
def _run_probe(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    saved = sys.argv
    sys.argv = ["probe.py"] + argv
    try:
        with contextlib.redirect_stdout(buf):
            code = probe.main()
    finally:
        sys.argv = saved
    return code, buf.getvalue()


def test_the_entry_point_refuses_before_it_spends():
    """The three refusals that must happen on the command line, without a key,
    without a request, and with a non-zero exit code so a shell script stops."""
    with env():
        code, out = _run_probe(["--dry-run", "--max-tokens", "1000"])
        check("entry: a budget below 3x the measured floor exits 3", code == 3,
              f"exit={code}")
        check("entry: it says why", "refusing to start" in out, out[:90].strip())

    with env():
        code, out = _run_probe([])
        check("entry: a real run without --confirm exits 3", code == 3,
              f"exit={code}")
        check("entry: it says why", "refusing to spend" in out, out[:90].strip())
        check("entry: nothing was installed on the llm module",
              llm._guard is None)


def test_a_dry_run_measures_the_pipeline_for_free():
    """The whole path -- git worktree, harness, world, graders, report -- on two
    tickets with the scripted brain. Exit 0 means the probe is wired correctly;
    the paid run then differs only in who answers."""
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("dry run: skipped (run `python3 domains/cs/run_demo.py` first)",
              True)
        return
    with env():
        code, out = _run_probe(["--dry-run", "--limit", "2"])
    check("dry run: exits 0", code == 0, f"exit={code}")
    check("dry run: both arms ran", "[H_0]" in out and "[H_evo]" in out)
    check("dry run: the paired table is printed", "paired per ticket" in out)
    check("dry run: six metrics are in the table",
          all(h in out for h in ("S", "tool_ok", "forbid", "decide",
                                 "in_tok", "out_tok")))
    check("dry run: no guard is left installed", llm._guard is None)
    check("dry run: it reports spending nothing", "spend: none" in out, out[-160:])


def test_the_paid_path_runs_end_to_end_against_a_local_endpoint():
    """The paid path with the guard installed, a real HTTP client, real `usage`
    accounting and the real report -- pointed at localhost instead of a provider.

    This is the last gap between "the guard works in isolation" and "a paid run
    is a known quantity": it proves the number in the report is the number the
    endpoint reported, not the number the harness declared.
    """
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("paid path: skipped (run `python3 domains/cs/run_demo.py` first)",
              True)
        return
    reply = _ok(json.dumps({"final": "订单 O1001 当前状态：已签收。"}))
    argv = ["--limit", "1", "--confirm", "--max-calls", "10",
            "--max-tokens", "60000"]
    # A fresh model name per invocation: trial files are keyed by the model, so a
    # fixed name would make the *second* run of this test reuse the first run's
    # trials and assert 0 requests. That is the resume behaviour working, but it
    # makes the test pass or fail depending on history.
    tag = f"localtest-{os.getpid()}-{int(time.time()) % 100000}"
    with serving([reply] * 8) as srv:
        with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                 RRSI_API_KEY="x", RRSI_SEARCH_MODEL=tag):
            code, out = _run_probe(argv)
            check("paid path: exits 0", code == 0, f"exit={code}\n{out[-200:]}")
            check("paid path: one ticket per arm, so two requests",
                  len(srv.seen) == 2, str(len(srv.seen)))
            check("paid path: no guard is left installed", llm._guard is None)
            check("paid path: the report bills the endpoint's usage, not the "
                  "harness's own declaration", "in 1,800 out 40" in out,
                  out[-200:])
            check("paid path: the cap is printed next to the spend",
                  "cap 10 calls" in out, out[-200:])

            # Same tickets, same model: nothing may be sent again, and the report
            # has to say so rather than claim a fresh measurement.
            code2, out2 = _run_probe(argv)
            check("resume: a repeated run sends nothing",
                  len(srv.seen) == 2, str(len(srv.seen)))
            check("resume: it says the trials were reused",
                  "2 trial(s) reused" in out2, out2[-200:])

            # A different model must NOT reuse them: the trial files are keyed by
            # the measurement, and a model is part of the measurement. Without
            # this, a second provider would silently report the first one's
            # numbers under its own name.
            os.environ["RRSI_SEARCH_MODEL"] = tag + "-b"
            code3, out3 = _run_probe(argv)
            check("isolation: a different model measures again",
                  len(srv.seen) == 4, str(len(srv.seen)))
            check("isolation: and does not call it reused",
                  "reused" not in out3, out3[-200:])


def test_no_network_was_needed():
    check("offline: no RRSI_* variables survive the tests",
          not [k for k in os.environ if k.startswith("RRSI_")])


def main() -> int:
    print("probe spend guard (offline, request-counting fake endpoint)")
    llm._rr = itertools.count(0)
    for fn in (test_a_refused_attempt_sends_nothing,
               test_a_refusal_is_consulted_once_and_not_retried,
               test_the_call_cap_stops_at_the_cap,
               test_the_token_cap_uses_the_number_the_request_carries,
               test_the_token_cap_is_checked_before_the_request_and_is_conservative,
               test_a_429_costs_exactly_one_call,
               test_the_env_knobs_reach_the_policy,
               test_a_spend_stop_does_not_become_a_zero_trial,
               test_the_entry_point_refuses_before_it_spends,
               test_a_dry_run_measures_the_pipeline_for_free,
               test_the_paid_path_runs_end_to_end_against_a_local_endpoint,
               test_no_network_was_needed):
        print(f"\n{fn.__name__}")
        fn()
    print()
    if FAILED:
        print(f"{len(FAILED)} failed: {', '.join(FAILED)}")
        return 1
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
