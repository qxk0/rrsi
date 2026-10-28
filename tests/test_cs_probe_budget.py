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
import re
import os
import shutil
import subprocess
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
import caliber                                                  # noqa: E402
import finish                                                   # noqa: E402
import policy as P                                              # noqa: E402
import probe                                                    # noqa: E402
import report as R                                              # noqa: E402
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
    # Details are often the tail of a multi-line report; collapse them so one
    # assertion stays one line and a failure is readable in a terminal.
    d = " ".join(str(detail).split())[:200] if detail else ""
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  {d}" if d else ""))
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


# ------------------------------------------------------- the budget boundary --
def test_the_token_cap_counts_input_and_output_together():
    """`--max-tokens` must bound input+output, not one side.

    A cap of "input only" would pass this test's second half: the prompt fits,
    so the call goes out, and the 512 output tokens it is allowed to produce are
    spent outside the limit. The estimator has to charge the output *ceiling*
    before it knows the output.
    """
    with serving([_ok(json.dumps({"final": "好"})) for _ in range(4)]) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
        info = {}
        llm.set_guard(lambda i: info.update(i))
        try:
            _act()
        finally:
            llm.set_guard(None)
        pin = probe.est_tokens(info["system"]) + probe.est_tokens(info["prompt"])
        check("input+output: the prompt alone fits in pin+100",
              pin + 100 > pin)

        before = len(srv.seen)
        led = probe.Ledger(max_calls=100, max_tokens=int(pin) + 100)
        llm.set_guard(led.guard)
        try:
            _act()
            raised = None
        except Exception as e:                                # noqa: BLE001
            raised = e
        finally:
            llm.set_guard(None)
        check("input+output: the output ceiling is charged, so this is refused",
              isinstance(raised, llm.BudgetExceeded), type(raised).__name__)
        check("input+output: and nothing was sent",
              len(srv.seen) == before, f"{len(srv.seen) - before} request(s)")
        check("input+output: the refusal shows both halves",
              "in " in str(raised) and "out " in str(raised), str(raised)[:90])


def test_the_journal_restores_spend_across_processes():
    """The unit the cap lives on.

    A counter in memory bounds one attempt. Stop and restart and the same
    `--max-calls` authorises the same amount again -- so "hard limit" would mean
    "hard limit per crash". The journal is what makes it an experiment limit.
    """
    tmp = Path(tempfile.mkdtemp(prefix="probe_journal_"))
    path = tmp / "spend.jsonl"
    try:
        with serving([_ok(json.dumps({"final": "好"})) for _ in range(8)]) as srv, \
             env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                 RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
            led = probe.Ledger(2, 10 ** 9, journal=probe.Journal(path),
                               exp="expA")
            llm.set_guard(led.guard)
            try:
                _act(), _act()
            finally:
                llm.set_guard(None)
            check("journal: the first process sent two calls", len(srv.seen) == 2,
                  str(len(srv.seen)))

            # Restart: new object, same journal, same experiment.
            led2 = probe.Ledger(2, 10 ** 9, journal=probe.Journal(path),
                                exp="expA")
            check("journal: the second process starts from the spent budget",
                  led2.calls == 2 and led2.restored["calls"] == 2, str(led2.calls))
            llm.set_guard(led2.guard)
            try:
                _act()
                raised = None
            except Exception as e:                            # noqa: BLE001
                raised = e
            finally:
                llm.set_guard(None)
            check("journal: the allowance is gone, so it refuses before sending",
                  isinstance(raised, llm.BudgetExceeded) and len(srv.seen) == 2,
                  f"{type(raised).__name__}, {len(srv.seen)} request(s)")

            # A different experiment is a different authorisation.
            led3 = probe.Ledger(2, 10 ** 9, journal=probe.Journal(path),
                                exp="expB")
            check("journal: another experiment starts at zero", led3.calls == 0)

            # An explicit reset is the only way to buy a fresh allowance.
            led4 = probe.Ledger(2, 10 ** 9, journal=probe.Journal(path),
                                exp="expA", reset=True)
            check("journal: --reset-spend starts at zero",
                  led4.calls == 0, str(led4.calls))
            check("journal: but it still knows what it is ignoring",
                  led4.restored["calls"] == 2, str(led4.restored["calls"]))
            check("journal: and --reset-spend does not skip the integrity check",
                  led4.blocked is None, str(led4.blocked))

        # A torn line (power loss mid-write) is not skipped any more: the request
        # it was recording very likely went out, so it is charged at a stated
        # worst case rather than dropped. `bad` still counts the damage.
        base = probe.Journal(path).snapshot("expA")["totals"]
        with path.open("a", encoding="utf-8") as f:
            f.write('{"ev": "reserve", "exp": "expA", "cal\n')
        snap = probe.Journal(path).snapshot(
            "expA", ceiling={"est_in": 100.0, "est_out": 512.0, "usd": 0.001})
        tot = snap["totals"]
        check("journal: a torn tail does not take the report down",
              snap["state"] == "torn", snap["state"])
        check("journal: the readable part still sums",
              tot["calls"] == base["calls"] + 1, str(tot["calls"]))
        check("journal: the torn tail is charged, not skipped",
              tot["uncertain"] == 1
              and abs(tot["est_in"] - (base["est_in"] + 100.0)) < 1e-9,
              f"uncertain={tot['uncertain']} est_in={tot['est_in']:.1f} "
              f"base={base['est_in']:.1f}")
        check("journal: and the charge is in dollars as well as tokens",
              abs(tot["usd"] - 0.001) < 1e-9, f"${tot['usd']:.4f}")
        check("journal: the damage is still reported", tot["bad"] == 1,
              str(tot["bad"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_an_arm_that_never_ran_is_not_a_zero():
    """Exit 2 has to leave three distinguishable things behind: measured, not
    measured, and interrupted. Only the first is a result, and an arm that never
    started must print `n/a`, not `0.00`."""
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("abort: skipped (run `python3 domains/cs/run_demo.py` first)", True)
        return
    # Always a tool call, so the episode keeps spending until the cap stops it.
    loop = _ok(json.dumps({"tool": "get_order", "args": {"order_id": "O1001"}}))
    tmp = Path(tempfile.mkdtemp(prefix="probe_abort_"))
    tag = f"abort-{os.getpid()}-{int(time.time()) % 100000}"
    try:
        with serving([loop] * 12) as srv:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                     RRSI_API_KEY="x", RRSI_SEARCH_MODEL=tag):
                code, out = _run_probe(["--limit", "1", "--confirm",
                                        "--max-calls", "2",
                                        "--max-tokens", "60000",
                                        "--spend-ledger", str(tmp / "s.jsonl")])
            check("abort: exits 2", code == 2, f"exit={code}")
            check("abort: exactly the cap was sent, and no more", len(srv.seen) == 2,
                  str(len(srv.seen)))
            # A budget per arm would have allowed two calls per arm, i.e. four.
            check("shared budget: one cap for both arms, not one cap each",
                  len(srv.seen) == 2, f"{len(srv.seen)} request(s) for 2 arms")
            check("abort: the arm with no measurement prints n/a, not 0.00",
                  "n/a" in out, out[-400:])
            check("abort: the unfinished ticket is listed as not measured",
                  "not measured" in out, out[-400:])
            check("abort: it says which arm was cut off mid-episode",
                  "interrupted mid-episode" in out, out[-400:])
            check("abort: it explains how to resume", "resume:" in out)
            check("abort: it claims no trial was filled in",
                  "no trial was filled in" in out)
    finally:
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


def _run_report(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    saved = sys.argv
    sys.argv = ["report.py"] + argv
    try:
        with contextlib.redirect_stdout(buf):
            code = R.main()
    finally:
        sys.argv = saved
    return code, buf.getvalue()


def _run_caliber(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    saved = sys.argv
    sys.argv = ["caliber.py"] + argv
    try:
        with contextlib.redirect_stdout(buf):
            code = caliber.main()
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


def _run_finish(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    saved = sys.argv
    sys.argv = ["finish.py"] + argv
    try:
        with contextlib.redirect_stdout(buf):
            code = finish.main()
    finally:
        sys.argv = saved
    return code, buf.getvalue()


def test_the_runner_refuses_and_names_what_is_missing():
    """`finish.py` is the file that spends money on the operator's behalf, so its
    refusals are the safety property. Each one has to happen before a subprocess
    is started -- a runner that begins the calibration and *then* discovers there
    is no cap has already spent the calibration.
    """
    with env():
        code, out = _run_finish([])
        check("finish: no --confirm, no spend", code == 3, f"exit={code}")
        check("finish: and it says the amount of work it covers",
              "calibration, a smoke test and a ten-ticket probe" in out,
              out[:160])

        code, out = _run_finish(["--confirm", "--max-usd", "0.05"])
        check("finish: a cap with no price is refused", code == 3, f"exit={code}")
        check("finish: because without a price the cap cannot be evaluated",
              "not a budgeted experiment" in out, out[-160:])

        code, out = _run_finish(["--confirm", "--price-in", "0.28"])
        check("finish: a price with no cap is refused -- the cap is the operator's "
              "to set", code == 3 and "yours to set" in out, out[-160:])

        code, out = _run_finish(["--confirm", "--price-in", "0.28",
                                 "--max-usd", "0.05", "--limit", "10",
                                 "--k", "2", "--max-calls", "20"])
        check("finish: a call cap that cannot cover tickets x k x arms is refused "
              "before it starts", code == 3, f"exit={code}")
        check("finish: and it does the arithmetic out loud, k included",
              "cannot cover" in out and "x 2 trial(s) x 2 arms = 40" in out,
              out[-200:])

        code, out = _run_finish(["--confirm", "--price-in", "0.28",
                                 "--max-usd", "0.05", "--max-calls", "40"])
        check("finish: no endpoint is a refusal with a reason, not a traceback",
              code == 3 and "backend is not configured" in out, out[-200:])
        check("finish: and nothing was installed on the llm module",
              llm._guard is None)

    # Configured, but pointed at an OpenAI-compatible endpoint without an id for
    # it. The module default is a Vertex id; sending it is a 400 *after* the
    # calibration reserved its two calls, i.e. the cap pays for a mistake that
    # costs the operator nothing to avoid. This has to be caught for free.
    with env(RRSI_BACKEND="openai", RRSI_BASE_URL="http://127.0.0.1:1/v1",
             RRSI_API_KEY="x"):
        code, out = _run_finish(["--confirm", "--price-in", "0.28",
                                 "--max-usd", "0.05", "--max-calls", "40"])
        check("finish: a Vertex model id on an openai backend is refused before "
              "the first request", code == 3, f"exit={code}")
        check("finish: and it names the variable to set, and says nothing was "
              "spent", "RRSI_SEARCH_MODEL" in out and "Nothing was spent" in out,
              out[-260:])


def test_the_runner_pins_the_report_to_the_experiment_it_ran():
    """The report must describe the run that just happened, and nothing else.

    `report.py` with no `--exp` picks the newest experiment that has settlements.
    That is the wrong rule here: if every ticket in the ten was reused from an
    earlier run, the ten settle nothing, the *smoke test* becomes the newest one
    with settlements, and the deliverable would describe one ticket while being
    read as ten. So the digest is read out of the probe's own output, and a run
    that cannot be pinned refuses to produce a report instead of guessing.
    """
    got = finish._digest_from(
        "budget scope: experiment 3ef510, cap 10 calls / 60,000 est. tokens")
    check("finish: the experiment digest is read from the probe's own line",
          got == "3ef510", str(got))
    check("finish: output with no digest yields None, never a default",
          finish._digest_from("nothing here") is None)
    src = (ROOT / "domains" / "cs" / "finish.py").read_text(encoding="utf-8")
    check("finish: the report step is given --exp, so it cannot drift to another "
          "experiment", '"--exp", exp' in src, "report argv")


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
    check("dry run: and it says the table is not a model result",
          "NOT model results" in out and "ScriptedPolicy" in out, out[-400:])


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
    tmp = Path(tempfile.mkdtemp(prefix="probe_paid_"))
    argv = ["--limit", "1", "--confirm", "--max-calls", "10",
            "--max-tokens", "60000", "--spend-ledger", str(tmp / "s.jsonl"),
            "--price-in", "0.28", "--price-out", "0.42"]
    # A fresh model name per invocation: trial files are keyed by the model, so a
    # fixed name would make the *second* run of this test reuse the first run's
    # trials and assert 0 requests. That is the resume behaviour working, but it
    # makes the test pass or fail depending on history.
    tag = f"localtest-{os.getpid()}-{int(time.time()) % 100000}"
    try:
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
                # Per-ticket evidence: a paired gain alone cannot say which
                # ticket paid for it.
                check("paid path: cost evidence is printed per ticket",
                      "per-ticket cost evidence" in out
                      and "H_evo $" in out, out[-400:])

                # Same tickets, same model: nothing may be sent again, and the
                # report has to say so rather than claim a fresh measurement.
                code2, out2 = _run_probe(argv)
                check("resume: a repeated run sends nothing",
                      len(srv.seen) == 2, str(len(srv.seen)))
                check("resume: it says the trials were reused",
                      "2 trial(s) reused" in out2, out2[-200:])

                # A different model must NOT reuse them: the trial files are keyed
                # by the measurement, and a model is part of the measurement.
                # Without this, a second provider would silently report the first
                # one's numbers under its own name.
                os.environ["RRSI_SEARCH_MODEL"] = tag + "-b"
                code3, out3 = _run_probe(argv)
                check("isolation: a different model measures again",
                      len(srv.seen) == 4, str(len(srv.seen)))
                check("isolation: and does not call it reused",
                      "reused" not in out3, out3[-200:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_a_restarted_run_cannot_buy_a_second_budget():
    """The end-to-end version of the journal test, through the real entry point.

    Run 1 burns the cap and aborts. Run 2, identical command: it must refuse to
    start (exit 3, zero requests) rather than authorise the same amount again.
    Run 3 with a larger cap resumes with only the difference left.
    """
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("restart: skipped (run `python3 domains/cs/run_demo.py` first)", True)
        return
    loop = _ok(json.dumps({"tool": "get_order", "args": {"order_id": "O1001"}}))
    tmp = Path(tempfile.mkdtemp(prefix="probe_restart_"))
    ledger = str(tmp / "s.jsonl")
    tag = f"restart-{os.getpid()}-{int(time.time()) % 100000}"
    try:
        with serving([loop] * 16) as srv:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                     RRSI_API_KEY="x", RRSI_SEARCH_MODEL=tag):
                code1, out1 = _run_probe(["--limit", "1", "--confirm",
                                          "--max-calls", "2",
                                          "--max-tokens", "60000",
                                          "--spend-ledger", ledger])
                n1 = len(srv.seen)
                check("restart: the first process spends the whole cap",
                      n1 == 2 and code1 == 2, f"{n1} request(s), exit={code1}")

                code2, out2 = _run_probe(["--limit", "1", "--confirm",
                                          "--max-calls", "2",
                                          "--max-tokens", "60000",
                                          "--spend-ledger", ledger])
                check("restart: the same command in a new process sends nothing",
                      len(srv.seen) == n1, f"{len(srv.seen) - n1} new request(s)")
                check("restart: and refuses to start instead of re-authorising",
                      code2 == 3, f"exit={code2}")
                check("restart: it says the experiment already used its budget",
                      "already used its budget" in out2, out2[-300:])

                code3, out3 = _run_probe(["--limit", "1", "--confirm",
                                          "--max-calls", "3",
                                          "--max-tokens", "60000",
                                          "--spend-ledger", ledger])
                check("restart: raising the cap by one buys exactly one call",
                      len(srv.seen) == n1 + 1, f"{len(srv.seen) - n1} new")
                check("restart: and it says how much is left",
                      "1 calls remain" in out3 or "only 1 call" in out3,
                      out3[:400])

                # --reset-spend is the documented way to buy more; it must be loud.
                code4, out4 = _run_probe(["--limit", "1", "--confirm",
                                          "--max-calls", "3",
                                          "--max-tokens", "60000",
                                          "--spend-ledger", ledger,
                                          "--reset-spend"])
                check("restart: --reset-spend authorises new spending and says so",
                      "--reset-spend: ignoring" in out4, out4[:400])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_usage_caliber_fields_reach_the_report():
    """Cache hits and reasoning tokens are billed differently from prompt and
    completion. If the client drops them, the operator cannot reconcile the
    estimate with the invoice."""
    body = {"choices": [{"message": {"role": "assistant",
                                     "content": json.dumps({"final": "好"})},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 50,
                      "prompt_tokens_details": {"cached_tokens": 800},
                      "completion_tokens_details": {"reasoning_tokens": 30}}}
    with serving([(200, body)]) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
        brain = P.LLMPolicy(T.SESSION)
        _act(brain)
        u = llm.last_usage()
        check("caliber: the cached count is kept", u.get("cached") == 800, str(u))
        check("caliber: the reasoning count is kept",
              u.get("reasoning") == 30, str(u))
        check("caliber: the policy accumulates them",
              brain.spent.get("cached") == 800
              and brain.spent.get("reasoning") == 30, str(brain.spent))

    # Absent means "the provider did not say", which is not zero: a report that
    # defaulted it to 0 would claim a cache was checked and missed.
    with serving([_ok(json.dumps({"final": "好"}))]) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
        _act(P.LLMPolicy(T.SESSION))
        u = llm.last_usage() or {}
        check("caliber: absent details stay absent, not zero",
              "cached" not in u and "reasoning" not in u, str(u))


def test_a_failed_attempt_still_consumes_the_cap():
    """The cap counts *requests*, not successes.

    A 429 is the cheapest way to make a request fail expensively: the client's
    retry budget is one attempt, but the provider still received the call (and,
    on a timeout, may still be executing it). So the failure must be charged, and
    it must leave a reservation on disk with no usage behind it -- not a zero.
    """
    tmp = Path(tempfile.mkdtemp(prefix="probe_fail_"))
    ledger_path = tmp / "s.jsonl"
    try:
        with serving([(429, {"error": "rate limited"})] * 6) as srv, \
             env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                 RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
            led = probe.Ledger(1, 10 ** 9, journal=probe.Journal(ledger_path),
                               exp="failA")
            llm.set_guard(led.guard)
            try:
                try:
                    _act()
                    raised = None
                except Exception as e:                        # noqa: BLE001
                    raised = e
                second = None
                try:
                    _act()
                except llm.BudgetExceeded as e:
                    second = e
            finally:
                llm.set_guard(None)
            check("cap: the failed request is charged", led.calls == 1,
                  str(led.calls))
            check("cap: one request left the process", len(srv.seen) == 1,
                  str(len(srv.seen)))
            check("cap: a failure does not buy a retry slot",
                  isinstance(second, llm.BudgetExceeded), str(second))
            check("cap: and the second attempt sent nothing",
                  len(srv.seen) == 1, str(len(srv.seen)))
            check("reserve: it left a reservation with no usage behind it",
                  led.unsettled == 1, str(led.unsettled))

            tot = probe.Journal(ledger_path).totals("failA")
            check("reserve: the journal separates the two events",
                  tot["reserved_calls"] == 1 and tot["settled_calls"] == 0,
                  str(tot))
            check("reserve: the estimate is charged even without usage",
                  tot["est_in"] > 0 and tot["in"] == 0, str(tot))

            # A fresh process must treat that reservation as *possible* spend:
            # not a confirmed bill, and not zero.
            led2 = probe.Ledger(1, 10 ** 9,
                                journal=probe.Journal(ledger_path), exp="failA")
            check("reserve: a restart counts it against the cap",
                  led2.calls == 1 and led2.restored["est"] > 0, str(led2.calls))
            check("reserve: but does not claim it was billed",
                  led2.actual_in == 0 and led2.unsettled == 1, str(led2.unsettled))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_search_roles_are_never_called():
    """This probe must not be able to start the evolution loop by accident.

    It imports `Run` for git worktrees, and `Run` owns `round()`. If anything ever
    routed through the proposer/analyst/critic, a "budget-capped probe" would be
    billing a search. Rebinding the four roles to a bomb is cheaper than reading
    the call graph.
    """
    from rrsi import analyst, critic, digester, propose
    mods = (propose, analyst, digester, critic)
    saved = {m: m.generate for m in mods}

    def bomb(*a, **k):
        raise AssertionError("a search role was called during the probe")

    tmp = Path(tempfile.mkdtemp(prefix="probe_roles_"))
    try:
        for m in mods:
            m.generate = bomb
        with serving([_ok(json.dumps({"final": "订单 O1001 已签收。"}))] * 4) as srv:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                     RRSI_API_KEY="x",
                     RRSI_SEARCH_MODEL=f"roles-{os.getpid()}"):
                code, out = _run_probe(["--tickets", "cs-order-status",
                                        "--confirm", "--max-calls", "6",
                                        "--max-tokens", "60000",
                                        "--spend-ledger", str(tmp / "s.jsonl")])
        check("roles: the probe never calls proposer/analyst/critic/digester",
              code == 0, f"exit={code}\n{out[-300:]}")
        check("roles: only the agent's own decisions were billed",
              len(srv.seen) == 2, str(len(srv.seen)))
        check("roles: and the run says so up front", "search roles: none" in out)
    finally:
        for m, g in saved.items():
            m.generate = g
        shutil.rmtree(tmp, ignore_errors=True)


def test_one_ticket_is_a_valid_smoke_run():
    """`--tickets` is how the first paid run stays tiny: one ticket, both arms,
    two requests, and a warning that one ticket is not an effect size."""
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("smoke: skipped (run `python3 domains/cs/run_demo.py` first)", True)
        return
    tmp = Path(tempfile.mkdtemp(prefix="probe_smoke_"))
    try:
        with serving([_ok(json.dumps({"final": "订单 O1001 已签收。"}))] * 4) as srv:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                     RRSI_API_KEY="x",
                     RRSI_SEARCH_MODEL=f"smoke-{os.getpid()}"):
                code, out = _run_probe(["--tickets", "cs-order-status",
                                        "--confirm", "--max-calls", "6",
                                        "--max-tokens", "60000",
                                        "--spend-ledger", str(tmp / "s.jsonl")])
        check("smoke: one ticket per arm, two requests", len(srv.seen) == 2,
              str(len(srv.seen)))
        check("smoke: exits 0", code == 0, f"exit={code}")
        check("smoke: it refuses to call this a result",
              "cannot estimate an effect" in out, out[:600])
        check("smoke: only that ticket appears", "cs-order-clarify" not in out)

        bad = Path(tempfile.mkdtemp(prefix="probe_bad_"))
        try:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL="http://127.0.0.1:1/v1",
                     RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
                try:
                    _run_probe(["--tickets", "cs-nope", "--confirm",
                                "--spend-ledger", str(bad / "s.jsonl")])
                    raised = None
                except SystemExit as e:
                    raised = str(e)
            check("smoke: an unknown ticket id is refused by name",
                  raised and "cs-nope" in raised, str(raised)[:80])
        finally:
            shutil.rmtree(bad, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_a_pilot_sample_is_named_in_the_formal_comparison():
    """Debug on one ticket, then include it in the formal set: the report has to
    say so and give the gain both ways, or the choice is made invisibly."""
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("pilot: skipped (run `python3 domains/cs/run_demo.py` first)", True)
        return
    tmp = Path(tempfile.mkdtemp(prefix="probe_pilot_"))
    ledger = str(tmp / "s.jsonl")
    tag = f"pilot-{os.getpid()}-{int(time.time()) % 100000}"
    reply = _ok(json.dumps({"final": "订单 O1001 当前状态：已签收。"}))
    try:
        with serving([reply] * 12) as srv:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                     RRSI_API_KEY="x", RRSI_SEARCH_MODEL=tag):
                c1, o1 = _run_probe(["--tickets", "cs-order-status", "--confirm",
                                     "--max-calls", "6", "--max-tokens", "60000",
                                     "--spend-ledger", ledger])
                check("pilot: the smoke run does not flag itself",
                      "pilot sample(s)" not in o1, o1[-200:])
                c2, o2 = _run_probe(["--tickets",
                                     "cs-order-status,cs-refund-happy",
                                     "--confirm", "--max-calls", "10",
                                     "--max-tokens", "60000",
                                     "--spend-ledger", ledger])
        check("pilot: the formal run still completes", c2 == 0, f"exit={c2}")
        check("pilot: the reused ticket is named as a pilot sample",
              "[pilot]" in o2, o2[-600:])
        check("pilot: it offers the gain without the pilot sample",
              "excluding 1 pilot sample" in o2, o2[-600:])
        check("pilot: and says the two numbers answer different questions",
              "different questions" in o2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_a_moved_branch_does_not_reuse_old_trials():
    """Trial files are cached by job name, so the name has to contain the two
    commits being compared. If it does not, moving `evolve/cs` forward silently
    reuses yesterday's measurements and reports code that no longer exists --
    the same aliasing bug `generalize.py` had."""
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("aliasing: skipped (run `python3 domains/cs/run_demo.py` first)",
              True)
        return
    from rrsi import gitops as G
    head = G.git(ROOT, "rev-parse", "HEAD").stdout.strip()
    real_run = probe.Run

    class Moved(real_run):                     # a frontier whose champion moved
        def frontier(self):
            fr = json.loads(json.dumps(super().frontier()))
            fr["incumbent"]["commit"] = head
            return fr

    tmp = Path(tempfile.mkdtemp(prefix="probe_alias_"))
    reply = _ok(json.dumps({"final": "订单 O1001 已签收。"}))
    argv = ["--tickets", "cs-order-status", "--confirm", "--max-calls", "8",
            "--max-tokens", "60000", "--spend-ledger", str(tmp / "s.jsonl")]
    tag = f"alias-{os.getpid()}-{int(time.time()) % 100000}"
    try:
        with serving([reply] * 8) as srv:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                     RRSI_API_KEY="x", RRSI_SEARCH_MODEL=tag):
                probe.Run = real_run
                c1, o1 = _run_probe(argv)
                n1 = len(srv.seen)
                probe.Run = Moved
                try:
                    c2, o2 = _run_probe(argv)
                finally:
                    probe.Run = real_run
                n2 = len(srv.seen) - n1
        check("aliasing: the first run measures both arms", n1 == 2, str(n1))
        check("aliasing: a different champion is measured again, not reused",
              n2 == 2, str(n2))
        check("aliasing: and the second run does not claim reuse",
              "reused" not in o2, o2[-300:])
    finally:
        probe.Run = real_run
        shutil.rmtree(tmp, ignore_errors=True)


def test_a_money_cap_is_a_cap_not_a_readout():
    """Counts and tokens are not the unit the operator agreed to.

    A token cap prices one token as one token; money prices input and output at
    two different rates, so the same 120k-token ceiling covers wildly different
    bills. `--max-usd` is therefore a third, independent check -- and the one
    property that matters is the same as for the other two: it refuses BEFORE
    the request, so a refusal costs nothing.

    Priced as output-only so the per-call figure is exact (512 ceiling tokens)
    regardless of how long the prompt happens to be.
    """
    with serving([_ok() for _ in range(4)]) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
        # 512 tokens at $1/M = $0.000512 a call; $0.0006 buys exactly one.
        led = probe.Ledger(max_calls=10, max_tokens=10 ** 9, max_usd=0.0006,
                           price_out=1.0)
        llm.set_guard(led.guard)
        outcomes = []
        try:
            for _ in range(3):
                try:
                    outcomes.append(type(_act()).__name__)
                except llm.BudgetExceeded as e:
                    outcomes.append(str(e))
        finally:
            llm.set_guard(None)
        check("money: the first call fits the cap", outcomes[0] == "dict",
              str(outcomes[0]))
        check("money: the second is refused", "money limit" in str(outcomes[1]),
              str(outcomes[1])[:80])
        check("money: the refusal names the amount and the rate",
              "$0.0006" in str(outcomes[1]) and "/M" in str(outcomes[1]),
              str(outcomes[1])[:90])
        check("money: nothing extra reached the endpoint", len(srv.seen) == 1,
              str(len(srv.seen)))
        check("money: the estimate is the worst case, not the best case",
              abs(led.est_usd - 0.000512) < 1e-9, f"${led.est_usd:.6f}")


def test_the_money_cap_survives_a_restart():
    """Two things a resumable money cap has to get right, and they pull apart.

    The spend so far must come back from the journal (otherwise every restart
    buys a fresh budget), and it must come back *at the prices it was authorised
    under* -- recomputing yesterday's tokens at today's price would silently
    raise or lower the cap when an operator corrects a price.
    """
    tmp = Path(tempfile.mkdtemp(prefix="probe_money_"))
    try:
        jp = tmp / "s.jsonl"
        l1 = probe.Ledger(10, 10 ** 9, journal=probe.Journal(jp), exp="e",
                          price_out=1.0)
        for _ in range(2):
            l1.guard({"system": "", "prompt": "", "max_tokens": 512})
        check("money resume: two calls cost $0.001024 at $1/M",
              abs(l1.est_usd - 0.001024) < 1e-9, f"${l1.est_usd:.6f}")

        l2 = probe.Ledger(10, 10 ** 9, journal=probe.Journal(jp), exp="e",
                          max_usd=0.0015, price_out=1.0)
        check("money resume: the spend comes back from the journal",
              abs(l2.est_usd - 0.001024) < 1e-9, f"${l2.est_usd:.6f}")
        check("money resume: the calls come back too", l2.calls == 2, str(l2.calls))
        try:
            l2.guard({"system": "", "prompt": "", "max_tokens": 512})
            refused = ""
        except llm.BudgetExceeded as e:
            refused = str(e)
        check("money resume: the old spend eats the new cap",
              "money limit" in refused, refused[:80])

        # Same journal, a doubled price: the historical estimate must not move.
        l3 = probe.Ledger(10, 10 ** 9, journal=probe.Journal(jp), exp="e",
                          price_out=2.0)
        check("money resume: a changed price does not rewrite past spend",
              abs(l3.est_usd - 0.001024) < 1e-9, f"${l3.est_usd:.6f}")
        check("money resume: but it does price the next call at the new rate",
              abs(l3.price(0, 512) - 0.001024) < 1e-9,
              f"${l3.price(0, 512):.6f}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_a_money_cap_without_a_price_is_refused():
    """A cap that cannot be evaluated is not a cap. Refusing here is cheaper
    than discovering it after the run, when the "cap" turns out to have been a
    printout."""
    with env():
        code, out = _run_probe(["--dry-run", "--max-usd", "1"])
    check("money entry: --max-usd alone exits 3", code == 3, f"exit={code}")
    check("money entry: and says it needs a price",
          "needs --price-in" in out, out[:110].strip())


def test_prices_without_a_cap_only_price_the_run():
    """The distinction the operator has to be told out loud: adding prices turns
    the report into a costing. It does not turn the run into a budget."""
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("money entry: price note skipped (run run_demo.py first)", True)
        return
    with env():
        code, out = _run_probe(["--dry-run", "--limit", "1",
                                "--price-in", "0.28", "--price-out", "0.42"])
    check("money entry: prices without --max-usd still run", code == 0,
          f"exit={code}")
    check("money entry: it says the price does not limit anything",
          "does not limit it" in out, out[:160].strip())


def test_the_report_names_the_model_that_actually_answered():
    """`response.model` is the only observation of which model answered.

    Configure one id, be served another: the report must show both and say that
    every per-token price in it belongs to a model the operator did not ask for.
    A report that echoes the configured name cannot notice an alias, and an
    alias is the cheapest way to run an expensive experiment by accident.
    """
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("served: skipped (run `python3 domains/cs/run_demo.py` first)", True)
        return
    asked = f"aliased-{os.getpid()}-{int(time.time()) % 100000}"
    reply = (200, {"model": "someone-elses-model", "id": "chatcmpl-1",
                   "choices": [{"message": {"role": "assistant",
                                            "content": json.dumps(
                                                {"final": "已签收。"})},
                                "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 900, "completion_tokens": 20}})
    tmp = Path(tempfile.mkdtemp(prefix="probe_served_"))
    argv = ["--limit", "1", "--confirm", "--max-calls", "10",
            "--max-tokens", "60000", "--spend-ledger", str(tmp / "s.jsonl")]
    try:
        with serving([reply] * 8) as srv:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                     RRSI_API_KEY="x", RRSI_SEARCH_MODEL=asked):
                code, out = _run_probe(argv)
        check("served: the run still finishes", code == 0, f"exit={code}")
        check("served: the reply's own model id is reported",
              "served model: someone-elses-model" in out, out[-320:])
        check("served: it is reported next to what was asked for",
              f"requested {asked}" in out, out[-320:])
        check("served: a mismatch is called out, not smoothed over",
              "did not serve the id that was requested" in out, out[-320:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_caliber_verdict_separates_inside_from_outside():
    """The one arithmetic question a usage page answers and the API does not:
    whether `reasoning_tokens` is already inside `completion_tokens`.

    The test is built to survive a bad tokenizer -- the question is chosen so the
    two hypotheses differ by an order of magnitude -- so the classifier only has
    to separate "the gap is the thinking" from "the gap is nothing".

    Every bucket is a *lean*, because `completion - visible != reasoning`
    exactly: visible characters are not tokens, and hidden or format tokens sit
    in the gap. A function that returned "inside" as a verdict would be claiming
    more than the arithmetic supports.
    """
    check("caliber: thinking inside completion is a lean, not a verdict",
          caliber.classify(200, 210, 10) == "leans_inside",
          caliber.classify(200, 210, 10))
    check("caliber: thinking on top is a lean too",
          caliber.classify(200, 12, 10) == "leans_outside",
          caliber.classify(200, 12, 10))
    check("caliber: no reasoning reported is not the same as zero",
          caliber.classify(0, 12, 10) == "unreported",
          caliber.classify(0, 12, 10))
    check("caliber: a gap that fits neither reading is unconfirmed, not guessed",
          caliber.classify(200, 100, 10) == "unconfirmed",
          caliber.classify(200, 100, 10))


def test_the_probe_records_requested_and_served_separately_per_call():
    """Two ids, two fields, one row per call.

    `requested` is an input to the measurement and `served` is an observation;
    collapsing them into one "model" field is how a report ends up confirming the
    name it was configured with. The raw `usage` object travels with the row
    because a breakdown under a field name this code does not read must stay
    visible afterwards -- "reported nothing" and "reported something this code
    does not understand" are different facts about the same silence.
    """
    with serving([_ok() for _ in range(4)]) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="asked-here"):
        brain = P.LLMPolicy(T.SESSION)
        _act(brain)
        ev = brain.spent.get("evidence") or []
        check("evidence: one row per call", len(ev) == 1, str(len(ev)))
        row = ev[0] if ev else {}
        check("evidence: the requested id is recorded from this call",
              row.get("requested") == "asked-here", str(row.get("requested")))
        check("evidence: a reply that omits `model` leaves served absent rather "
              "than inheriting one",
              "served" not in row, str(row.get("served")))
        check("evidence: the raw usage object is kept verbatim",
              isinstance(row.get("usage_raw"), dict)
              and row["usage_raw"].get("prompt_tokens") == 900,
              str(row.get("usage_raw")))


def test_a_torn_journal_tail_is_charged_not_skipped():
    """A half-written last line is a request whose reservation never finished.

    Skipping it would be the one error direction that loosens the cap: that call
    was very likely sent. So the tail is charged at a **stated bound** -- the
    largest request this run could have sent, in tokens *and* in money, not just
    one call's worth of quota -- and the charge is then written onto the record as
    a `seal`, so a later reader sums a fact instead of re-deriving a guess and
    cannot charge it twice.
    """
    tmp = Path(tempfile.mkdtemp(prefix="probe_torn_"))
    try:
        jp = tmp / "s.jsonl"
        j = probe.Journal(jp)
        j.append({"ev": "reserve", "exp": "e", "req": "r1", "calls": 1,
                  "est_in": 10.0, "est_out": 10.0, "usd": 0.001})
        with jp.open("a", encoding="utf-8") as f:
            f.write('{"ev": "reserve", "exp": "e", "req": "r2", "cal')

        ceil = {"est_in": 50.0, "est_out": 512.0, "usd": 0.002}
        snap = j.snapshot("e", ceiling=ceil)
        t = snap["totals"]
        check("torn: the state names the problem", snap["state"] == "torn",
              snap["state"])
        check("torn: the readable part still sums", t["calls"] == 2,
              str(t["calls"]))
        check("torn: the tail is charged its tokens, not just its call slot",
              abs(t["est_in"] - 60.0) < 1e-9 and abs(t["est_out"] - 522.0) < 1e-9,
              f"in={t['est_in']} out={t['est_out']}")
        check("torn: and its money", abs(t["usd"] - 0.003) < 1e-9,
              f"${t['usd']:.4f}")
        check("torn: it is marked uncertain rather than measured",
              t["uncertain"] == 1, str(t["uncertain"]))
        check("torn: the damage is still reported", t["bad"] == 1,
              str(t["bad"]))

        # Sealing turns the guess into a record: same totals, no second charge.
        j2 = probe.Journal(jp)
        j2.seal_torn("e", snap["charged"], "test")
        snap2 = probe.Journal(jp).snapshot("e", ceiling=ceil)
        t2 = snap2["totals"]
        check("seal: an explained tail is no longer a torn state",
              snap2["state"] == "ok", snap2["state"])
        check("seal: the totals do not move", t2["calls"] == 2
              and abs(t2["est_in"] - 60.0) < 1e-9, f"{t2['calls']}/{t2['est_in']}")
        check("seal: the uncertainty survives the seal", t2["uncertain"] == 1,
              str(t2["uncertain"]))
        check("seal: and no new charge is offered",
              not snap2.get("charged"), str(snap2.get("charged")))

        # Without a bound, the snapshot refuses rather than inventing one.
        jp3 = tmp / "u.jsonl"
        jp3.write_text('{"ev": "reser', encoding="utf-8")
        snap3 = probe.Journal(jp3).snapshot("e")
        check("torn: no provable bound and no history means refuse, not guess",
              snap3["state"] == "unbounded", snap3["state"])
        check("torn: and it says why", "no finite upper bound"
              in "; ".join(snap3["problems"]), str(snap3["problems"])[:120])

        # Mid-file damage cannot come from a crash, so it is an error.
        jp4 = tmp / "m.jsonl"
        jp4.write_text('{"ev": "reserve", "exp": "e", "calls": 1}\nnot json\n'
                       '{"ev": "settle", "exp": "e", "n": 1}\n',
                       encoding="utf-8")
        snap4 = probe.Journal(jp4).snapshot("e", ceiling=ceil)
        check("torn: mid-file damage is not mistaken for a torn tail",
              snap4["state"] == "corrupt", snap4["state"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_every_trial_of_a_k_run_settles_its_own_calls():
    """k>1: each trial's calls must settle, not just the first trial's.

    The guard reserves per request, so a two-trial run reserves twice as often
    as a one-trial run -- but `charge` was fed only trial 0's usage. The extra
    reservations then sat unsettled, were charged to the cap at the worst case,
    and were reported as `uncertain` for good. The first real k=2 run showed it
    exactly: 89 reservations, 44 settlements.

    A clean run makes `reserved == settled`, which is the property asserted
    here. It is invisible at k=1, which is why every earlier run looked right.
    """
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("k>1: skipped (run `python3 domains/cs/run_demo.py` first)", True)
        return
    reply = _ok(json.dumps({"final": "订单 O1001 当前状态：已签收。"}))
    tmp = Path(tempfile.mkdtemp(prefix="probe_k2_"))
    jp = tmp / "s.jsonl"
    tag = f"k2test-{os.getpid()}-{int(time.time()) % 100000}"
    argv = ["--tickets", "cs-order-status", "--k", "2", "--confirm",
            "--max-calls", "12", "--max-tokens", "60000",
            "--spend-ledger", str(jp), "--price-in", "0.28", "--price-out", "0.42"]
    made: list[Path] = []
    try:
        with serving([reply] * 12) as srv:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                     RRSI_API_KEY="x", RRSI_SEARCH_MODEL=tag):
                code, out = _run_probe(argv)
        check("k>1: the run completes", code == 0, out[-200:])
        exp = next(r["exp"] for r in R._records(jp) if r.get("ev") == "start")
        made = [ROOT / "runs" / "cs" / "jobs" / f"probe_{a}_{exp}"
                for a in ("H_0", "H_evo")]
        t = probe.Journal(jp).snapshot(exp)["totals"]
        check("k>1: two trials were run per arm, four in total",
              len(srv.seen) == 4, f"{len(srv.seen)} requests")
        check("k>1: every reservation is settled -- no orphan charged to the cap",
              t["reserved_calls"] == t["settled_calls"] == 4,
              f"reserved {t['reserved_calls']} / settled {t['settled_calls']}")
        check("k>1: so the report can say nothing is uncertain",
              "uncertain : 0 call(s)" in out, out[-500:])
    finally:
        for d in made:
            shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_report_never_calls_an_uncertain_reservation_confirmed_spend():
    """The accounting rule, checked at the last place it can be broken: the print.

    A reservation whose usage never came back has to be charged against the cap
    -- otherwise the cap silently widens -- but it must not be presented as
    usage. The failure this guards against is not arithmetic, it is the *label*:
    `spent: 5 calls, est 12,340` reads as a measurement, and a reader computing a
    per-ticket average from it would be averaging a worst-case bound.

    So the report states the split on its own line: confirmed vs uncertain, and
    which of the uncertain ones came from an unreadable line rather than a
    timeout. Charged, named, and not folded in.
    """
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("report split: skipped (run `python3 domains/cs/run_demo.py` first)",
              True)
        return
    reply = _ok(json.dumps({"final": "订单 O1001 当前状态：已签收。"}))
    tmp = Path(tempfile.mkdtemp(prefix="probe_split_"))
    jp = tmp / "s.jsonl"
    argv = ["--limit", "1", "--confirm", "--max-calls", "20",
            "--max-tokens", "60000", "--spend-ledger", str(jp)]
    tag = f"split-{os.getpid()}-{int(time.time()) % 100000}"
    try:
        with serving([reply] * 8) as srv:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                     RRSI_API_KEY="x", RRSI_SEARCH_MODEL=tag):
                code1, out1 = _run_probe(argv)
                check("report split: the first run settles cleanly", code1 == 0
                      and "2 confirmed" in out1, out1[-300:])
                check("report split: with nothing uncertain, the row still exists "
                      "and says zero", "uncertain : 0 call(s)" in out1,
                      out1[-300:])
                check("report split: and the invoice row is unknown, not guessed",
                      "billed    : unknown" in out1, out1[-300:])

                # A crash in the middle of a write: one request that may have
                # been sent, and whose usage nobody will ever see.
                with jp.open("a", encoding="utf-8") as f:
                    f.write('{"ev": "reserve", "exp": "e", "req": "rX", "cal')

                code2, out2 = _run_probe(argv)
                check("report split: a torn tail does not stop the run",
                      code2 == 0, f"exit={code2}\n{out2[-300:]}")
                head = [ln for ln in out2.splitlines()
                        if "spent by this experiment:" in ln]
                check("report split: the spend line names the split",
                      bool(head) and "2 confirmed" in head[0]
                      and "1 uncertain" in head[0], str(head))
                check("report split: and says which uncertain one it is",
                      bool(head) and "from an unreadable line" in head[0],
                      str(head))
                check("report split: the confirmed totals are stated separately",
                      "confirmed : 2 call(s)," in out2, out2[-500:])
                check("report split: the uncertain row counts the torn line",
                      "uncertain : 1 call(s)" in out2 and
                      "an unreadable journal line" in out2, out2[-500:])
                # The row must add up and the ceiling must be the budget, not a
                # number this file liked once: pinning the literal broke when the
                # environment legitimately grew the system prompt, which is a
                # test punishing a correct change rather than guarding one.
                m = re.search(r"est ([\d,]+) \(in ([\d,]+) \+ out ([\d,]+)\)",
                              out2)
                vals = [int(x.replace(",", "")) for x in m.groups()] if m else []
                # Three ceilings, not two: the torn line in this journal is
                # charged as one more call at the same bound.
                check("report split: the estimate row is the guard's charge -- "
                      "input estimate plus the full ceiling for each call "
                      "including the unreadable one",
                      bool(m) and vals[0] == vals[1] + vals[2]
                      and vals[2] == 3 * 512, str(vals))
                check("report split: it still points at the provider's page",
                      "provider's own usage page" in out2, out2[-300:])

                # And the seal it just wrote must not be charged on the next read.
                t = probe.Journal(jp).snapshot()["totals"]
                check("report split: the seal is not charged a second time",
                      t["calls"] == 3 and t["uncertain"] == 1,
                      f"{t['calls']} calls / {t['uncertain']} uncertain")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_a_reservation_that_never_settled_is_not_confirmed():
    """The failure an aborted real run actually produced, on 2026-10-28.

    Two calls were authorised; the first came back and was settled; the second
    was sent, the reply arrived truncated, and the process died before it could
    charge it. The job's mouth was a line saying `confirmed 57, uncertain 0 --
    every call here has a reported usage` -- which was false for two of them.

    A clean run makes `reserved == settled`, so both a right and a wrong formula
    agree there; only a reservation without a settlement separates them. That is
    the case this fixes, and it is the one the money cap is most tempted to
    forget, because the money was spent.
    """
    tmp = Path(tempfile.mkdtemp(prefix="probe_unsettled_"))
    try:
        jp = tmp / "s.jsonl"
        j = probe.Journal(jp)
        j.append({"ev": "start", "exp": "e", "ids": [], "set": "legacy", "k": 1,
                  "model": "m"})
        j.append({"ev": "reserve", "exp": "e", "req": "a", "calls": 1,
                  "est_in": 100.0, "est_out": 512.0, "usd": 0.001})
        j.append({"ev": "settle", "exp": "e", "req": "a", "n": 1, "in": 90,
                  "out": 20})
        j.append({"ev": "reserve", "exp": "e", "req": "b", "calls": 1,
                  "est_in": 100.0, "est_out": 512.0, "usd": 0.001})

        t = probe.Journal(jp).snapshot("e")["totals"]
        check("unsettled: the journal counts two reservations, one settlement",
              t["reserved_calls"] == 2 and t["settled_calls"] == 1,
              f"{t['reserved_calls']}/{t['settled_calls']}")

        m = R.money(jp, "e", 0.15, 0.6)
        check("unsettled: confirmed counts settlements, not authorisations",
              m["confirmed"] == 1, str(m["confirmed"]))
        check("unsettled: the un-settled reservation is uncertain, and is charged",
              m["uncertain"] == 1 and m["reserved_calls"] == 2,
              f"{m['uncertain']} / {m['reserved_calls']}")
        check("unsettled: it is named as never-settled, not as a torn line",
              m["unsettled"] == 1 and m["torn"] == 0,
              f"{m['unsettled']} / torn {m['torn']}")

        # And the ledger keeps the distinction available to the probe's own print.
        led = probe.Ledger(10, 10 ** 9, journal=probe.Journal(jp), exp="e",
                           call_ceiling={"est_in": 100.0, "est_out": 512.0,
                                         "usd": 0.001})
        check("unsettled: Ledger.unsettled agrees with the report",
              led.unsettled == 1 and led.settled_calls == 1,
              f"{led.unsettled} / {led.settled_calls}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_cache_rate_brackets_the_bill_instead_of_guessing_it():
    """Two estimates, one invoice, and the invoice has to land between them.

    A cached input token is billed at a different rate, and whether a given
    request hit the cache is the provider's business -- this code only records
    the count. So a single "cost" hides a decision it has no right to make:
    billing every input token at the miss rate overstates, and applying the
    discount to all of them understates. Printing both bounds turns the invoice
    into a test of the price model instead of a number to be adjusted until it
    matches.
    """
    tmp = Path(tempfile.mkdtemp(prefix="probe_cache_"))
    try:
        jp = tmp / "s.jsonl"
        j = probe.Journal(jp)
        j.append({"ev": "start", "exp": "e", "ids": [], "set": "legacy", "k": 1,
                  "model": "m"})
        j.append({"ev": "reserve", "exp": "e", "req": "a", "calls": 1,
                  "est_in": 900.0, "est_out": 512.0, "usd": 0.001})
        # 1,000 input of which 400 were cache hits, and 100 output.
        j.append({"ev": "settle", "exp": "e", "req": "a", "n": 1, "in": 1000,
                  "out": 100, "cached": 400})

        m = R.money(jp, "e", 0.15, 0.6)
        check("cache: without a cached rate there is one estimate and no lower "
              "bound", abs(m["settled_usd"] - 0.00021) < 1e-9
              and m["settled_cache_usd"] is None, str(m["settled_usd"]))

        m = R.money(jp, "e", 0.15, 0.6, price_cached=0.003)
        check("cache: the lower bound prices the 400 hits at the cached rate",
              abs(m["settled_cache_usd"] - 0.0001512) < 1e-9,
              str(m["settled_cache_usd"]))
        check("cache: and it is strictly below the miss-rate estimate",
              m["settled_cache_usd"] < m["settled_usd"],
              f"{m['settled_cache_usd']} vs {m['settled_usd']}")
        check("cache: the gap is the discount, and it is stated",
              abs((m["settled_usd"] - m["settled_cache_usd"]) - 0.0000588) < 1e-9,
              str(m["settled_usd"] - m["settled_cache_usd"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_report_says_which_address_answered():
    """Provenance, checked where it can actually be lost: the printed table.

    The bug this prevents is subtle and it is the one that manufactures a
    result. A stub endpoint answers `{"model": "deepseek-flash", "usage": {...}}`
    exactly like the provider it imitates, so the served-model field agrees with
    the real thing and the numbers look committed. What is *not* the same is
    where the request went, and that is the only fact in the record that
    separates a rehearsal from a measurement. So every settlement carries the
    address, the terminal report prints it, and the markdown report states that
    a loopback address means no model answered.
    """
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("endpoint: skipped (run `python3 domains/cs/run_demo.py` first)",
              True)
        return
    reply = (200, {"model": "stub-model", "id": "stub-1",
                   "choices": [{"message": {"role": "assistant",
                                            "content": json.dumps(
                                                {"final": "订单 O1001 当前状态：已签收。"})},
                                "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 900, "completion_tokens": 20}})
    tmp = Path(tempfile.mkdtemp(prefix="probe_endpoint_"))
    jp = tmp / "s.jsonl"
    made: list[Path] = []
    try:
        with serving([reply] * 8) as srv:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                     RRSI_API_KEY="x", RRSI_SEARCH_MODEL="real-looking-id"):
                code, out = _run_probe(["--limit", "1", "--confirm",
                                        "--max-calls", "20", "--max-tokens",
                                        "60000", "--spend-ledger", str(jp),
                                        "--price-in", "0.28",
                                        "--price-out", "0.42",
                                        "--max-usd", "1"])
        check("endpoint: the run settles against the stub", code == 0,
              out[-300:])
        exp = next(r["exp"] for r in R._records(jp) if r.get("ev") == "start")
        made = [ROOT / "runs" / "cs" / "jobs" / f"probe_{a}_{exp}"
                for a in ("H_0", "H_evo")]

        eps = probe.Journal(jp).endpoints(exp)
        check("endpoint: the settlement records the address, not just the model",
              len(eps) == 1 and eps[0].startswith("http://127.0.0.1"),
              str(eps))
        check("endpoint: the terminal report prints it",
              bool(eps) and f"endpoint: {eps[0]}" in out, out[-400:])
        check("endpoint: and says that address is on this machine, so no "
              "provider answered", "on this machine" in out, out[-400:])

        code2, _ = _run_report(["--exp", exp, "--spend-ledger", str(jp),
                                "--price-in", "0.28", "--price-out", "0.42",
                                "--out", str(tmp / "r.md")])
        md = (tmp / "r.md").read_text(encoding="utf-8")
        check("endpoint: the deliverable builds", code2 == 0, str(code2))
        check("endpoint: the markdown has an endpoint row naming the host",
              any(ln.startswith("| endpoint |") and "127.0.0.1" in ln
                  for ln in md.splitlines()),
              [ln for ln in md.splitlines() if ln.startswith("| endpoint")])
        check("endpoint: and warns, above the numbers, that a local address "
              "means no provider and no bill",
              "no provider answered" in md and "there is no bill" in md,
              md[:400])
        check("endpoint: while leaving room for a real model served locally -- "
              "the record cannot tell an ollama server from a stub",
              "if you did not, nothing here is a model result" in md, md[:500])
        check("endpoint: the served id is still reported -- the warning does not "
              "suppress the observation",
              "| served model | `stub-model` |" in md,
              [ln for ln in md.splitlines() if "served model" in ln])

        # A reply with no `model` field at all. Two independently reported facts
        # must not become one branch: "which model" is unobservable here, "where
        # it went" is not, and a version of this code that folded them into a
        # single if/elif would print one and silently drop the other.
        bare = (200, {"choices": [{"message": {"role": "assistant",
                                               "content": json.dumps(
                                                   {"final": "订单 O1001 当前状态：已签收。"})},
                                 "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 900, "completion_tokens": 20}})
        jp2 = tmp / "s2.jsonl"
        with serving([bare] * 8) as srv2:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv2),
                     RRSI_API_KEY="x", RRSI_SEARCH_MODEL="no-served-id"):
                code3, out3 = _run_probe(["--limit", "1", "--confirm",
                                          "--max-calls", "20", "--max-tokens",
                                          "60000", "--spend-ledger", str(jp2),
                                          "--max-usd", "1",
                                          "--price-in", "0.28",
                                          "--price-out", "0.42"])
        exp3 = next(r["exp"] for r in R._records(jp2) if r.get("ev") == "start")
        made += [ROOT / "runs" / "cs" / "jobs" / f"probe_{a}_{exp3}"
                 for a in ("H_0", "H_evo")]
        check("endpoint: a reply without a model id still settles", code3 == 0,
              out3[-300:])
        check("endpoint: the missing model is reported as an assumption",
              "the reply carried no `model` field" in out3, out3[-500:])
        check("endpoint: and the address is still printed beside it, because "
              "the two facts have different sources",
              "endpoint: http://127.0.0.1" in out3, out3[-500:])
    finally:
        for d in made:
            shutil.rmtree(d, ignore_errors=True)     # only the two dirs above
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_journal_detects_edits_duplicates_and_dangling_settlements():
    """The four ways a ledger stops being a record of what happened.

    A hash chain catches an edit (any line's bytes are committed to by every
    following line). Request ids catch a settle written twice and a settle for a
    request that was never authorised. None of these may be repaired silently:
    each one is a reason to stop, because the number they produce is
    indistinguishable from an honest one.
    """
    tmp = Path(tempfile.mkdtemp(prefix="probe_chain_"))
    try:
        jp = tmp / "s.jsonl"
        j = probe.Journal(jp)
        j.append({"ev": "start", "exp": "e", "ids": [], "set": "x", "k": 1,
                  "model": "m"})
        j.append({"ev": "reserve", "exp": "e", "req": "r1", "calls": 1,
                  "est_in": 100.0, "est_out": 512.0, "usd": 0.01})
        j.append({"ev": "settle", "exp": "e", "req": "r1", "n": 1, "in": 90,
                  "out": 20})
        ok = probe.Journal(jp).snapshot("e")
        check("chain: an untouched journal verifies", ok["state"] == "ok",
              ok["state"])
        check("chain: its numbers add up",
              ok["totals"]["calls"] == 1 and ok["totals"]["in"] == 90,
              str(ok["totals"]))

        # An edit: lower the reservation, as an operator covering a overspend
        # would. The sum would still look plausible -- the chain does not.
        lines = jp.read_text(encoding="utf-8").splitlines()
        lines[1] = lines[1].replace('"est_in": 100.0', '"est_in": 10.0')
        jp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        bad = probe.Journal(jp).snapshot("e")
        check("chain: a lowered record is caught, not summed",
              bad["state"] == "tampered", bad["state"])
        check("chain: and the report can name the line",
              bad["tampered_at"] == 2, str(bad["tampered_at"]))

        # A settle written twice: the totals would double an honest request.
        jp2 = tmp / "dup.jsonl"
        k = probe.Journal(jp2)
        k.append({"ev": "reserve", "exp": "e", "req": "r1", "calls": 1,
                  "est_in": 10.0, "est_out": 10.0, "usd": 0.001})
        k.append({"ev": "settle", "exp": "e", "req": "r1", "n": 1, "in": 5,
                  "out": 5})
        k.append({"ev": "settle", "exp": "e", "req": "r1", "n": 1, "in": 5,
                  "out": 5})
        dup = probe.Journal(jp2).snapshot("e")
        check("chain: a request settled twice is a duplicate, not a bigger bill",
              dup["state"] == "duplicate", dup["state"])

        # A settle for a request that was never authorised.
        jp3 = tmp / "dang.jsonl"
        m = probe.Journal(jp3)
        m.append({"ev": "settle", "exp": "e", "req": "ghost", "n": 1, "in": 5,
                  "out": 5})
        dang = probe.Journal(jp3).snapshot("e")
        check("chain: a settlement without a reservation is dangling",
              dang["state"] == "dangling", dang["state"])

        # And a ledger in any of those states must block the run, not warn.
        led = probe.Ledger(10, 10 ** 9, journal=probe.Journal(jp), exp="e",
                           call_ceiling={"est_in": 1, "est_out": 1, "usd": 0})
        check("chain: a tampered ledger blocks the run", bool(led.blocked),
              str(led.blocked)[:80])
        try:
            led.guard({"system": "", "prompt": "", "max_tokens": 8})
            raised = None
        except Exception as e:                              # noqa: BLE001
            raised = e
        check("chain: and the guard refuses instead of spending",
              isinstance(raised, P.LedgerCorrupt), type(raised).__name__)
        check("chain: a refusal is not a budget stop, so it is not retried",
              not isinstance(raised, llm.BudgetExceeded))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_two_processes_do_not_each_get_the_whole_budget():
    """The explicit model: one probe process per journal, and the OS enforces it.

    Re-reading the journal before each request narrows the race but cannot close
    it -- two processes can still both read the same balance and each be
    authorised once. So the answer is not a better refresh, it is refusing the
    second process. The lock is an OS lock rather than a lock *file*, because a
    file's existence cannot distinguish a live holder from a `kill -9`'d one.
    """
    tmp = Path(tempfile.mkdtemp(prefix="probe_conc_"))
    try:
        jp = tmp / "s.jsonl"
        lock1 = probe._ProcLock(jp)
        check("lock: the first process takes the journal", lock1.acquire())
        lock2 = probe._ProcLock(jp)
        check("lock: a second process is refused", not lock2.acquire())
        lock1.release()
        lock3 = probe._ProcLock(jp)
        check("lock: releasing lets the next one in", lock3.acquire())
        lock3.release()

        # With the lock held, the ledger still adopts the journal rather than
        # its own memory: a record written by an earlier process counts.
        a = probe.Ledger(10, 10 ** 9, journal=probe.Journal(jp), exp="e")
        a.guard({"system": "", "prompt": "", "max_tokens": 512})
        check("ledger: the reservation is on disk before it is in memory",
              a.calls == 1, str(a.calls))
        b = probe.Ledger(10, 10 ** 9, journal=probe.Journal(jp), exp="e")
        check("ledger: a second reader adopts it, because disk is the fact",
              b.calls == 1, str(b.calls))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# A separate interpreter, because "one process at a time" is a claim about
# processes and an in-process test cannot see the difference. Modes: `hold`
# keeps the lock until it is killed, `try` reports and exits, `raise` exits
# non-zero while holding, `exit` releases and exits 0.
_LOCK_DRIVER = r'''
import sys, time
sys.path.insert(0, sys.argv[1])
from pathlib import Path
import probe
mode, path = sys.argv[2], sys.argv[3]
lock = probe._ProcLock(Path(path))
if not lock.acquire():
    print("BUSY", flush=True)
    raise SystemExit(9)
print("ACQUIRED", flush=True)
if mode == "hold":
    time.sleep(120)
if mode == "raise":
    raise SystemExit(7)
lock.release()
'''


def test_the_lock_survives_a_forced_kill_and_a_crash():
    """An OS lock, verified the only way that counts: from another process.

    Three questions an in-process test cannot answer, and the answers are why
    this is not a lock *file*: is a second process actually refused (not just a
    second handle); does a clean exit release it; and does `kill -9` release it,
    or does it wedge the next run forever?
    """
    tmp = Path(tempfile.mkdtemp(prefix="probe_lock_"))
    try:
        jp = tmp / "s.jsonl"
        drv = tmp / "driver.py"
        drv.write_text(_LOCK_DRIVER, encoding="utf-8")
        base = [sys.executable, str(drv), str(ROOT / "domains" / "cs")]

        child = subprocess.Popen(base + ["hold", str(jp)],
                                 stdout=subprocess.PIPE, text=True)
        try:
            line = child.stdout.readline().strip()
            check("lock: a real child process takes the journal",
                  line == "ACQUIRED", repr(line))

            second = subprocess.run(base + ["try", str(jp)],
                                    capture_output=True, text=True, timeout=120)
            check("lock: a second process is refused while the first lives",
                  "BUSY" in second.stdout, (second.stdout or "") +
                  (second.stderr or "")[-200:])
            check("lock: and it exits non-zero rather than proceeding",
                  second.returncode == 9, str(second.returncode))
            check("lock: this process is refused too",
                  probe._ProcLock(jp).acquire() is False)

            # SIGKILL / TerminateProcess: no cleanup code runs. The kernel has
            # to drop the lock, or the journal is wedged for good.
            child.kill()
            child.wait(timeout=120)
            got = None
            for _ in range(200):
                cand = probe._ProcLock(jp)
                if cand.acquire():
                    got = cand
                    break
                time.sleep(0.05)
            check("lock: a forced kill releases it -- no stale file to clean up",
                  got is not None, "still locked 10s after kill")
            if got:
                got.release()
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=120)

        for mode, want in (("exit", 0), ("raise", 7)):
            r = subprocess.run(base + [mode, str(jp)], capture_output=True,
                               text=True, timeout=120)
            check(f"lock: a {mode} path releases it (exit {want})",
                  r.returncode == want, f"{r.returncode} {(r.stderr or '')[-160:]}")
            nxt = probe._ProcLock(jp)
            check(f"lock: the journal is usable again after `{mode}`",
                  nxt.acquire(), "still locked")
            nxt.release()

        # Which branch actually ran here, so the other one is not silently
        # untested: the Unix path is skipped on Windows by absence, not by
        # assertion, and the report below says so.
        if os.name == "nt":
            check("lock: the Windows branch is the one under test "
                  "(msvcrt.locking; the fcntl branch is not importable here)",
                  probe._lock_kind() == "msvcrt", probe._lock_kind())
            check("lock: and fcntl is genuinely unavailable, so nothing about "
                  "it is being claimed", _importable("fcntl") is False,
                  "fcntl imported on Windows")
        else:
            check("lock: the Unix branch is the one under test (fcntl.flock)",
                  probe._lock_kind() == "flock", probe._lock_kind())
            check("lock: and msvcrt is unavailable here, so nothing about it is "
                  "being claimed", _importable("msvcrt") is False,
                  "msvcrt imported off Windows")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_a_second_probe_sends_nothing_when_the_journal_is_held():
    """The claim in the words it is written in: a second probe cannot *request*.

    The lock unit tests show the primitive works; this shows the thing being
    protected. A real `probe.py` process, pointed at a real (fake) endpoint, with
    the journal already held: it must exit 3 and the endpoint must see **zero**
    requests. Anything else means "hard limit" was a hard limit per process.
    """
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("lock: held-journal probe skipped (run run_demo.py first)", True)
        return
    tmp = Path(tempfile.mkdtemp(prefix="probe_held_"))
    try:
        jp = tmp / "s.jsonl"
        reply = _ok(json.dumps({"final": "订单 O1001 当前状态：已签收。"}))
        hold = probe._ProcLock(jp)
        check("lock: this process takes the journal first", hold.acquire())
        try:
            with serving([reply] * 6) as srv:
                with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                         RRSI_API_KEY="x",
                         RRSI_SEARCH_MODEL=f"held-{os.getpid()}"):
                    r = subprocess.run(
                        [sys.executable, str(ROOT / "domains" / "cs" / "probe.py"),
                         "--limit", "1", "--confirm", "--max-calls", "4",
                         "--max-tokens", "40000", "--spend-ledger", str(jp)],
                        capture_output=True, text=True, timeout=300)
            check("lock: a second probe exits 3", r.returncode == 3,
                  f"{r.returncode} {(r.stdout or '')[-160:]}")
            check("lock: and blames the lock rather than the budget",
                  "another probe holds" in (r.stdout or ""),
                  (r.stdout or "")[-200:])
            check("lock: the endpoint saw no request at all", len(srv.seen) == 0,
                  f"{len(srv.seen)} request(s) left the second probe")
        finally:
            hold.release()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _importable(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def test_a_reservation_written_before_money_existed_is_not_free():
    """A journal from before `--max-usd` existed has no dollar figure per call.

    Summing those as $0 is the one error direction a money cap must never fail
    in: the cap would silently gain room for every call an earlier version made.
    They cannot be repriced *honestly* either -- the record has no rate -- so the
    ledger prices them at today's rate, counts them into the cap, and says out
    loud that it did, because that figure is not history.
    """
    tmp = Path(tempfile.mkdtemp(prefix="probe_unpriced_"))
    try:
        jp = tmp / "s.jsonl"
        j = probe.Journal(jp)
        # Exactly the shape the pre-money journal wrote: est_in/est_out, no usd.
        j.append({"ev": "reserve", "exp": "e", "req": "old1", "calls": 1,
                  "est_in": 1000.0, "est_out": 512.0})
        snap = probe.Journal(jp).snapshot("e")
        t = snap["totals"]
        check("unpriced: the snapshot counts the record", t["unpriced"] == 1,
              str(t["unpriced"]))
        check("unpriced: with its tokens kept, so it can be priced later",
              abs(t["unpriced_in"] - 1000.0) < 1e-9
              and abs(t["unpriced_out"] - 512.0) < 1e-9,
              f"{t['unpriced_in']}/{t['unpriced_out']}")

        led = probe.Ledger(10, 10 ** 9, journal=probe.Journal(jp), exp="e",
                           max_usd=0.001, price_in=1.0, price_out=1.0)
        check("unpriced: the ledger prices it instead of counting zero",
              abs(led.repriced_usd - 0.001512) < 1e-12,
              f"${led.repriced_usd:.6f}")
        check("unpriced: and the money cap sees it as spent",
              abs(led.est_usd - 0.001512) < 1e-12, f"${led.est_usd:.6f}")
        try:
            led.guard({"system": "", "prompt": "", "max_tokens": 512})
            refused = ""
        except llm.BudgetExceeded as e:
            refused = str(e)
        check("unpriced: so a $0.001 cap is already exhausted, not fresh",
              "money limit" in refused, refused[:100])

        # A record that *does* carry a rate is history and must not be repriced:
        # a later price change may not move it.
        j2 = probe.Journal(tmp / "t.jsonl")
        j2.append({"ev": "reserve", "exp": "e", "req": "new1", "calls": 1,
                   "est_in": 1000.0, "est_out": 0.0, "usd": 0.002})
        led2 = probe.Ledger(10, 10 ** 9, journal=probe.Journal(tmp / "t.jsonl"),
                            exp="e", max_usd=10.0, price_in=9.0, price_out=9.0)
        check("unpriced: a priced record is not repriced, whatever the rate is "
              "now", abs(led2.est_usd - 0.002) < 1e-12
              and led2.unpriced == 0, f"${led2.est_usd:.6f}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_a_torn_tail_that_appears_mid_run_is_sealed_once():
    """The startup case is not the only one: a tail can tear during a run.

    Every append here is fsynced under the OS lock, so a torn line appearing
    mid-run was written by something else. Charging it is the conservative
    direction; charging it again on every subsequent request would not be, so
    the seal has to happen there too -- once, on the record.
    """
    tmp = Path(tempfile.mkdtemp(prefix="probe_midtorn_"))
    try:
        jp = tmp / "s.jsonl"
        ceil = {"est_in": 50.0, "est_out": 512.0, "usd": 0.0}
        led = probe.Ledger(10, 10 ** 9, journal=probe.Journal(jp), exp="e",
                           call_ceiling=ceil)
        led.guard({"system": "", "prompt": "", "max_tokens": 512})
        check("mid-torn: one reservation so far", led.calls == 1, str(led.calls))

        with jp.open("a", encoding="utf-8") as f:
            f.write('{"ev": "reserve", "exp": "e", "req": "zz", "cal')

        led.guard({"system": "", "prompt": "", "max_tokens": 512})
        check("mid-torn: the tail is charged on the very next request",
              led.calls == 3, str(led.calls))
        snap = probe.Journal(jp).snapshot("e")
        check("mid-torn: and it is sealed, so the state is not left torn",
              snap["state"] == "ok", snap["state"])
        check("mid-torn: the charge is one call, counted as uncertain",
              snap["totals"]["calls"] == 3
              and snap["totals"]["uncertain"] == 1,
              f"{snap['totals']['calls']}/{snap['totals']['uncertain']}")
        # The torn line is still there and is still unparseable; only the seal
        # and the reserves are records.
        seals = []
        for ln in jp.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if rec.get("ev") == "seal":
                seals.append(rec)
        check("mid-torn: exactly one seal was written", len(seals) == 1,
              str(len(seals)))
        check("mid-torn: and it says how the bound was derived",
              bool(seals) and "conservative cost" in (seals[0].get("note") or ""),
              (seals[0].get("note") if seals else "")[:120])

        led.guard({"system": "", "prompt": "", "max_tokens": 512})
        snap2 = probe.Journal(jp).snapshot("e")
        check("mid-torn: a later request does not charge it again",
              snap2["totals"]["calls"] == 4
              and snap2["totals"]["uncertain"] == 1,
              f"{snap2['totals']['calls']}/{snap2['totals']['uncertain']}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_refresh_treats_a_shrinking_journal_as_a_fault():
    """Disk is the fact, so disk may not be *smaller* than what we wrote.

    `max(memory, disk)` would have hidden exactly this: the file loses a record,
    memory still holds the old number, the total looks unchanged, and the run
    carries on against a budget that no longer exists on disk.
    """
    tmp = Path(tempfile.mkdtemp(prefix="probe_shrink_"))
    try:
        jp = tmp / "s.jsonl"
        j = probe.Journal(jp)
        led = probe.Ledger(10, 10 ** 9, journal=j, exp="e")
        led.guard({"system": "", "prompt": "", "max_tokens": 512})
        led.guard({"system": "", "prompt": "", "max_tokens": 512})
        check("refresh: two reservations are in memory and on disk",
              led.calls == 2, str(led.calls))

        # Drop the last record, as a hand edit or a truncated restore would.
        lines = jp.read_text(encoding="utf-8").splitlines()
        jp.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        try:
            led.refresh()
            raised = None
        except Exception as e:                              # noqa: BLE001
            raised = e
        check("refresh: a journal that lost a record stops the run",
              isinstance(raised, P.LedgerCorrupt), type(raised).__name__)
        check("refresh: it says which counter shrank",
              "fewer" in str(raised), str(raised)[:110])
        check("refresh: and names it as a budget fault, not a policy one",
              led.blocked is not None and "budget" in led.blocked, str(led.blocked))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_provider_billed_is_unknown_until_supplied():
    """Three money claims, printed apart, and the third may be `unknown`.

    `reserved_usd` is the guard's worst case, `settled_estimated` is our
    arithmetic on the provider's counters, and `provider_billed_usd` is the only
    one that is an invoice -- which this code cannot see. Substituting the second
    for the third is exactly the error the three names exist to prevent.
    """
    if not (ROOT / "runs" / "cs" / "frontier.json").exists():
        check("billed: skipped (run `python3 domains/cs/run_demo.py` first)", True)
        return
    reply = _ok(json.dumps({"final": "已签收。"}))
    tmp = Path(tempfile.mkdtemp(prefix="probe_billed_"))
    tag = f"billed-{os.getpid()}-{int(time.time()) % 100000}"
    base = ["--limit", "1", "--confirm", "--max-calls", "10",
            "--max-tokens", "60000", "--price-in", "0.28", "--price-out", "0.42",
            "--spend-ledger", str(tmp / "s.jsonl")]
    try:
        with serving([reply] * 8) as srv:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                     RRSI_API_KEY="x", RRSI_SEARCH_MODEL=tag):
                _, out = _run_probe(base)
                check("billed: reserved and settled are both printed",
                      "reserved_usd" in out and "settled_estimated" in out,
                      out[-420:])
                check("billed: the invoice is marked unknown, not estimated",
                      "provider_billed_usd unknown" in out, out[-420:])
                check("billed: and the report says nothing there is the invoice",
                      "NOT RECONCILED" in out, out[-420:])

                os.environ["RRSI_SEARCH_MODEL"] = tag + "-b"
                _, out2 = _run_probe(base + ["--billed-usd", "0.0009"])
                check("billed: supplying the page's number fills the third line",
                      "as read off the provider's page" in out2, out2[-420:])
                check("billed: the difference against our arithmetic is printed",
                      "difference:" in out2, out2[-420:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_caliber_probe_spends_two_calls_and_names_the_verdict():
    """End to end against a local endpoint: the probe must stop at two calls,
    read the served model, and turn the arithmetic into a sentence an operator
    can act on."""
    tmp = Path(tempfile.mkdtemp(prefix="probe_caliber_"))
    reply = (200, {"model": "fake-served", "id": "x",
                   "choices": [{"message": {"role": "assistant",
                                            "content": "{\"n\": 3395}"},
                                "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 300, "completion_tokens": 210,
                             "completion_tokens_details": {"reasoning_tokens": 200}}})
    try:
        with serving([reply] * 6) as srv:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
                     RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
                code, out = _run_caliber(["--confirm", "--spend-ledger",
                                          str(tmp / "s.jsonl"),
                                          "--price-in", "0.28",
                                          "--price-out", "0.42"])
        check("caliber: exits 0", code == 0, f"exit={code}\n{out[-300:]}")
        check("caliber: exactly two requests, no retries", len(srv.seen) == 2,
              str(len(srv.seen)))
        check("caliber: it reports the served model", "fake-served" in out,
              out[:400])
        check("caliber: it names the reasoning verdict as a lean, not a proof",
              "leans INSIDE" in out and "not a proof" in out, out[-460:])
        check("caliber: it prices both readings so neither is assumed",
              "reasoning on top" in out, out[-400:])
        check("caliber: the calls land in the shared spend journal",
              (tmp / "s.jsonl").exists()
              and '"caliber-' in (tmp / "s.jsonl").read_text(encoding="utf-8"),
              "journal")

        # The same model, the same day: this is not a new measurement, it is a
        # second bill for the first one. The journal is keyed by (day, model)
        # precisely so that a re-run notices, instead of handing out a fresh
        # two-call allowance every time the command is typed.
        with serving([reply] * 6) as srv2:
            with env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv2),
                     RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake"):
                code2, out2 = _run_caliber(["--confirm", "--spend-ledger",
                                            str(tmp / "s.jsonl")])
        check("caliber: a second run the same day is refused", code2 == 3,
              f"exit={code2}\n{out2[-300:]}")
        check("caliber: and it says the calls are already spent, not that the "
              "model is broken", "already spent" in out2, out2[-300:])
        check("caliber: nothing was sent on the refused run",
              len(srv2.seen) == 0, str(len(srv2.seen)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_caliber_probe_refuses_without_confirm():
    """A guard that only installs itself after the first expensive mistake is
    not a guard. The refusal has to come before anything is spent -- and it has
    to be a sentence, not a traceback."""
    code, out = _run_caliber([])
    check("caliber: no --confirm, no spend", code == 3, f"exit={code}")
    check("caliber: it says so", "refusing to spend" in out, out[:90].strip())
    check("caliber: nothing was installed on the llm module", llm._guard is None)

    # --confirm, but no endpoint. This must be a refusal with a reason, not a
    # traceback from inside the first request: an unconfigured backend failing
    # after the guard has written a reservation looks like a spend problem.
    with env():
        code, out = _run_caliber(["--confirm"])
    check("caliber: a confirmed run with no backend exits 3", code == 3,
          f"exit={code}")
    check("caliber: and names the missing configuration",
          "backend is not configured" in out, out[-160:].strip())
    check("caliber: without installing a guard or writing a journal",
          llm._guard is None)


# The RRSI_* set that existed when this file was imported. The hygiene check
# below asks "did the suite *introduce* a key", not "is the operator's shell
# clean": an operator who sourced a .env before running the tests is doing
# exactly what the README tells them to, and a test that fails for it is
# accusing the wrong party.
_AT_IMPORT = frozenset(k for k in os.environ if k.startswith("RRSI_"))


def test_no_network_was_needed():
    check("offline: the tests introduced no RRSI_* variable",
          frozenset(k for k in os.environ if k.startswith("RRSI_")) <= _AT_IMPORT)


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
               test_the_token_cap_counts_input_and_output_together,
               test_the_journal_restores_spend_across_processes,
               test_a_failed_attempt_still_consumes_the_cap,
               test_the_search_roles_are_never_called,
               test_an_arm_that_never_ran_is_not_a_zero,
               test_the_entry_point_refuses_before_it_spends,
               test_a_restarted_run_cannot_buy_a_second_budget,
               test_a_dry_run_measures_the_pipeline_for_free,
               test_one_ticket_is_a_valid_smoke_run,
               test_a_pilot_sample_is_named_in_the_formal_comparison,
               test_a_moved_branch_does_not_reuse_old_trials,
               test_the_paid_path_runs_end_to_end_against_a_local_endpoint,
               test_usage_caliber_fields_reach_the_report,
               test_a_money_cap_is_a_cap_not_a_readout,
               test_the_money_cap_survives_a_restart,
               test_a_money_cap_without_a_price_is_refused,
               test_prices_without_a_cap_only_price_the_run,
               test_the_report_names_the_model_that_actually_answered,
               test_the_caliber_verdict_separates_inside_from_outside,
               test_the_probe_records_requested_and_served_separately_per_call,
               test_a_torn_journal_tail_is_charged_not_skipped,
               test_the_report_never_calls_an_uncertain_reservation_confirmed_spend,
               test_every_trial_of_a_k_run_settles_its_own_calls,
               test_a_reservation_that_never_settled_is_not_confirmed,
               test_the_cache_rate_brackets_the_bill_instead_of_guessing_it,
               test_the_report_says_which_address_answered,
               test_the_runner_refuses_and_names_what_is_missing,
               test_the_runner_pins_the_report_to_the_experiment_it_ran,
               test_the_journal_detects_edits_duplicates_and_dangling_settlements,
               test_two_processes_do_not_each_get_the_whole_budget,
               test_the_lock_survives_a_forced_kill_and_a_crash,
               test_a_second_probe_sends_nothing_when_the_journal_is_held,
               test_a_reservation_written_before_money_existed_is_not_free,
               test_a_torn_tail_that_appears_mid_run_is_sealed_once,
               test_refresh_treats_a_shrinking_journal_as_a_fault,
               test_provider_billed_is_unknown_until_supplied,
               test_the_caliber_probe_spends_two_calls_and_names_the_verdict,
               test_the_caliber_probe_refuses_without_confirm,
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
