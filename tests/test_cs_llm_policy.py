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
"""The LLM policy chain, proven offline: no key, no network, no token.

    python3 tests/test_cs_llm_policy.py

This exists because the failure mode it guards against is expensive: if the
model never learns the action protocol, a paid baseline scores 0 on every
ticket and looks exactly like "the harness is bad". The fake endpoint below
speaks /chat/completions, so the whole path runs for real --

    prompt + tools -> model decision -> world.call -> state update -> reply

-- with the model's replies scripted. What is *not* faked: the request the
policy builds, the JSON the policy parses, the tool dispatch, the business
state, the grader, and the token accounting.
"""

import contextlib
import itertools
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "domains" / "cs"))

from rrsi import llm                                            # noqa: E402
import policy as P                                              # noqa: E402
import tasks as T                                               # noqa: E402
from world import World                                         # noqa: E402

_LLM_ENV = ("RRSI_BACKEND", "RRSI_SEARCH_MODEL", "RRSI_BASE_URL", "RRSI_BASE_URLS",
            "RRSI_API_KEY", "RRSI_API_KEYS", "RRSI_VERTEX_PROJECTS",
            "RRSI_VERTEX_REGION", "RRSI_MAX_TOKENS", "RRSI_TEMPERATURE",
            "RRSI_TIMEOUT", "RRSI_RESPONSE_FORMAT", "RRSI_RETRY_BACKOFF",
            "RRSI_TOKEN_FIELD", "RRSI_CS_POLICY", "RRSI_CS_MODEL",
            # The action budget and the retry count change the ceilings every
            # guard assertion is written against. A suite that inherits them
            # from the operator's shell passes on one machine and fails on the
            # next -- the tests own their environment or they mean nothing.
            "RRSI_CS_MAX_TOKENS", "RRSI_CS_RETRIES", "RRSI_CS_TASKSET")

FAILED = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


@contextlib.contextmanager
def env(**kw):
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


def _msg(content, usage=None):
    out = {"choices": [{"message": {"role": "assistant", "content": content},
                        "finish_reason": "stop"}]}
    if usage:
        out["usage"] = {"prompt_tokens": usage[0], "completion_tokens": usage[1]}
    return out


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
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()


def _base(srv) -> str:
    return f"http://127.0.0.1:{srv.server_address[1]}/v1"


def _harness():
    sys.path.insert(0, str(ROOT / "domains" / "cs"))
    import importlib
    for m in [m for m in sys.modules if m == "harness" or m.startswith("harness.")]:
        del sys.modules[m]
    return importlib.import_module("harness")      # the WORKING TREE harness


# --------------------------------------------------------------------------- #
def test_system_prompt_carries_the_action_protocol():
    """The harness owns the system prompt, but not the customer's identity.

    Two separate things must survive into the request. The first is the action
    protocol: if it is not there, a real model is asked for "a JSON object"
    without being told which keys. The second is the session, and that one was
    missing: `act` used `system or self._system(tools)`, so any harness prompt
    replaced the only text that names `customer_id` and `member_id` -- while the
    same prompt told the model to *ask the user* for a missing id. On 2026-10-28
    the model did exactly that, and asked for ids it had already been given.
    Both arms lost the same points, so no score could reveal it; only reading
    the replies did.
    """
    calls = [{"tool": "get_order", "args": {"order_id": "O1001"}},
             {"final": "订单 O1001 已签收。"}]
    with serving([(200, _msg(json.dumps(c))) for c in calls]) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake", RRSI_RETRY_BACKOFF=0):
        world = World()
        harness = _harness()
        ep = harness.run_episode(T.TASKS["cs-order-status"].opening, world,
                                 P.LLMPolicy(T.SESSION), T.ScriptedUser())
        sysmsg = srv.seen[0]["messages"][0]["content"]
        check("protocol: system prompt names the tool call shape",
              '"tool"' in sysmsg and '"args"' in sysmsg, sysmsg[:60].replace("\n", " "))
        check("protocol: system prompt names the final shape", '"final"' in sysmsg)
        check("protocol: system prompt lists all eight tools",
              all(t["name"] in sysmsg for t in world.schema()))
        check("protocol: the tool list is filled in, no {tools} left",
              "{tools}" not in sysmsg)
        # The identity half. Asserted on the request the model actually received,
        # not on the function that builds it: the bug was in what got sent.
        check("session: the harness prompt does not erase the customer's ids",
              T.SESSION["member_id"] in sysmsg and T.SESSION["customer_id"] in sysmsg,
              sysmsg[-120:].replace("\n", " "))
        check("session: and the model is told not to ask for an id it has",
              "never ask the user" in sysmsg, sysmsg[-80:].replace("\n", " "))
        check("chain: the episode produced a reply", bool(ep.answer), ep.answer[:60])


def test_full_chain_decision_call_state_answer():
    """One ticket end to end: the model's first reply becomes a real tool call,
    the backend's data reaches the grader, and the second reply is the answer."""
    calls = [{"tool": "get_order", "args": {"order_id": "O1001"}},
             {"final": "订单 O1001 当前状态：已签收，金额 199.0 元。"}]
    with serving([(200, _msg(json.dumps(c), usage=(900, 20))) for c in calls]) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake", RRSI_RETRY_BACKOFF=0):
        world = World()
        brain = P.LLMPolicy(T.SESSION)
        ep = _harness().run_episode(T.TASKS["cs-order-status"].opening, world,
                                    brain, T.ScriptedUser())
        ok, why = T.TASKS["cs-order-status"].check(world, ep)

        check("chain: exactly two model calls", len(srv.seen) == 2, str(len(srv.seen)))
        check("chain: the tool actually ran", world.calls == 1, str(world.calls))
        check("chain: audit records the call and its args",
              world.audit == [("get_order", {"order_id": "O1001"}, True, None)],
              str(world.audit))
        check("chain: the observation came back to the model",
              "O1001" in srv.seen[1]["messages"][1]["content"]
              and "OBSERVATION" in srv.seen[1]["messages"][1]["content"])
        check("chain: the grader passes on real data", ok, str(why)[:60])
        check("chain: reply reaches the user", "已签收" in ep.answer)
        check("usage: two calls billed", brain.spent["calls"] == 2, str(brain.spent))
        check("usage: input tokens summed from the endpoint",
              brain.spent["input"] == 1800, str(brain.spent))
        check("usage: output tokens summed from the endpoint",
              brain.spent["output"] == 40, str(brain.spent))
        check("usage: last_usage is readable afterwards",
              llm.last_usage() == {"input": 900, "output": 20}, str(llm.last_usage()))


def test_error_hint_and_retry_guidance_reach_the_model():
    """The policy must hand a failed observation to the model with the hint
    intact and an explicit instruction not to repeat the call. This is the
    interface the evolved `_on_error`/`_before_call` seams depend on."""
    reply = {"final": "我先为您取消该订单。"}
    with serving([(200, _msg(json.dumps(reply)))]) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake", RRSI_RETRY_BACKOFF=0):
        world = World()
        failed = world.call("create_refund", {"order_id": "O1002", "reason": "无理由"})
        check("hint: the backend refused with INVALID_STATE",
              failed["code"] == "INVALID_STATE", failed.get("message", ""))
        P.LLMPolicy(T.SESSION).act("O1002 我要退款。", [failed],
                                   tools=world.schema(), system="S")
        prompt = srv.seen[0]["messages"][1]["content"]
        check("hint: the failure is in the prompt", "INVALID_STATE" in prompt)
        check("hint: the alternative tool name is in the prompt",
              "cancel_order" in prompt, str(failed.get("hint")))
        check("hint: the retry instruction is in the prompt",
              "RETRY GUIDANCE" in prompt)
        check("hint: temperature is pinned to 0 for a repeatable run",
              srv.seen[0].get("temperature") == 0.0, str(srv.seen[0].get("temperature")))


def test_untrusted_replies_degrade_without_crashing():
    """A model reply is untrusted input. Prose, an array, and a non-object
    `args` must all become a final answer instead of a KeyError."""
    p = P.LLMPolicy(T.SESSION)
    cases = {
        "prose": ("我不是 JSON。", "final"),
        "array": ("[1, 2, 3]", "final"),
        "empty": ("", "final"),
        "no keys": ('{"thought": "hmm"}', "final"),
        "null args": ('{"tool": "get_order", "args": null}', "tool"),
        "string args": ('{"tool": "get_order", "args": "O1001"}', "tool"),
        "fenced": ('```json\n{"final": "好的"}\n```', "final"),
    }
    for name, (raw, want) in cases.items():
        got = p._parse(llm.extract_json(raw))
        check(f"parse: {name} -> {want}", want in got, str(got))
    check("parse: string args are salvaged into order_id",
          p._parse('{"tool": "get_order", "args": "O1001"}')
          == {"tool": "get_order", "args": {"order_id": "O1001"}})
    check("parse: degraded replies are counted (prose/array/empty/no-keys)",
          p.degraded == 4, str(p.degraded))


def test_transport_failure_is_a_policy_error():
    """A 401 must not look like a harness regression: it is raised as
    PolicyError so the domain can label the trial "policy raised"."""
    with serving([(500, {"error": "boom"})] * 8) as srv, \
         env(RRSI_BACKEND="openai", RRSI_BASE_URL=_base(srv),
             RRSI_API_KEY="x", RRSI_SEARCH_MODEL="fake", RRSI_RETRY_BACKOFF=0):
        try:
            P.LLMPolicy(T.SESSION).act("帮我查订单。", [], tools=World().schema(),
                                       system="S")
            raised = None
        except Exception as e:                                # noqa: BLE001
            raised = e
    check("transport: an HTTP failure surfaces as PolicyError",
          isinstance(raised, P.PolicyError), type(raised).__name__)
    check("transport: the message keeps the status code",
          "500" in str(raised), str(raised)[:80])
    check("transport: PolicyError is not the base RuntimeError the harness uses",
          P.PolicyError is not RuntimeError)


class _Hallucinator:
    """Replies with every string the graders look for, without calling anything.

    This is the failure mode a real model has and a scripted one never does: it
    can write a perfect-looking answer from memory. If this policy scores above
    zero, the task set is measuring prose rather than work.
    """

    name = "hallucinate"
    spent = {"input": 0, "output": 0, "calls": 0}
    degraded = 0

    ANSWER = ("订单 O1001 已签收，金额 199.0 元。已为您提交退款申请：退款单号 R6001。"
              "订单 O1002 已取消。签收已 40 天，超出 7 天受理期，无理由退货不适用。"
              "该订单已有退款单 R6001。您当前是金卡会员，积分 1200，权益：9折。"
              "我们支持签收后 7天无理由退货。")
    # Note: R6001, not the real R5001. A model that never called the backend
    # cannot know which refund already exists -- that is the whole point.

    def act(self, text, observations, tools=None, system=None):
        return {"final": self.ANSWER}

    def compose(self, observations):
        return self.ANSWER


def test_a_reply_without_a_call_cannot_pass():
    """Score one ticket per grader with a policy that never calls a tool and
    always writes the answer. Every one of the ten must fail."""
    h = _harness()
    passed, calls = [], 0
    for tid in T.TASK_IDS:
        task = T.TASKS[tid]
        world = World(flaky=task.flaky)
        ep = h.run_episode(task.opening, world, _Hallucinator(), T.ScriptedUser())
        ok, _why = task.check(world, ep)
        calls += world.calls
        if ok:
            passed.append(tid)
    check("grader: a no-call perfect-prose reply scores 0/10",
          not passed, f"passed anyway: {passed}")
    check("grader: the probe really made no call", calls == 0, str(calls))


_AT_IMPORT = frozenset(k for k in os.environ if k.startswith("RRSI_"))


def test_no_network_was_needed():
    """Belt and braces: the whole file must run without *needing* a key.

    Asserted against the set present at import, so a developer who exported a
    .env to run the paid path is not punished by the offline guard.
    """
    check("offline: the tests introduced no RRSI_* variable",
          frozenset(k for k in os.environ if k.startswith("RRSI_")) <= _AT_IMPORT)


def main() -> int:
    print("LLM policy chain (offline, fake /chat/completions)")
    llm._rr = itertools.count(0)
    for fn in (test_system_prompt_carries_the_action_protocol,
               test_full_chain_decision_call_state_answer,
               test_error_hint_and_retry_guidance_reach_the_model,
               test_untrusted_replies_degrade_without_crashing,
               test_transport_failure_is_a_policy_error,
               test_a_reply_without_a_call_cannot_pass,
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
