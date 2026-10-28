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
"""The FROZEN policy: the "model" whose capability the harness wraps.

Two implementations of the same two-method protocol:

    plan(text)              -> [{"tool": name, "args": {...}}, ...]
    act(text, observations) -> next tool call, or {"final": text}
    compose(observations)   -> the reply sent to the user

`ScriptedPolicy` is a deterministic stand-in with the competence of a mediocre
first-pass agent: it recognises an intent, extracts an order id, and emits a
fixed plan; it never validates arguments, never retries, never decomposes a
two-goal message, and gives up on the first error. That is deliberate -- those
four gaps are exactly what the harness evolves to cover, and with a scripted
brain the improvement has to come from the interface and the control flow, not
from better prose.

`LLMPolicy` drives a real model through the same protocol, so the harness and
the domain are identical whether the brain is scripted or real. It uses
`rrsi.llm`, i.e. whatever backend `RRSI_BACKEND` selects.
"""

from __future__ import annotations

import json
import re

INTENTS = [
    ("refund", ("退款", "退货", "退钱")),
    ("exchange", ("兑换",)),
    ("kb", ("政策", "多久", "几天", "什么时候发", "可以退吗", "怎么退")),
    ("member", ("会员", "权益", "等级", "积分")),
    ("order", ("订单", "物流", "到哪", "状态", "签收")),
]

# A policy question that happens to contain a refund word is a KB question, not
# a refund request: no order id plus policy vocabulary means "tell me the rule".
POLICY_WORDS = ("多久", "几天", "政策", "可以退", "怎么退", "什么时候")

REWARD_BY_WORD = {"10元": "r10", "10 元": "r10", "50元": "r50", "50 元": "r50"}


def intent_of(text: str) -> str | None:
    for name, kws in INTENTS:
        if any(k in text for k in kws):
            return name
    return None


def order_id_of(text: str) -> str | None:
    m = re.search(r"O\d{4}", text.upper())
    return m.group(0) if m else None


def _reason(text: str) -> str:
    return "质量问题" if "质量" in text else "七天无理由"


class ScriptedPolicy:
    name = "scripted"

    def __init__(self, session: dict | None = None):
        self.session = session or {"customer_id": "C1", "member_id": "M2001"}

    def plan(self, text: str) -> list[dict]:
        it, oid = intent_of(text), order_id_of(text)
        if it == "refund" and oid is None and any(w in text for w in POLICY_WORDS):
            it = "kb"
        if it == "refund":
            return [{"tool": "get_order", "args": {"order_id": oid}},
                    {"tool": "create_refund",
                     "args": {"order_id": oid, "reason": _reason(text)}}]
        if it == "order":
            return [{"tool": "get_order", "args": {"order_id": oid}}]
        if it == "member":
            return [{"tool": "get_member",
                     "args": {"member_id": self.session["member_id"]}}]
        if it == "exchange":
            rid = next((v for k, v in REWARD_BY_WORD.items() if k in text), "r10")
            return [{"tool": "redeem_points",
                     "args": {"member_id": self.session["member_id"],
                              "reward_id": rid}}]
        if it == "kb":
            return [{"tool": "search_kb", "args": {"query": text}}]
        return []

    def act(self, text: str, observations: list, tools: list | None = None,
            system: str | None = None) -> dict:
        steps = self.plan(text)
        i = len(observations)
        return dict(steps[i]) if i < len(steps) else {"final": self.compose(observations)}

    def compose(self, observations: list) -> str:
        if not observations:
            return "您好，请问需要什么帮助？"
        last = observations[-1]
        if not last.get("ok"):
            return f"抱歉，暂时无法处理您的请求：{last.get('message')}。"
        return render(last["data"])


def render(data: dict) -> str:
    """Turn one tool result into user-facing text. Frozen wording: the harness
    can change which results it obtains, never how they are phrased."""
    if data.get("existing"):
        return (f"该订单已有退款单 {data['refund_id']}，金额 {data['amount']} 元，"
                f"状态{data.get('status_cn', '审核中')}。")
    if "refund_id" in data:
        return (f"已为您提交退款申请：退款单号 {data['refund_id']}，"
                f"订单 {data['order_id']}，金额 {data['amount']} 元，"
                f"状态{data.get('status_cn', '审核中')}。")
    if "voucher" in data:
        return (f"兑换成功：{data.get('reward', '优惠券')}，券码 {data['voucher']}，"
                f"剩余积分 {data.get('points_left')}。")
    if "tier" in data:
        return (f"您当前是{data.get('tier_cn', data['tier'])}会员，"
                f"积分 {data.get('points')}，权益：{'、'.join(data.get('benefits') or [])}。")
    if "answer" in data:
        return f"根据《{data.get('title')}》：{data['answer']}"
    if "orders" in data:
        rows = "；".join(f"{o['order_id']} {o['status_cn']}" for o in data["orders"])
        return f"您名下的订单：{rows}。" if rows else "您名下暂无订单。"
    if "order_id" in data and "status_cn" in data:
        item = data.get("item")
        head = f"订单 {data['order_id']}" + (f"（{item}）" if item else "")
        tail = f"，金额 {data['amount']} 元" if "amount" in data else ""
        return f"{head}当前状态：{data['status_cn']}{tail}。"
    return f"已完成：{json.dumps(data, ensure_ascii=False)}"


class LedgerCorrupt(RuntimeError):
    """The spend journal cannot be trusted, so no request may be authorised.

    Lives here rather than in `probe.py` because it has to survive the policy's
    exception handling: `act()` wraps everything else into `PolicyError`, and a
    corrupted ledger recorded as "the policy raised" would look like an endpoint
    problem and be re-tried on the next ticket. Distinct from a budget stop on
    purpose -- "out of budget" is a normal end of a run, while "the ledger is
    inconsistent" is a state a human has to look at.
    """


class PolicyError(RuntimeError):
    """The policy failed to produce a decision (transport, auth, bad reply).

    Deliberately distinct from anything the harness can raise: a paid run whose
    score is 0 because the endpoint 401'd must not be read as a harness that
    regressed. `adapter.run` labels the trial "policy raised" for this type.
    """


class LLMPolicy:
    """The same protocol, backed by a real model.

    Used when `RRSI_CS_POLICY=llm`. The harness is byte-identical either way:
    it only ever sees `act()` returning a tool call or a final answer, so a
    scaffold evolved against the scripted brain still runs a real one.

    Unlike the scripted brain this one costs money and is not deterministic, so
    it also accumulates the endpoint's own token counts in `spent` -- the domain
    reports them separately from the harness's declared `TOKENS_PER_*` budget,
    because a harness that inflates its own budget should not also be able to
    hide the real bill.
    """

    name = "llm"

    def __init__(self, session: dict | None = None, model: str | None = None,
                 retries: int = 1, max_tokens: int = 512):
        self.session = session or {"customer_id": "C1", "member_id": "M2001"}
        self.model = model
        # One attempt by default: a probe that silently retries a 429 six times
        # spends six times what it reported. `max_tokens` is small on purpose --
        # an action is a JSON object of a few dozen tokens, and inheriting the
        # 20k search default would be an invitation to bill 20k per decision.
        self.retries = max(1, int(retries))
        self.max_tokens = int(max_tokens)
        self.spent = {"input": 0, "output": 0, "calls": 0}
        self.degraded = 0            # replies that were not a usable action


    # The protocol lives in the harness's own prompt file so that it is part of
    # the evolvable surface; this method is only the fallback for callers that
    # drive the policy without a harness (tests, probes).
    def _system(self, tools: list) -> str:
        return (
            "You are a customer-service agent. You have exactly these tools:\n"
            + "\n".join(f"- {t['name']}({', '.join(t['required'])}): {t['desc']}"
                        for t in tools)
            + f"\n\nSession: {json.dumps(self.session, ensure_ascii=False)}"
            "\n\nReply with exactly one JSON object and nothing else:\n"
            '{"tool": "<name>", "args": {...}}   to call a tool\n'
            '{"final": "<reply to the user>"}     to answer the user')

    def _prompt(self, text: str, observations: list) -> str:
        convo = [f"USER: {text}"]
        for o in observations:
            convo.append("OBSERVATION: " + json.dumps(o, ensure_ascii=False))
        if observations and not observations[-1].get("ok"):
            failed = observations[-1]
            convo.append("RETRY GUIDANCE: the last call failed with code "
                         f"{failed.get('code')}. Read its hint and change your "
                         "approach instead of repeating the same call.")
        convo.append("Next action:")
        return "\n".join(convo)

    def _facing(self, system: str | None, tools: list) -> str:
        """The system message, with the session always present.

        The harness may pass its own prose -- that is the `prompt` component it
        evolves -- but it cannot be allowed to declare the customer's identity
        away. It used to: `act` sent `system or self._system(tools)`, so an
        H_0/H_evo prompt replaced the only place `member_id` appeared, while
        that same prompt said "ask the user for a missing member id". The model
        then asked for an id it had been given, which is a defect in the
        environment, not in the agent -- and one that hits both arms identically,
        so no score could ever reveal it.
        """
        body = system or (
            "You are a customer-service agent. You have exactly these tools:\n"
            + "\n".join(f"- {t['name']}({', '.join(t['required'])}): {t['desc']}"
                        for t in tools))
        return (body
                + f"\n\nSession: {json.dumps(self.session, ensure_ascii=False)}"
                "\nThe session is authoritative: an id in it is already known, "
                "so never ask the user for one."
                "\n\nReply with exactly one JSON object and nothing else:\n"
                '{"tool": "<name>", "args": {...}}   to call a tool\n'
                '{"final": "<reply to the user>"}     to answer the user')

    def act(self, text: str, observations: list, tools: list | None = None,
            system: str | None = None) -> dict:
        from rrsi import llm
        raw = None
        try:
            # The system message is the stable prefix (harness prompt + tool
            # list), so automatic prefix caching works without cache_prefix --
            # passing both would duplicate the text in the request.
            raw = llm.generate(self._prompt(text, observations),
                               system=self._facing(system, tools or []),
                               json_only=True, model=self.model,
                               temperature=0.0, max_retries=self.retries,
                               max_tokens=self.max_tokens)
        except llm.BudgetExceeded:
            # A local limit is not a policy failure: it must stop the whole run,
            # not be recorded as one ticket scoring 0 and then be retried for the
            # remaining tickets.
            raise
        except LedgerCorrupt:
            # Same reasoning as a spend stop, for the same reason: this is about
            # the bookkeeping, not the model.
            raise
        except Exception as e:                                # noqa: BLE001
            raise PolicyError(f"{type(e).__name__}: {e}") from None
        u = llm.last_usage()
        self.spent["calls"] += 1
        if u:
            self.spent["input"] += u.get("input", 0)
            self.spent["output"] += u.get("output", 0)
            # Absent when the provider does not break them out; kept absent
            # rather than defaulted to 0, so a report can say "not reported".
            for extra in ("cached", "reasoning"):
                if u.get(extra):
                    self.spent[extra] = self.spent.get(extra, 0) + int(u[extra])
        # Which model actually answered, per the reply's own `model` field. A
        # compatible endpoint can serve an alias, pin a different version, or
        # route by load, so the id we asked for is a request and this is the
        # answer. Kept as a set of names rather than a counter: the useful fact
        # is "every reply came from one unexpected model", not how many.
        served = (llm.last_meta() or {}).get("served")
        if served:
            names = self.spent.setdefault("served", [])
            if served not in names:
                names.append(served)
        # One record per call, not per episode. The report only needs the set of
        # names, but a reconciliation against a provider's request log needs the
        # whole row: which id was asked for, which answered, the response id to
        # match on, why it stopped, and the `usage` object exactly as sent --
        # including any field this code does not know about. Dropping the
        # unknown fields here would make "the provider never reported reasoning
        # tokens" indistinguishable from "the provider reported them under a
        # name we did not read".
        #
        # `req` is the ledger's authorisation id for this very request. It is
        # what lets the journal pair a `reserve` with its `settle`; a run of
        # totals without it cannot tell a retried request from a double-charged
        # one.
        meta = llm.last_meta() or {}
        row = {k: meta[k] for k in
               ("requested", "served", "id", "endpoint", "finish", "fp",
                "usage_raw")
               if meta.get(k) is not None}
        row.update({"req": llm.last_request_id(),
                    "input": int((u or {}).get("input") or 0),
                    "output": int((u or {}).get("output") or 0)})
        for extra in ("cached", "reasoning"):
            if (u or {}).get(extra):
                row[extra] = int(u[extra])
        self.spent.setdefault("calls_log", []).append(row)
        if row:
            self.spent.setdefault("evidence", []).append(row)
        return self._parse(raw)

    def _parse(self, raw: str | None) -> dict:
        """A model reply is untrusted input: it may be prose, a fence, an array,
        or a tool call with a non-object `args`. Degrade to a final answer
        instead of letting the harness die on a KeyError, but count it."""
        try:
            out = json.loads(raw or "")
        except (json.JSONDecodeError, TypeError):
            self.degraded += 1
            return {"final": "抱歉，我暂时无法处理。"}
        if not isinstance(out, dict):
            self.degraded += 1
            return {"final": "抱歉，我暂时无法处理。"}
        if "final" in out:
            return {"final": str(out["final"])}
        if "tool" in out:
            args = out.get("args")
            if args is None:
                args = {}
            elif not isinstance(args, dict):
                # e.g. {"tool": "get_order", "args": "O1001"}
                args = {"order_id": str(args)} if str(out["tool"]).endswith(
                    "_order") else {}
            return {"tool": str(out["tool"]), "args": args}
        self.degraded += 1
        return {"final": "抱歉，我暂时无法处理。"}

    def compose(self, observations: list) -> str:
        last = observations[-1] if observations else None
        if not last or not last.get("ok"):
            return "抱歉，暂时无法处理您的请求。"
        return render(last["data"])


def build(name: str | None = None, session: dict | None = None):
    import os
    if isinstance(name, dict):
        # `build(session)` positionally: the session is the argument everyone
        # passes, so accept it there instead of dying on `dict.lower()`.
        name, session = None, name
    name = (name or os.environ.get("RRSI_CS_POLICY") or "scripted").lower()
    if name == "llm":
        return LLMPolicy(
            session,
            model=os.environ.get("RRSI_CS_MODEL") or None,
            retries=int(os.environ.get("RRSI_CS_RETRIES") or 1),
            max_tokens=int(os.environ.get("RRSI_CS_MAX_TOKENS") or 512),
        )
    return ScriptedPolicy(session)
