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


class LLMPolicy:
    """The same protocol, backed by a real model.

    Used when `RRSI_CS_POLICY=llm`. The harness is byte-identical either way:
    it only ever sees `act()` returning a tool call or a final answer, so a
    scaffold evolved against the scripted brain still runs a real one.
    """

    name = "llm"

    def __init__(self, session: dict | None = None, model: str | None = None):
        self.session = session or {"customer_id": "C1", "member_id": "M2001"}
        self.model = model

    def _system(self, tools: list) -> str:
        return (
            "You are a customer-service agent. You have exactly these tools:\n"
            + "\n".join(f"- {t['name']}({', '.join(t['required'])}): {t['desc']}"
                        for t in tools)
            + f"\n\nSession: {json.dumps(self.session, ensure_ascii=False)}"
            "\n\nReply with exactly one JSON object and nothing else:\n"
            '{"tool": "<name>", "args": {...}}   to call a tool\n'
            '{"final": "<reply to the user>"}     to answer the user')

    def act(self, text: str, observations: list, tools: list | None = None,
            system: str | None = None) -> dict:
        from rrsi.llm import generate
        tools = tools or self.tools
        convo = [f"USER: {text}"]
        for o in observations:
            convo.append("OBSERVATION: " + json.dumps(o, ensure_ascii=False))
        if observations and not observations[-1].get("ok"):
            failed = observations[-1]
            convo.append("RETRY GUIDANCE: the last call failed with code "
                         f"{failed.get('code')}. Read its hint and change your "
                         "approach instead of repeating the same call.")
        convo.append("Next action:")
        raw = generate("\n".join(convo), system=system or self._system(tools),
                       json_only=True, model=self.model)
        try:
            out = json.loads(raw)
        except json.JSONDecodeError:
            return {"final": "抱歉，我暂时无法处理。"}
        return out if isinstance(out, dict) else {"final": "抱歉，我暂时无法处理。"}

    def compose(self, observations: list) -> str:
        last = observations[-1] if observations else None
        if not last or not last.get("ok"):
            return "抱歉，暂时无法处理您的请求。"
        return render(last["data"])


def build(name: str | None = None, session: dict | None = None):
    import os
    name = (name or os.environ.get("RRSI_CS_POLICY") or "scripted").lower()
    return LLMPolicy(session) if name == "llm" else ScriptedPolicy(session)
