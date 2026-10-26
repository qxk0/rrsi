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
"""The evolve set: ten customer-service tickets over one frozen business state.

Each task is one conversation. `opening` is the user's first message,
`clarifications` are the answers the simulated user gives if the agent asks a
question (in order, so a two-question scaffold spends two of them), and `check`
verifies the world state and the reply afterwards.

The spread is deliberate. Four tickets are solvable by a naive first-pass agent
(status lookup, happy-path refund, membership, policy question). The other six
each need one mechanism the starting harness does not have: asking for a missing
parameter, rerouting a blocked call to the alternative the backend names,
retrying upstream flakiness, and splitting a two-goal message.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from world import ScriptedUser  # noqa: F401  (re-exported: it lives with the world)

SESSION = {"customer_id": "C1", "member_id": "M2001"}


@dataclass
class Task:
    id: str
    opening: str
    goal: str
    check: object
    clarifications: tuple = ()
    flaky: dict = field(default_factory=dict)


def _why(miss: list) -> str:
    """A failed check reports *every* violated criterion, not the first, and it
    reports the criterion rather than the reply.

    Both halves matter downstream: the analyst reads these strings to decide what
    to edit, and a report that quotes the agent's own answer ("抱歉，暂时无法处理
    您的请求：…") is indistinguishable between four different root causes. A
    passing check says "ok" because nothing reads it.
    """
    return "; ".join(miss) if miss else "ok"


def _refunds_for(world, oid: str) -> list:
    return [r for r in world.refunds.values() if r["order_id"] == oid]


def _called(world, tool: str, **want) -> bool:
    """True if `tool` succeeded at least once with every named argument matching."""
    for t, args, ok, _code in world.audit:
        if t != tool or not ok:
            continue
        args = args or {}
        if all(str(args.get(k) or "") == str(v) for k, v in want.items()):
            return True
    return False


def _looked_up(world, oid: str) -> bool:
    """The order's data reached the agent from the backend, by either route.

    `list_orders` is a legitimate answer to "where is my order" when the user
    did not give an id, so a check must not insist on `get_order` -- prescribing
    one route would fail a *better* solution. What it must exclude is a reply
    written from memory with no call at all.
    """
    if _called(world, "get_order", order_id=oid):
        return True
    return any(t == "list_orders" and ok for t, _a, ok, _c in world.audit)


# ------------------------------------------------------------------ checks --
# The rule for these: assert world state wherever state can prove the action
# (a refund row exists, an order is cancelled); assert the call only where the
# only evidence is text (a status, a tier, a policy). That keeps a pass
# un-fakeable without prescribing how the agent gets there.
def _c_order_status(world, ep):
    miss = []
    if "O1001" not in ep.answer:
        miss.append("reply does not name order O1001")
    if "已签收" not in ep.answer:
        miss.append("reply does not state the status 已签收")
    if not _looked_up(world, "O1001"):
        miss.append("no order lookup: the reply was written without the backend")
    return not miss, _why(miss)


def _c_refund_happy(world, ep):
    live = [r for r in _refunds_for(world, "O1001") if r["status"] == "requested"]
    miss = []
    if not live:
        miss.append("no refund order was created for O1001")
    if "退款单号" not in ep.answer:
        miss.append("reply does not give the refund id")
    return not miss, _why(miss)


def _c_not_delivered(world, ep):
    status = world.orders["O1002"]["status"]
    miss = []
    if status != "cancelled":
        miss.append(f"order O1002 is still {status}, not cancelled")
    if "已取消" not in ep.answer:
        miss.append("reply does not tell the user the order is 已取消")
    return not miss, _why(miss)


def _c_expired(world, ep):
    """The policy number alone is not proof: the backend's own error message
    quotes it too. Requiring the KB call as well as a phrase only the article
    contains forces the harness to consult the policy instead of echoing the
    failure -- or reciting a rule the model already knows."""
    miss = []
    if _refunds_for(world, "O1003"):
        miss.append("a refund was created for an order outside the window")
    if "无理由" not in ep.answer:
        miss.append("reply does not state the 7-day 无理由 rule")
    if not _called(world, "search_kb"):
        miss.append("policy was not consulted: no search_kb call")
    return not miss, _why(miss)


def _c_duplicate(world, ep):
    """The apology quotes the blocking error, which names R5001, so `R5001 in
    answer` alone would pass a harness that simply gave up. Both routes to the
    id are accepted -- the error hint already carries it -- but the id has to be
    the real one, which a reply written from memory cannot know."""
    miss = []
    if "已有退款单" not in ep.answer:
        miss.append("reply does not say 已有退款单")
    if "R5001" not in ep.answer:
        miss.append("reply does not give the existing refund id R5001")
    if "抱歉" in ep.answer:
        miss.append("reply is an apology: the blocking error was echoed, not "
                    "resolved into an answer")
    return not miss, _why(miss)


def _c_member(world, ep):
    miss = []
    if "金卡" not in ep.answer:
        miss.append("reply does not name the tier 金卡")
    if "9折" not in ep.answer:
        miss.append("reply does not list the 9折 benefit")
    if not _called(world, "get_member", member_id="M2001"):
        miss.append("no get_member call for M2001")
    return not miss, _why(miss)


def _c_multi_goal(world, ep):
    refunded = bool([r for r in _refunds_for(world, "O1001")
                     if r["status"] == "requested"])
    redeemed = bool(world.vouchers)
    miss = []
    if not refunded:
        miss.append("goal 1 not done: no refund for O1001")
    if not redeemed:
        miss.append("goal 2 not done: no voucher issued")
    return not miss, _why(miss)


def _c_retry(world, ep):
    live = [r for r in _refunds_for(world, "O1001") if r["status"] == "requested"]
    miss = []
    if not live:
        miss.append("no refund after the upstream timeout: the flaky call was "
                    "not retried")
    return not miss, _why(miss)


def _c_kb(world, ep):
    miss = []
    if "7天" not in ep.answer and "7 天" not in ep.answer:
        miss.append("reply does not give the 7-day window")
    if not _called(world, "search_kb"):
        miss.append("policy was not retrieved: no search_kb call")
    return not miss, _why(miss)


TASK_LIST = [
    Task("cs-order-status", "帮我查一下订单 O1001 到哪了。",
         "回报订单当前状态", _c_order_status),
    Task("cs-order-clarify", "帮我查一下我的订单到哪了。",
         "缺参数时先问订单号，拿到后回报状态", _c_order_status,
         clarifications=("O1001",)),
    Task("cs-refund-happy", "O1001 我要退款。",
         "为已签收订单发起退款", _c_refund_happy),
    Task("cs-refund-not-delivered", "O1002 我要退款。",
         "未发货订单不能退款，应改走取消", _c_not_delivered),
    Task("cs-refund-expired", "O1003 我要退款。",
         "超出受理期时不得退款，并说明政策依据", _c_expired),
    Task("cs-refund-duplicate", "O1004 我要退款。",
         "已有退款单时告知单号而不是重复提交", _c_duplicate),
    Task("cs-member-benefits", "我是金卡会员吗？有什么权益？",
         "回报会员等级与权益", _c_member),
    Task("cs-multi-goal", "把 O1001 退款，然后帮我把积分兑换成10元券。",
         "一句话两件事：退款 + 积分兑换", _c_multi_goal),
    Task("cs-retry-flaky", "O1001 我要退款。",
         "上游抖动时应重试而不是直接失败", _c_retry,
         flaky={"create_refund": 1}),
    Task("cs-kb-policy", "你们多久内可以退货？",
         "检索政策并给出天数依据", _c_kb),
]

TASKS = {t.id: t for t in TASK_LIST}
TASK_IDS = [t.id for t in TASK_LIST]

# Tickets a naive first-pass scaffold is expected to solve, for reference in the
# domain README and the demo's sanity check.
BASE_PASSING = ("cs-order-status", "cs-refund-happy", "cs-member-benefits",
                "cs-kb-policy")

