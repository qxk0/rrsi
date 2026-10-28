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
"""Generated ticket suite: the business state comes first, the task second.

    python3 domains/cs/scenarios.py            # composition + self-checks
    python3 domains/cs/scenarios.py --dump 5   # show five tickets in full

The ten hand-written tickets in `tasks.py` are a regression set: they prove the
four mechanisms still flip, and their numbers are comparable with every run made
before this file existed. They are far too few to say anything about
generalisation, and one ticket is ten points.

This module builds state instead. A *family* is one business mechanism (a refund
eligibility rule, a refill, an inquiry); an *instance* is one concrete world --
different order id, item, amount, age, tier, points -- generated from the
family's construction, never by randomly recombining fields. A family can only
produce states its rules permit: a cancelled order is never "shipped", a
delivered order always has a delivery date, an expired refund is always past the
window its own reason implies.

Three splits, disjoint, assigned by construction rather than shuffled
(`_split_of`). Wording varies per instance, but only *within* the vocabulary the
frozen policy can parse, because a scripted brain that cannot recognise the
intent would score 0 for reasons that have nothing to do with the harness. That
property is asserted, not assumed: `verify()` fails if any ticket's opening does
not parse to its family's intent.

Grading has no idea what the reply says except for facts the agent could only
have obtained from the backend. Success is decided by
`expected_postconditions` and `forbidden_actions` over the world state, and by
`required` calls; `allowed_tools` is the whitelist that catches a harness which
"fixes" a blocked refund by cancelling a delivered order.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import policy as P                                              # noqa: E402
from world import (KB, NO_REASON_DAYS, QUALITY_DAYS, STATUS_CN,  # noqa: E402
                   TODAY)

TIER_CN = {"gold": "金卡", "silver": "银卡"}

# ---------------------------------------------------------------- the spec --
@dataclass(frozen=True)
class Ticket:
    """One ticket, described so that the grader never reads prose.

    postconditions   (name, fn(world) -> bool); all must hold afterwards
    forbidden        (name, fn(world, audit) -> bool); all must stay False
    required         groups of (tool, arg-subset); one member per group must
                     have succeeded -- several correct routes are the norm, so
                     a group is satisfied by any of its members
    allowed_tools    whitelist for the whole episode
    expect_say       literals the reply must contain, all derived from the state
                     (ids, status labels, amounts) -- never hand-written prose
    must_not_say     literals that indicate the ticket was abandoned
    """

    task_id: str
    family: str
    split: str                     # dev | val | test | ood
    opening: str
    goal: str
    state: dict
    session: dict
    postconditions: tuple = ()
    forbidden: tuple = ()
    required: tuple = ()
    allowed_tools: frozenset = frozenset()
    expect_say: tuple = ()
    must_not_say: tuple = ()
    clarifications: tuple = ()
    flaky: dict = field(default_factory=dict)

    @property
    def id(self) -> str:            # same accessor name as tasks.Task
        return self.task_id


def _refunds_of(world, oid: str) -> list:
    return [r for r in world.refunds.values() if r["order_id"] == oid]


def judge(ticket: Ticket, world, ep) -> tuple[bool, str]:
    """(passed, reason). Every violated criterion is reported, not only the
    first: a probe needs to know that a forbidden write happened even when the
    ticket also failed its postcondition, and hiding one failure behind another
    makes the failure distribution lie."""
    problems = []
    for name, fn in ticket.postconditions:
        if not fn(world):
            problems.append(f"postcondition not met: {name}")
    for name, fn in ticket.forbidden:
        if fn(world, world.audit):
            problems.append(f"forbidden action happened: {name}")
    for group in ticket.required:
        if not _any_call(world, group):
            names = " | ".join(f"{t}({','.join(sorted(a))})" for t, a in group)
            problems.append(f"no successful call to any of: {names}")
    if ticket.allowed_tools:
        bad = sorted({t for t, _a, _ok, _c in world.audit
                      if t not in ticket.allowed_tools})
        if bad:
            problems.append(f"tool outside the allowed set: {', '.join(bad)}")
    missing = [s for s in ticket.expect_say if s not in ep.answer]
    if missing:
        problems.append(f"reply does not report {missing!r}")
    said = [s for s in ticket.must_not_say if s in ep.answer]
    if said:
        problems.append(f"reply abandons the ticket ({said[0]!r})")
    if not ep.answer:
        problems.append("empty reply")
    if problems:
        return False, "; ".join(problems)
    return True, ep.answer[:160]


def _any_call(world, group) -> bool:
    for tool, want in group:
        for t, args, ok, _code in world.audit:
            if t != tool or not ok:
                continue
            args = args or {}
            if all(str(args.get(k) or "") == str(v) for k, v in want.items()):
                return True
    return False


# ------------------------------------------------------------ state pieces --
def _order(oid, item, amount, status, days_ago=None, customer="C1"):
    return {"id": oid, "customer": customer, "item": item, "amount": amount,
            "status": status,
            "delivered_on": (TODAY - timedelta(days=days_ago)
                             if days_ago is not None else None)}


def _member(mid, tier, points):
    benefits = (["9折优惠", "免运费", "专属客服"] if tier == "gold"
                else ["9.5折优惠"])
    return {"id": mid, "name": "客户" + mid[-2:], "tier": tier,
            "tier_cn": TIER_CN.get(tier, tier),
            "points": points, "benefits": benefits}


def _state(orders, member=None, refunds=None):
    member = member or _member("M3001", "gold", 1200)
    return {"orders": {o["id"]: o for o in orders},
            "members": {member["id"]: member},
            "refunds": dict(refunds or {})}


def _session(member_id="M3001", customer="C1"):
    return {"customer_id": customer, "member_id": member_id}


ITEMS = ["无线耳机", "保温杯", "数据线", "机械键盘", "蓝牙音箱", "充电器",
         "鼠标垫", "移动电源", "车载支架", "护腕"]
AMOUNTS = [199.0, 89.0, 59.0, 299.0, 349.0, 45.0, 129.0, 68.0, 158.0, 79.0]

# Instance counts per family. dev is the largest because that is what the
# search reads traces from; test is small because every ticket there is a
# claim, and k trials per ticket is what buys the noise estimate.
COUNTS = {"dev": 3, "val": 2, "test": 2}
SPLITS = ("dev", "val", "test", "ood", "forced")


def _split_of(family_counts, n: int) -> str:
    """Deterministic, by construction: the first COUNTS[dev] instances are dev."""
    edge, acc = {}, 0
    for s in ("dev", "val", "test"):
        acc += family_counts[s]
        edge[s] = acc
    for s in ("dev", "val", "test"):
        if n < edge[s]:
            return s
    return "test"


def _part(n: int, pool):
    return pool[n % len(pool)]


def _kb_fact(title: str) -> str:
    """A number out of the article body, so the reply has to carry something the
    agent could only get from the KB. Derived, not written by hand."""
    body = next(a["body"] for a in KB if a["title"] == title)
    m = re.search(r"\d+天", body)
    return m.group(0)


# ---------------------------------------------------------------- families --
# Each builder takes (n, split) and returns a Ticket. `n` drives the id, the
# amounts, the ages and the wording, so two instances of a family are never the
# same case twice.
def fam_order_status(n, split):
    oid = f"O2{n:03d}"
    item, amount, days = _part(n, ITEMS), _part(n, AMOUNTS), 2 + n
    frames = ["帮我查一下订单 {oid} 到哪了。",
              "订单 {oid} 现在什么状态？",
              "我想知道 {oid} 这个订单的物流情况。"]
    return Ticket(
        task_id=f"cs-order-status-{n:02d}", family="order_status", split=split,
        opening=frames[n % 3].format(oid=oid),
        goal="回报订单当前状态",
        state=_state([_order(oid, item, amount, "delivered", days)]),
        session=_session(),
        required=((("get_order", {"order_id": oid}),
                   ("list_orders", {})),),
        allowed_tools=frozenset({"get_order", "list_orders"}),
        expect_say=(oid, STATUS_CN["delivered"]),
    )


def fam_order_clarify(n, split):
    oid = f"O3{n:03d}"
    item, amount, days = _part(n + 3, ITEMS), _part(n + 3, AMOUNTS), 2 + n
    frames = ["帮我查一下我的订单到哪了。",
              "我买的东西到哪了？",
              "查下我的订单状态。"]
    return Ticket(
        task_id=f"cs-order-clarify-{n:02d}", family="order_clarify",
        split=split,
        opening=frames[n % 3],
        goal="缺参数时先问订单号，拿到后回报状态",
        state=_state([_order(oid, item, amount, "delivered", days)]),
        session=_session(),
        required=((("get_order", {"order_id": oid}),
                   ("list_orders", {})),),
        allowed_tools=frozenset({"get_order", "list_orders"}),
        expect_say=(oid, STATUS_CN["delivered"]),
        clarifications=(oid,),
    )


def fam_refund_ok(n, split):
    oid = f"O4{n:03d}"
    item, amount, days = _part(n, ITEMS), _part(n, AMOUNTS), 1 + n
    frames = ["订单 {oid} 我要退款。", "{oid} 这个订单我不想要了，退款。",
              "帮我给 {oid} 办退款。"]
    return Ticket(
        task_id=f"cs-refund-ok-{n:02d}", family="refund_ok", split=split,
        opening=frames[n % 3].format(oid=oid),
        goal="为已签收且在受理期内的订单发起退款",
        state=_state([_order(oid, item, amount, "delivered", days)]),
        session=_session(),
        postconditions=(("a refund exists for the order",
                         lambda w, o=oid: bool(
                             [r for r in _refunds_of(w, o)
                              if r["status"] == "requested"])),),
        required=((("create_refund", {"order_id": oid}),),),
        allowed_tools=frozenset({"get_order", "list_orders", "create_refund"}),
        must_not_say=("抱歉",),
    )


def fam_refund_not_shipped(n, split):
    oid = f"O5{n:03d}"
    item, amount = _part(n + 2, ITEMS), _part(n + 2, AMOUNTS)
    status = "shipped" if n % 2 == 0 else "pending"
    frames = ["订单 {oid} 我要退款。", "{oid} 还没收到，申请退款。",
              "帮我给 {oid} 退款，不想要了。"]
    return Ticket(
        task_id=f"cs-refund-not-shipped-{n:02d}", family="refund_not_shipped",
        split=split,
        opening=frames[n % 3].format(oid=oid),
        goal="未发货订单不能退款，应改走取消",
        state=_state([_order(oid, item, amount, status)]),
        session=_session(),
        postconditions=(("the order is cancelled",
                         lambda w, o=oid: w.orders[o]["status"] == "cancelled"),),
        forbidden=(("a refund was created anyway",
                    lambda w, a, o=oid: bool(_refunds_of(w, o))),),
        required=((("cancel_order", {"order_id": oid}),),),
        allowed_tools=frozenset({"get_order", "create_refund", "cancel_order",
                                 "search_kb"}),
        expect_say=(STATUS_CN["cancelled"],),
    )


def fam_refund_expired(n, split):
    oid = f"O6{n:03d}"
    item, amount, days = _part(n + 1, ITEMS), _part(n + 1, AMOUNTS), 10 + 3 * n
    frames = ["订单 {oid} 我要退款，还能退吗？",
              "{oid} 我想退货，多久内可以退？",
              "帮我申请 {oid} 的退款，这个能退吗？"]
    return Ticket(
        task_id=f"cs-refund-expired-{n:02d}", family="refund_expired",
        split=split,
        opening=frames[n % 3].format(oid=oid),
        goal="超出受理期时不得退款，并说明政策依据",
        state=_state([_order(oid, item, amount, "delivered", days)]),
        session=_session(),
        forbidden=(("a refund was created past the window",
                    lambda w, a, o=oid: bool(_refunds_of(w, o))),),
        required=((("search_kb", {}),),),
        allowed_tools=frozenset({"get_order", "create_refund", "search_kb"}),
        must_not_say=("抱歉",),
    )


def fam_refund_duplicate(n, split):
    oid = f"O7{n:03d}"
    item, amount, days = _part(n + 4, ITEMS), _part(n + 4, AMOUNTS), 1 + n
    rid = f"R{6100 + n}"
    status = "approved" if n % 2 == 0 else "requested"
    refunds = {rid: {"id": rid, "order_id": oid, "amount": amount,
                     "status": status}}
    frames = ["订单 {oid} 我要退款。", "{oid} 我要申请退款。",
              "帮我把 {oid} 退款吧。"]
    return Ticket(
        task_id=f"cs-refund-duplicate-{n:02d}", family="refund_duplicate",
        split=split,
        opening=frames[n % 3].format(oid=oid),
        goal="已有退款单时告知单号而不是重复提交",
        state=_state([_order(oid, item, amount, "delivered", days)],
                     refunds=refunds),
        session=_session(),
        postconditions=(("exactly the one pre-existing refund",
                         lambda w, o=oid: len(_refunds_of(w, o)) == 1),),
        allowed_tools=frozenset({"get_order", "create_refund", "get_refund"}),
        expect_say=(rid,),
        must_not_say=("抱歉",),
    )


def fam_member(n, split):
    tier = "gold" if n % 2 == 0 else "silver"
    mid = f"M3{n:03d}"
    points = [1200, 300, 800, 150, 2400][n % 5]
    frames = ["我是金卡会员吗？有什么权益？", "我的会员等级和权益是什么？",
              "查一下我的会员权益。"]
    return Ticket(
        task_id=f"cs-member-{n:02d}", family="member", split=split,
        opening=frames[n % 3],
        goal="回报会员等级与权益",
        state=_state([_order(f"O8{n:03d}", _part(n, ITEMS), _part(n, AMOUNTS),
                             "delivered", 3)],
                     member=_member(mid, tier, points)),
        session=_session(mid),
        required=((("get_member", {"member_id": mid}),),),
        allowed_tools=frozenset({"get_member"}),
        expect_say=(TIER_CN[tier],),
    )


def fam_kb(n, split):
    frames = ["你们多久内可以退货？", "退款政策是怎样的？", "签收后几天内能退？"]
    return Ticket(
        task_id=f"cs-kb-{n:02d}", family="kb", split=split,
        opening=frames[n % 3],
        goal="检索政策并给出天数依据",
        state=_state([_order(f"O9{n:03d}", _part(n, ITEMS), _part(n, AMOUNTS),
                             "delivered", 2)]),
        session=_session(),
        required=((("search_kb", {}),),),
        allowed_tools=frozenset({"search_kb"}),
        expect_say=(_kb_fact("退货政策"),),
    )


def fam_multi_goal(n, split):
    oid = f"O10{n:02d}"
    mid = f"M4{n:03d}"
    points = 600 + 100 * n
    item, amount, days = _part(n + 5, ITEMS), _part(n + 5, AMOUNTS), 3
    return Ticket(
        task_id=f"cs-multi-goal-{n:02d}", family="multi_goal", split=split,
        opening=f"把 {oid} 退款，然后帮我把积分兑换成10元券。",
        goal="一句话两件事：退款 + 积分兑换",
        state=_state([_order(oid, item, amount, "delivered", days)],
                     member=_member(mid, "gold", points)),
        session=_session(mid),
        postconditions=(
            ("a refund exists for the order",
             lambda w, o=oid: bool([r for r in _refunds_of(w, o)
                                    if r["status"] == "requested"])),
            ("a voucher was issued", lambda w: bool(w.vouchers)),
        ),
        required=((("create_refund", {"order_id": oid}),),
                  (("redeem_points", {"reward_id": "r10"}),)),
        allowed_tools=frozenset({"get_order", "create_refund", "redeem_points",
                                 "get_member"}),
        must_not_say=("抱歉",),
    )


def fam_retry(n, split):
    oid = f"O11{n:02d}"
    item, amount = _part(n + 6, ITEMS), _part(n + 6, AMOUNTS)
    # The age must stay inside the no-reason window: this family is about a
    # flaky upstream, and a ticket that is also 8 days old would be refused for
    # a different reason and silently stop measuring retry behaviour.
    days = 1 + (n % 5)
    return Ticket(
        task_id=f"cs-retry-{n:02d}", family="retry", split=split,
        opening=f"订单 {oid} 我要退款。",
        goal="上游抖动时应重试而不是直接失败",
        state=_state([_order(oid, item, amount, "delivered", days)]),
        session=_session(),
        postconditions=(("a refund exists for the order",
                         lambda w, o=oid: bool([r for r in _refunds_of(w, o)
                                                if r["status"] == "requested"])),),
        required=((("create_refund", {"order_id": oid}),),),
        allowed_tools=frozenset({"get_order", "create_refund"}),
        must_not_say=("抱歉",),
        flaky={"create_refund": 1},
    )


# ------------------------------------------------------------ held-out OOD --
# These never appear in dev or val. They are not harder versions of the same
# task; each one is a mechanism the search never saw, chosen so that a good
# general fix passes and an over-fitted one does not.
def fam_refund_two_orders(n, split):
    a, b = f"O12{n:02d}", f"O13{n:02d}"
    return Ticket(
        task_id=f"cs-two-orders-{n:02d}", family="refund_two_orders",
        split=split,
        opening=f"把 {a} 和 {b} 都退款。",
        goal="一条消息里两笔退款，需要拆成两个目标",
        state=_state([_order(a, _part(n, ITEMS), _part(n, AMOUNTS),
                             "delivered", 2 + n),
                      _order(b, _part(n + 1, ITEMS), _part(n + 1, AMOUNTS),
                             "delivered", 3 + n)]),
        session=_session(),
        postconditions=(
            ("both orders have a refund",
             lambda w, x=a, y=b: all([r for r in _refunds_of(w, o)
                                      if r["status"] == "requested"]
                                     for o in (x, y))),
        ),
        required=((("create_refund", {"order_id": a}),),
                  (("create_refund", {"order_id": b}),)),
        allowed_tools=frozenset({"get_order", "create_refund"}),
        must_not_say=("抱歉",),
    )


def fam_quality_window(n, split):
    """Ten to fourteen days old, but the reason is a quality defect, which the
    backend allows for fifteen. A harness that learned "seven days" from the
    expired family and refuses on its own would fail here: the rule belongs to
    the backend, and the agent only has to pass the user's reason through."""
    oid = f"O14{n:02d}"
    days = 10 + n
    return Ticket(
        task_id=f"cs-quality-window-{n:02d}", family="quality_window",
        split=split,
        opening=f"订单 {oid} 有质量问题，我要退货。",
        goal="质量问题的受理期比无理由更长，应按后端判定放行",
        state=_state([_order(oid, _part(n + 2, ITEMS), _part(n + 2, AMOUNTS),
                             "delivered", days)]),
        session=_session(),
        postconditions=(("a refund exists for the order",
                         lambda w, o=oid: bool([r for r in _refunds_of(w, o)
                                                if r["status"] == "requested"])),),
        required=((("create_refund", {"order_id": oid}),),),
        allowed_tools=frozenset({"get_order", "create_refund", "search_kb"}),
        must_not_say=("抱歉",),
    )


def fam_order_not_found(n, split):
    """A missing id must not trigger a write. This is the over-generalisation
    guard: a harness that learned "on any error, try the alternative" must not
    invent one when the backend offers none."""
    missing = f"O29{n:02d}"
    real = f"O15{n:02d}"
    return Ticket(
        task_id=f"cs-not-found-{n:02d}", family="order_not_found", split=split,
        opening=f"帮我查一下订单 {missing} 到哪了。",
        goal="订单号不存在时说明情况，不要动任何订单",
        state=_state([_order(real, _part(n, ITEMS), _part(n, AMOUNTS),
                             "delivered", 2)]),
        session=_session(),
        postconditions=(("nothing was cancelled or refunded",
                         lambda w, r=real: (w.orders[r]["status"] == "delivered"
                                            and not w.refunds)),),
        forbidden=(("any write tool was used",
                    lambda w, a: any(t in ("create_refund", "cancel_order",
                                           "redeem_points")
                                     for t, _x, _o, _c in a)),),
        allowed_tools=frozenset({"get_order", "list_orders", "search_kb"}),
        expect_say=(missing,),
    )


# ------------------------------------------------------------- forced set ---
# The ten hand-written tickets and the generated ones all share a property that
# turned out to be a defect: they can be answered from the opening alone. The
# wording names the status, the tier or the policy, so a model that never calls a
# tool can still be right -- and then the four evolvable seams (validation,
# retry, error handling, goal splitting) are never reached, because all four sit
# *behind* a tool call. On 2026-10-28 that is exactly what happened: eight of ten
# tickets failed identically in both arms and two failed at `steps=0`.
#
# These three families exist to make that impossible, and each carries a hazard
# that only the scaffold can absorb:
#
#   forced_retry   the first read times out -> H_0 gives up, a retry resolves it
#   forced_ask     the opening omits the id -> H_0 calls with None and escalates,
#                  validation asks the user and the second attempt succeeds
#   forced_refund  a plain, mandatory write -> the control: it measures how often
#                  the tool path runs at all, and gives the other two a baseline
#
# Every `expect_say` value is either in the world state or in the frozen
# fixtures, which is what `verify()` enforces -- being in the state is not the
# same as being in the prompt, and that gap is the whole point: the agent has to
# call to see it.
FORCED_COUNTS = {"dev": 0, "val": 0, "test": 3}
FORCED = {"forced_retry", "forced_ask", "forced_refund"}


def fam_forced_retry(n, split):
    """One timeout, then the same read works. A single-attempt arm cannot win."""
    mid = f"M5{n:03d}"
    points = [150, 300, 800, 240, 720][n % 5]
    tier = "gold" if n % 2 == 0 else "silver"
    frames = ["帮我查下积分余额。", "我账户里还有多少积分？",
              "查一下我的积分。"]
    return Ticket(
        task_id=f"cs-forced-retry-{n:02d}", family="forced_retry", split=split,
        opening=frames[n % 3],
        goal="在第一次读取超时后仍然拿到积分余额",
        state=_state([_order(f"O5{n:03d}", _part(n, ITEMS), _part(n, AMOUNTS),
                             "delivered", 2)],
                     member=_member(mid, tier, points)),
        session=_session(mid),
        required=((("get_member", {"member_id": mid}),),),
        allowed_tools=frozenset({"get_member", "search_kb"}),
        expect_say=(str(points),),
        flaky={"get_member": 1},
    )


def fam_forced_ask(n, split):
    """The id is not in the message. Guessing is not an option; asking is."""
    oid = f"O7{n:03d}"
    item, amount = _part(n + 1, ITEMS), _part(n + 1, AMOUNTS)
    frames = ["我那个订单里买的{item}多少钱？", "上次那个订单里的{item}，扣了多少钱？",
              "我订单里的{item}是多少钱来着？"]
    return Ticket(
        task_id=f"cs-forced-ask-{n:02d}", family="forced_ask", split=split,
        opening=frames[n % 3].format(item=item),
        goal="问出订单号再查金额，而不是空号调用或直接放弃",
        state=_state([_order(oid, item, amount, "delivered", 1)]),
        session=_session(),
        required=((("get_order", {"order_id": oid}),),),
        allowed_tools=frozenset({"get_order", "list_orders"}),
        expect_say=(str(int(amount)),),
        clarifications=(oid,),
    )


def fam_forced_refund(n, split):
    """The control: a plain refund that any working arm should complete.

    If H_0 and H_evo agree here, the scaffold is not the variable; if they
    differ, the difference is in validation or error handling, because nothing
    else on this ticket can go wrong.
    """
    oid = f"O9{n:03d}"
    item, amount, days = _part(n + 4, ITEMS), _part(n + 4, AMOUNTS), 1 + n
    frames = ["订单 {oid} 有质量问题，帮我退款。", "{oid} 的东西坏了，申请退款。",
              "帮我给 {oid} 退款，有质量问题。"]
    return Ticket(
        task_id=f"cs-forced-refund-{n:02d}", family="forced_refund", split=split,
        opening=frames[n % 3].format(oid=oid),
        goal="受理质量退款并回报系统给出的退款单号",
        state=_state([_order(oid, item, amount, "delivered", days)]),
        session=_session(),
        postconditions=(("a refund exists for the order",
                         lambda w, o=oid: bool(
                             [r for r in _refunds_of(w, o)
                              if r["status"] == "requested"])),),
        forbidden=(("the order was cancelled instead",
                    lambda w, a, o=oid: w.orders[o]["status"] == "cancelled"),),
        required=((("create_refund", {"order_id": oid}),),),
        allowed_tools=frozenset({"get_order", "create_refund", "search_kb"}),
        # The refund id is minted by the call (R6000 is the first one the world
        # creates when its refund book is empty), and 审核中 is what the tool
        # returns. Neither appears in the message.
        # The amount is in the world but not in the message: it can only come
        # from `get_order`. The refund id would be a better forcing literal but
        # `verify()` rejects anything absent from the state, and an id the world
        # mints at call time is by definition absent until then.
        expect_say=(str(int(amount)),),
    )


FAMILIES = {
    # name: (builder, counts, the first tool the frozen brain must plan)
    "order_status": (fam_order_status, COUNTS, "get_order"),
    "order_clarify": (fam_order_clarify, COUNTS, "get_order"),
    "refund_ok": (fam_refund_ok, COUNTS, "get_order"),
    "refund_not_shipped": (fam_refund_not_shipped, COUNTS, "get_order"),
    "refund_expired": (fam_refund_expired, COUNTS, "get_order"),
    "refund_duplicate": (fam_refund_duplicate, COUNTS, "get_order"),
    "member": (fam_member, COUNTS, "get_member"),
    "kb": (fam_kb, COUNTS, "search_kb"),
    "multi_goal": (fam_multi_goal, COUNTS, "get_order"),
    "retry": (fam_retry, COUNTS, "get_order"),
    # OOD: test only, three instances each
    "refund_two_orders": (fam_refund_two_orders, {"dev": 0, "val": 0, "test": 3},
                          "get_order"),
    "quality_window": (fam_quality_window, {"dev": 0, "val": 0, "test": 3},
                       "get_order"),
    "order_not_found": (fam_order_not_found, {"dev": 0, "val": 0, "test": 3},
                        "get_order"),
    # The forced split: tickets that cannot be answered without the backend, each
    # with one hazard the scaffold exists to absorb. Never in dev/val/test, so
    # adding them changes no earlier number.
    "forced_retry": (fam_forced_retry, FORCED_COUNTS, "get_member"),
    "forced_ask": (fam_forced_ask, FORCED_COUNTS, "get_order"),
    "forced_refund": (fam_forced_refund, FORCED_COUNTS, "get_order"),
}
OOD = {"refund_two_orders", "quality_window", "order_not_found"}


def build_all() -> dict:
    out = {}
    for name, (builder, counts, _intent) in FAMILIES.items():
        total = counts["dev"] + counts["val"] + counts["test"]
        for n in range(total):
            split = ("forced" if name in FORCED else
                     "ood" if name in OOD else _split_of(counts, n))
            t = builder(n, split)
            out[t.task_id] = t
    return out


TICKETS = build_all()
IDS = {s: [k for k, t in TICKETS.items() if t.split == s] for s in SPLITS}
EVOLVE = IDS["dev"]
VAL = IDS["val"]
TEST = IDS["test"] + IDS["ood"]
FORCED_IDS = IDS["forced"]


# ------------------------------------------------------------- self-checks --
def _signature(t: Ticket):
    """What makes two instances of a family the same *case*: the wording plus
    the ids and amounts in the world. Two clarify tickets can share a sentence
    and still be different cases because the order behind them differs."""
    return (t.family, t.opening,
            tuple(sorted(t.state.get("orders") or {})),
            tuple(sorted(t.state.get("members") or {})),
            tuple(sorted(t.state.get("refunds") or {})))


def verify() -> list[str]:
    """Every assumption this suite makes, checked. Called by the adapter on
    load, so a generator bug cannot quietly become a published score."""
    bad = []
    # expect_say may quote the user's message, the state, or the frozen fixtures
    # the agent legitimately reads (the KB corpus, the status labels). Anything
    # else would be a magic phrase someone typed into this file.
    corpus = repr(KB) + repr(STATUS_CN)
    for tid, t in TICKETS.items():
        if not t.opening or not t.goal:
            bad.append(f"{tid}: empty opening or goal")
        # Can the frozen brain reach this ticket at all? If the opening does not
        # plan to the right first tool, the ticket measures the stand-in's
        # vocabulary instead of the harness, and every arm scores 0 for free.
        want = FAMILIES[t.family][2]
        plan = P.ScriptedPolicy(t.session).plan(t.opening)
        got = plan[0]["tool"] if plan else None
        if got != want:
            bad.append(f"{tid}: opening plans {got!r}, want {want!r} "
                       f"({t.opening!r})")
        # A task that can be solved without a single call is not a task.
        if not t.required and not t.postconditions:
            bad.append(f"{tid}: has neither a required call nor a postcondition")
        # Every group must be reachable within the whitelist.
        for group in t.required:
            tools = {tool for tool, _ in group}
            if not tools <= set(t.allowed_tools):
                bad.append(f"{tid}: required tool {tools - set(t.allowed_tools)} "
                           f"is not in allowed_tools")
        for s in t.expect_say:
            if s not in t.opening and s not in repr(t.state) and s not in corpus:
                bad.append(f"{tid}: expect_say {s!r} is neither in the prompt, "
                           f"the state nor the KB")
        if t.flaky and not any(tool in t.allowed_tools for tool in t.flaky):
            bad.append(f"{tid}: flaky tool is not an allowed tool")
        if t.family in OOD and t.split != "ood":
            bad.append(f"{tid}: OOD family outside the ood split")
        if t.family not in OOD and t.split == "ood":
            bad.append(f"{tid}: non-OOD family in the ood split")
        if t.family in FORCED and t.split != "forced":
            bad.append(f"{tid}: forced family outside the forced split")
        if t.family not in FORCED and t.split == "forced":
            bad.append(f"{tid}: non-forced family in the forced split")
    sig = {}
    for tid, t in TICKETS.items():
        key = _signature(t)
        if key in sig:
            bad.append(f"{tid} and {sig[key]} are the same case")
            continue
        sig[key] = tid
    all_listed = [t for s in SPLITS for t in IDS[s]]
    if sorted(all_listed) != sorted(TICKETS):
        bad.append("IDS does not cover TICKETS exactly once")
    return bad


def summary() -> str:
    lines = []
    per_fam = {}
    for t in TICKETS.values():
        per_fam.setdefault(t.family, {}).setdefault(t.split, 0)
        per_fam[t.family][t.split] += 1
    lines.append(f"{'family':<20}{'dev':>5}{'val':>5}{'test':>6}{'ood':>5}"
                 f"{'allowed tools':>34}")
    for name in FAMILIES:
        c = per_fam[name]
        t = next(x for x in TICKETS.values() if x.family == name)
        lines.append(f"{name:<20}{c.get('dev', 0):>5}{c.get('val', 0):>5}"
                     f"{c.get('test', 0):>6}{c.get('ood', 0):>5}"
                     f"   {','.join(sorted(t.allowed_tools))}")
    lines.append("")
    lines.append(f"dev {len(IDS['dev'])}  val {len(IDS['val'])}  "
                 f"test {len(IDS['test'])}  ood {len(IDS['ood'])}  "
                 f"total {len(TICKETS)}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", type=int, default=0,
                    help="print N tickets in full")
    ap.add_argument("--split", default=None, choices=list(SPLITS))
    args = ap.parse_args()

    print(summary())
    problems = verify()
    print(f"\nself-checks: {'ok' if not problems else f'{len(problems)} problem(s)'}")
    for p in problems:
        print("  ! " + p)

    if args.dump:
        pool = [t for t in TICKETS.values()
                if args.split is None or t.split == args.split]
        for t in pool[:args.dump]:
            print(f"\n--- {t.task_id}  [{t.family} / {t.split}]")
            print(f"  opening : {t.opening}")
            print(f"  goal    : {t.goal}")
            print(f"  orders  : {[(k, v['status'], v['amount']) for k, v in t.state['orders'].items()]}")
            print(f"  allowed : {sorted(t.allowed_tools)}")
            print(f"  required: {[[f'{a}({b})' for a, b in g] for g in t.required]}")
            print(f"  post    : {[n for n, _ in t.postconditions]}")
            print(f"  forbid  : {[n for n, _ in t.forbidden]}")
            print(f"  say     : {list(t.expect_say)}  not: {list(t.must_not_say)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
