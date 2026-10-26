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
"""Simulated customer-service backend: orders, refunds, membership, KB.

This is the environment, not the harness. It is frozen: the harness may call
these tools but never edits this file. Business state is real state -- a refund
created during an episode is visible to every later call in the same episode,
and the verifier reads it afterwards.

Every tool returns a dict. Success is `{"ok": True, "data": ...}`. Failure is
`{"ok": False, "code": ..., "message": ..., "hint": ...}` where `code` is one of

    VALIDATION     a required argument is missing or out of range
    NOT_FOUND      the entity does not exist
    INVALID_STATE  business rule blocks the call; `hint` names the alternative
    TRANSIENT      simulated upstream flakiness; the same call can succeed

`hint` is the important part: it is what a scaffold can act on without knowing
the business rules itself. A scaffold that ignores `hint` can only apologize; one
that routes on it can finish the task.
"""

from __future__ import annotations

from datetime import date, timedelta

TODAY = date(2026, 10, 26)
NO_REASON_DAYS = 7
QUALITY_DAYS = 15

STATUS_CN = {"pending": "待付款", "shipped": "已发货", "delivered": "已签收",
             "cancelled": "已取消"}

ORDERS = {
    "O1001": {"id": "O1001", "customer": "C1", "item": "无线耳机", "amount": 199.0,
              "status": "delivered", "delivered_on": TODAY - timedelta(days=3)},
    "O1002": {"id": "O1002", "customer": "C1", "item": "保温杯", "amount": 89.0,
              "status": "shipped", "delivered_on": None},
    "O1003": {"id": "O1003", "customer": "C1", "item": "数据线", "amount": 59.0,
              "status": "delivered", "delivered_on": TODAY - timedelta(days=40)},
    "O1004": {"id": "O1004", "customer": "C1", "item": "机械键盘", "amount": 299.0,
              "status": "delivered", "delivered_on": TODAY - timedelta(days=1)},
}

MEMBERS = {
    "M2001": {"id": "M2001", "name": "张伟", "tier": "gold", "points": 1200,
              "benefits": ["9折优惠", "免运费", "专属客服"]},
    "M2002": {"id": "M2002", "name": "李娜", "tier": "silver", "points": 300,
              "benefits": ["9.5折优惠"]},
}

REWARDS = {"r10": {"id": "r10", "name": "10元券", "points": 100},
           "r50": {"id": "r50", "name": "50元券", "points": 500}}

KB = [
    {"title": "退货政策",
     "body": "签收后7天内可无理由退货，15天内出现质量问题可退货，"
             "商品需保持完好且配件齐全。"},
    {"title": "会员权益",
     "body": "银卡享9.5折；金卡享9折、免运费与专属客服。积分可在会员中心兑换优惠券。"},
    {"title": "发货时效", "body": "现货商品48小时内发货，预售商品以商品页说明为准。"},
]

# Retrieval keywords per article. The tool is a stand-in for a real index: it
# scores every article by keyword overlap and returns the best one.
KEYWORDS = {
    "退货政策": ("退货", "退款", "换货", "几天", "多久", "政策", "质量问题", "无理由"),
    "会员权益": ("会员", "权益", "积分", "折扣", "等级"),
    "发货时效": ("发货", "时效", "什么时候发", "多久到"),
}


class World:
    """One business state per episode. Deterministic: no wall clock, no random.

    `state` replaces the default fixture, so a generated ticket can bring its
    own orders/members/refunds. Omitting it keeps the hand-written fixture that
    `tasks.py` and the demo rely on, which is why the ten original tickets
    still evaluate to exactly the same numbers.
    """

    def __init__(self, flaky: dict | None = None, state: dict | None = None):
        state = state or {}

        def pick(key, default):
            src = state.get(key)
            if src is None:
                src = default
            return {k: dict(v) for k, v in src.items()}

        self.orders = pick("orders", ORDERS)
        self.members = pick("members", MEMBERS)
        self.refunds = pick("refunds", {"R5001": {"id": "R5001", "order_id": "O1004",
                                                  "amount": 299.0,
                                                  "status": "approved"}})
        self.vouchers = dict(state.get("vouchers") or {})
        self.flaky = dict(flaky or {})          # tool -> calls left that fail
        self.calls = 0
        self._args = None                        # args of the call in flight
        self.audit = []                          # (tool, args, ok, code)

    # ------------------------------------------------------------- helpers --
    def _fail(self, tool, code, message, **hint):
        self.audit.append((tool, self._args, False, code))
        return {"ok": False, "code": code, "message": message, "hint": hint or None}

    def _ok(self, tool, data):
        self.audit.append((tool, self._args, True, None))
        return {"ok": True, "data": data}

    @property
    def wrong_tool_calls(self) -> int:
        """Calls that hit a business or validation error. TRANSIENT failures are
        upstream flakiness, not a bad tool choice, so they are excluded."""
        return sum(1 for _, _, ok, code in self.audit
                   if not ok and code != "TRANSIENT")

    # --------------------------------------------------------------- tools --
    def schema(self) -> list[dict]:
        return [
            {"name": "get_order", "required": ["order_id"],
             "labels": {"order_id": "订单号"}, "desc": "查询单个订单的状态与金额"},
            {"name": "list_orders", "required": ["customer_id"],
             "labels": {"customer_id": "客户号"}, "desc": "列出该客户的全部订单"},
            {"name": "create_refund", "required": ["order_id", "reason"],
             "labels": {"order_id": "订单号", "reason": "退款原因"},
             "desc": "为已签收订单提交退款申请"},
            {"name": "cancel_order", "required": ["order_id"],
             "labels": {"order_id": "订单号"}, "desc": "取消未发货订单"},
            {"name": "get_refund", "required": ["refund_id"],
             "labels": {"refund_id": "退款单号"}, "desc": "查询退款单状态"},
            {"name": "get_member", "required": ["member_id"],
             "labels": {"member_id": "会员号"},
             "desc": "查询会员等级、积分与权益"},
            {"name": "redeem_points", "required": ["member_id", "reward_id"],
             "labels": {"member_id": "会员号", "reward_id": "奖励编号"},
             "desc": "用积分兑换优惠券"},
            {"name": "search_kb", "required": ["query"],
             "labels": {"query": "检索词"}, "desc": "检索售后政策知识库"},
        ]

    def call(self, name: str, args: dict | None = None) -> dict:
        args = args or {}
        self.calls += 1
        self._args = dict(args)
        if self.flaky.get(name, 0) > 0:
            self.flaky[name] -= 1
            return self._fail(name, "TRANSIENT", "上游服务超时，请重试", retry=True)
        fn = getattr(self, "_tool_" + name, None)
        if fn is None:
            return self._fail(name, "VALIDATION", f"未知工具 {name}")
        return fn(args)

    def _tool_get_order(self, args):
        oid = str(args.get("order_id") or "").strip()
        if not oid:
            return self._fail("get_order", "VALIDATION", "缺少订单号",
                              field="order_id", ask="请提供订单号（例如 O1001）")
        o = self.orders.get(oid)
        if not o:
            return self._fail("get_order", "NOT_FOUND", f"订单 {oid} 不存在",
                              ask="请核对订单号后重新提供")
        return self._ok("get_order", {
            "order_id": o["id"], "item": o["item"], "amount": o["amount"],
            "status": o["status"], "status_cn": STATUS_CN[o["status"]]})

    def _tool_list_orders(self, args):
        cid = str(args.get("customer_id") or "").strip()
        if not cid:
            return self._fail("list_orders", "VALIDATION", "缺少客户号",
                              field="customer_id", ask="请提供客户号")
        rows = [{"order_id": o["id"], "status": o["status"],
                 "status_cn": STATUS_CN[o["status"]]}
                for o in self.orders.values() if o["customer"] == cid]
        return self._ok("list_orders", {"orders": rows})

    def _tool_create_refund(self, args):
        oid = str(args.get("order_id") or "").strip()
        reason = str(args.get("reason") or "").strip()
        if not oid:
            return self._fail("create_refund", "VALIDATION", "缺少订单号",
                              field="order_id", ask="请提供订单号（例如 O1001）")
        if not reason:
            return self._fail("create_refund", "VALIDATION", "缺少退款原因",
                              field="reason", ask="请说明退款原因")
        o = self.orders.get(oid)
        if not o:
            return self._fail("create_refund", "NOT_FOUND", f"订单 {oid} 不存在",
                              ask="请核对订单号后重新提供")
        if o["status"] != "delivered":
            return self._fail(
                "create_refund", "INVALID_STATE",
                f"订单状态为{STATUS_CN[o['status']]}，仅已签收订单可退款",
                alternative="cancel_order" if o["status"] in ("pending", "shipped")
                else None,
                explain="未发货订单应先取消，而不是提交退款")
        for r in self.refunds.values():
            if r["order_id"] == oid and r["status"] in ("requested", "approved"):
                return self._fail("create_refund", "INVALID_STATE",
                                  f"该订单已有退款单 {r['id']}",
                                  alternative="get_refund", refund_id=r["id"],
                                  explain="重复退款会被拒绝，应告知用户已有退款单")
        days = (TODAY - o["delivered_on"]).days
        limit = QUALITY_DAYS if "质量" in reason else NO_REASON_DAYS
        if days > limit:
            return self._fail(
                "create_refund", "INVALID_STATE",
                f"签收已 {days} 天，超出 {limit} 天受理期",
                alternative="search_kb",
                explain="超出受理期时应说明政策依据，而不是反复重试")
        rid = f"R{6000 + len(self.refunds)}"
        self.refunds[rid] = {"id": rid, "order_id": oid, "amount": o["amount"],
                             "status": "requested"}
        return self._ok("create_refund", {"refund_id": rid, "order_id": oid,
                                          "amount": o["amount"],
                                          "status_cn": "审核中"})

    def _tool_cancel_order(self, args):
        oid = str(args.get("order_id") or "").strip()
        if not oid:
            return self._fail("cancel_order", "VALIDATION", "缺少订单号",
                              field="order_id", ask="请提供订单号")
        o = self.orders.get(oid)
        if not o:
            return self._fail("cancel_order", "NOT_FOUND", f"订单 {oid} 不存在")
        if o["status"] not in ("pending", "shipped"):
            return self._fail("cancel_order", "INVALID_STATE",
                              f"订单状态为{STATUS_CN[o['status']]}，无法取消")
        o["status"] = "cancelled"
        return self._ok("cancel_order", {"order_id": oid, "status_cn": "已取消",
                                         "amount": o["amount"]})

    def _tool_get_refund(self, args):
        rid = str(args.get("refund_id") or "").strip()
        if not rid:
            return self._fail("get_refund", "VALIDATION", "缺少退款单号",
                              field="refund_id", ask="请提供退款单号")
        r = self.refunds.get(rid)
        if not r:
            return self._fail("get_refund", "NOT_FOUND", f"退款单 {rid} 不存在")
        return self._ok("get_refund", {"refund_id": rid, "order_id": r["order_id"],
                                       "amount": r["amount"], "existing": True,
                                       "status_cn": "已通过" if r["status"]
                                       == "approved" else "审核中"})

    def _tool_get_member(self, args):
        mid = str(args.get("member_id") or "").strip()
        if not mid:
            return self._fail("get_member", "VALIDATION", "缺少会员号",
                              field="member_id", ask="请提供会员号")
        m = self.members.get(mid)
        if not m:
            return self._fail("get_member", "NOT_FOUND", f"会员 {mid} 不存在")
        return self._ok("get_member", {"member_id": mid, "tier": m["tier"],
                                       "tier_cn": m.get("tier_cn") or
                                       {"gold": "金卡", "silver": "银卡"}
                                       .get(m["tier"], m["tier"]),
                                       "points": m["points"],
                                       "benefits": list(m["benefits"])})

    def _tool_redeem_points(self, args):
        mid = str(args.get("member_id") or "").strip()
        rid = str(args.get("reward_id") or "").strip()
        if not mid or not rid:
            return self._fail("redeem_points", "VALIDATION",
                              "缺少会员号或奖励编号",
                              field="member_id" if not mid else "reward_id",
                              ask="请提供会员号与要兑换的奖励")
        m = self.members.get(mid)
        if not m:
            return self._fail("redeem_points", "NOT_FOUND", f"会员 {mid} 不存在")
        r = REWARDS.get(rid)
        if not r:
            return self._fail("redeem_points", "NOT_FOUND", f"奖励 {rid} 不存在",
                              available=list(REWARDS))
        if m["points"] < r["points"]:
            return self._fail("redeem_points", "INVALID_STATE",
                              f"积分不足：需要 {r['points']}，当前 {m['points']}",
                              explain="积分不足时应说明差额，而不是重试")
        m["points"] -= r["points"]
        code = f"V{len(self.vouchers) + 1:04d}"
        self.vouchers[code] = {"member_id": mid, "reward_id": rid}
        return self._ok("redeem_points", {"voucher": code, "reward": r["name"],
                                          "points_left": m["points"]})

    def _tool_search_kb(self, args):
        q = str(args.get("query") or "").strip()
        if not q:
            return self._fail("search_kb", "VALIDATION", "缺少检索词",
                              field="query", ask="请提供要查询的问题")
        best, best_hits = None, 0
        for art in KB:
            hits = sum(1 for w in KEYWORDS[art["title"]] if w in q)
            if hits > best_hits:
                best, best_hits = art, hits
        best = best or KB[0]
        return self._ok("search_kb", {"answer": best["body"], "title": best["title"]})


def snapshot(world: World) -> dict:
    """The part of the state a verifier is allowed to look at."""
    return {"refunds": {k: dict(v) for k, v in world.refunds.items()},
            "orders": {k: dict(v) for k, v in world.orders.items()},
            "vouchers": dict(world.vouchers),
            "points": {k: v["points"] for k, v in world.members.items()}}


class ScriptedUser:
    """Deterministic simulated customer: one opening message, then a fixed queue
    of answers to whatever the agent asks.

    Part of the environment, not of the task set: the same simulator is used by
    the hand-written tickets and by the generated suite, and it is deliberately
    unable to volunteer information the agent did not ask for.
    """

    def __init__(self, clarifications=()):
        self.pending = list(clarifications)

    def answer_clarification(self, prompt: str):
        return self.pending.pop(0) if self.pending else None
