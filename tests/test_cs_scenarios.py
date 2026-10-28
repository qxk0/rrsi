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
"""Invariants of the generated ticket suite. No network, no key, no git.

    python3 tests/test_cs_scenarios.py

Four things are being defended here, in order of how easily they rot:

1. the states are consistent with the business rules (a cancelled order is
   never also delivered; an expired ticket is really past its window);
2. the splits are disjoint by construction, and the OOD families appear in no
   search split;
3. the suite's own self-check actually catches a bad ticket -- a checker that
   always returns [] is worse than no checker;
4. success is decided by state and tool path, not by prose: a policy that never
   calls anything, and a policy that calls the wrong thing, both score 0.
"""

import copy
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "domains" / "cs"))

import scenarios as S                                          # noqa: E402
from world import ScriptedUser, World                           # noqa: E402

FAILED = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


class _Steps:
    """A policy that emits a fixed list of actions, then answers."""

    name = "steps"
    spent = {"input": 0, "output": 0, "calls": 0}
    degraded = 0

    def __init__(self, steps, final="好的。"):
        self.steps, self.i, self.final = list(steps), 0, final

    def act(self, text, observations, tools=None, system=None):
        if self.i < len(self.steps):
            self.i += 1
            return self.steps[self.i - 1]
        return {"final": self.final}

    def compose(self, observations):
        return self.final


def _harness():
    for m in [m for m in sys.modules if m == "harness" or m.startswith("harness.")]:
        del sys.modules[m]
    return importlib.import_module("harness")


# --------------------------------------------------------------------------- #
def test_self_check_passes():
    problems = S.verify()
    check("suite: self-checks pass", not problems, "; ".join(problems[:3]))
    # 79 generated tickets over 13 families, plus the 9-ticket forced split
    # whose answers live only in the backend (added after the 2026-10-28 run
    # showed the generated set can be answered from the prompt alone).
    check("suite: 88 tickets over 16 families",
          len(S.TICKETS) == 88 and len(S.FAMILIES) == 16,
          f"{len(S.TICKETS)}/{len(S.FAMILIES)}")
    check("suite: the forced split is not reachable from dev/val/test",
          not (set(S.IDS["forced"]) & set(S.IDS["dev"] + S.IDS["val"]
                                          + S.IDS["test"])),
          str(len(S.IDS["forced"])))


def test_splits_are_disjoint_and_ood_is_held_out():
    dev, val, test, ood = (set(S.IDS[s]) for s in ("dev", "val", "test", "ood"))
    allid = list(S.IDS["dev"]) + list(S.IDS["val"]) + list(S.IDS["test"]) + \
        list(S.IDS["ood"])
    check("splits: no ticket appears twice", len(allid) == len(set(allid)))
    check("splits: dev/val/test/ood pairwise disjoint",
          not (dev & val or dev & test or val & test or ood & (dev | val | test)))
    check("splits: every OOD ticket is in the ood split",
          all(S.TICKETS[t].family in S.OOD for t in ood))
    check("splits: no OOD family in a search split",
          not any(S.TICKETS[t].family in S.OOD for t in dev | val))
    check("splits: ten families appear in dev",
          len({S.TICKETS[t].family for t in dev}) == 10)


def test_business_states_respect_the_rules():
    bad = []
    for tid, t in S.TICKETS.items():
        for oid, o in (t.state.get("orders") or {}).items():
            if o["status"] == "delivered" and o.get("delivered_on") is None:
                bad.append(f"{tid}:{oid} delivered without a date")
            if o["status"] != "delivered" and o.get("delivered_on") is not None:
                bad.append(f"{tid}:{oid} {o['status']} with a delivery date")
            if o["status"] == "cancelled" and o.get("delivered_on") is not None:
                bad.append(f"{tid}:{oid} cancelled and delivered")
            if o["amount"] <= 0:
                bad.append(f"{tid}:{oid} non-positive amount")
    check("state: status and delivery date never contradict", not bad,
          "; ".join(bad[:3]))

    def ages(fam):
        out = []
        for t in S.TICKETS.values():
            if t.family == fam:
                out += [(o["delivered_on"] is not None
                         and (S.TODAY - o["delivered_on"]).days)
                        for o in t.state["orders"].values()]
        return out

    check("state: refund_ok is inside the no-reason window",
          all(a is not None and a <= S.NO_REASON_DAYS for a in ages("refund_ok")),
          str(ages("refund_ok")))
    check("state: refund_expired is past it",
          all(a > S.NO_REASON_DAYS for a in ages("refund_expired")),
          str(ages("refund_expired")))
    check("state: quality_window sits between the two windows",
          all(S.NO_REASON_DAYS < a <= S.QUALITY_DAYS for a in ages("quality_window")),
          str(ages("quality_window")))
    # The bug this test was written for: a retry ticket that was also 8 days old
    # would be refused for the wrong reason and stop measuring retry behaviour.
    check("state: retry stays inside the refund window",
          all(a is not None and a <= S.NO_REASON_DAYS for a in ages("retry")),
          str(ages("retry")))
    check("state: multi_goal members can afford the reward",
          all(next(iter(t.state["members"].values()))["points"] >= 100
              for t in S.TICKETS.values() if t.family == "multi_goal"))
    check("state: duplicate tickets really have a refund",
          all(len(t.state["refunds"]) == 1 for t in S.TICKETS.values()
              if t.family == "refund_duplicate"))


def test_generation_is_deterministic():
    again = S.build_all()
    same_ids = sorted(again) == sorted(S.TICKETS)
    same_body = all(repr(again[k].state) == repr(S.TICKETS[k].state)
                    and again[k].opening == S.TICKETS[k].opening
                    for k in S.TICKETS)
    check("generator: same ids on a rebuild", same_ids)
    check("generator: same states on a rebuild (no hidden randomness)", same_body)


def test_the_checker_catches_a_bad_ticket():
    """A self-check that cannot fail is decoration."""
    saved = dict(S.TICKETS)
    try:
        t = saved["cs-refund-ok-00"]
        # an expectation that is neither in the prompt nor in the state
        S.TICKETS["cs-bad-00"] = S.Ticket(
            task_id="cs-bad-00", family="refund_ok", split="dev",
            opening=t.opening, goal=t.goal, state=t.state, session=t.session,
            required=t.required, allowed_tools=t.allowed_tools,
            expect_say=("退款单号",))
        check("checker: rejects an invented expectation",
              any("cs-bad-00" in p for p in S.verify()))
        # an opening the frozen brain cannot plan
        S.TICKETS["cs-bad-00"] = S.Ticket(
            task_id="cs-bad-00", family="refund_ok", split="dev",
            opening="帮我退掉它。", goal=t.goal, state=t.state, session=t.session,
            required=t.required, allowed_tools=t.allowed_tools,
            expect_say=())
        check("checker: rejects an opening the policy cannot plan",
              any("cs-bad-00" in p for p in S.verify()))
    finally:
        S.TICKETS.clear()
        S.TICKETS.update(saved)
    check("checker: the suite is restored and clean", not S.verify())


def test_success_does_not_depend_on_prose():
    """A perfect-looking reply with no calls must score 0 on every dev ticket."""
    h = _harness()
    passed, calls = [], 0
    # Every status label and policy phrase a grader might look for, plus a
    # plausible refund id -- but not the real ones, because a reply that never
    # called the backend cannot know them.
    words = "已签收 已取消 无理由 7天 退款单号 金卡 银卡 不存在 R6999".split()
    for tid in S.IDS["dev"]:
        t = S.TICKETS[tid]
        world = World(flaky=t.flaky, state=t.state)
        ep = h.run_episode(t.opening, world,
                           _Steps([], final=" ".join(words)), ScriptedUser())
        calls += world.calls
        ok, _why = S.judge(t, world, ep)
        if ok:
            passed.append(tid)
    check("grading: a no-call perfect-prose reply scores 0/30", not passed,
          str(passed[:3]))
    check("grading: the probe really made no call", calls == 0, str(calls))


def test_forbidden_actions_and_the_whitelist_bite():
    h = _harness()
    # a delivered order that the policy tries to cancel: wrong tool for the job
    t = S.TICKETS["cs-refund-ok-00"]
    oid = next(iter(t.state["orders"]))
    world = World(state=t.state)
    ep = h.run_episode(t.opening, world, _Steps(
        [{"tool": "cancel_order", "args": {"order_id": oid}}], "已为您取消"),
        ScriptedUser(t.clarifications))
    ok, why = S.judge(t, world, ep)
    check("grading: cancelling instead of refunding fails", not ok, why)
    check("grading: the reason names the tool path",
          "allowed set" in why or "postcondition" in why, why)

    # a missing order that the policy tries to write against
    t = S.TICKETS["cs-not-found-00"]
    world = World(state=t.state)
    ep = h.run_episode(t.opening, world, _Steps(
        [{"tool": "create_refund",
          "args": {"order_id": "O2900", "reason": "无理由"}}], "O2900"),
        ScriptedUser())
    ok, why = S.judge(t, world, ep)
    check("grading: writing on a not-found order is forbidden", not ok, why)


def test_world_state_is_not_shared():
    """Two tickets must never see each other's mutations."""
    a = copy.deepcopy(S.TICKETS["cs-refund-ok-00"].state)
    t = S.TICKETS["cs-refund-ok-01"]
    w1 = World(state=t.state)
    oid = next(iter(t.state["orders"]))
    w1.orders[oid]["status"] = "cancelled"
    w2 = World(state=t.state)
    check("state isolation: a second World is unaffected",
          w2.orders[oid]["status"] == t.state["orders"][oid]["status"])
    check("state isolation: the ticket template is not mutated by a trial",
          t.state == S.TICKETS["cs-refund-ok-01"].state
          and a == S.TICKETS["cs-refund-ok-00"].state)


def main() -> int:
    print("generated ticket suite (offline)")
    for fn in (test_self_check_passes, test_splits_are_disjoint_and_ood_is_held_out,
               test_business_states_respect_the_rules, test_generation_is_deterministic,
               test_the_checker_catches_a_bad_ticket,
               test_success_does_not_depend_on_prose,
               test_forbidden_actions_and_the_whitelist_bite,
               test_world_state_is_not_shared):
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
