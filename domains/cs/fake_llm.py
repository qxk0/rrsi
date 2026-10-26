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
"""Scripted search roles, so a full evolution run costs nothing.

`install()` rebinds `generate` in the four modules that imported it. Nothing in
`rrsi/` changes. The scripts are stateless: the turn is recovered by counting the
`[you]` markers the caller already appended to the prompt transcript, so a
retried call replays the same step.

Eight candidates over four rounds. Four are real improvements, one edit each, and
each targets a different seam of the harness. The other four are there to show
Algorithm 2 refusing different kinds of bad candidate: a regression, a leak, a
no-op, and a no-op that costs more.
"""

from __future__ import annotations

import json
import re

import tasks as T

# ------------------------------------------------------------------ edits ---
VALIDATION_OLD = '''def _before_call(world, step: dict, ctx: dict):
    """Parameter validation. H_0 trusts whatever the planner produced."""
    return None'''
VALIDATION_NEW = '''def _before_call(world, step: dict, ctx: dict):
    """Parameter validation: ask the user for a missing required argument
    instead of spending a call that can only fail."""
    spec = {t["name"]: t for t in world.schema()}.get(step.get("tool")) or {}
    args = step.get("args") or {}
    missing = [f for f in spec.get("required", [])
               if not str(args.get(f) or "").strip()]
    if not missing:
        return None
    label = (spec.get("labels") or {}).get(missing[0], missing[0])
    return {"action": "ask", "prompt": f"请您提供{label}，以便我继续为您处理。"}'''

RECOVERY_OLD = '''def _on_error(result: dict, ctx: dict) -> dict:
    """Failure handling. H_0 gives up and apologizes."""
    return {"action": "give_up"}'''
RECOVERY_NEW = '''def _on_error(result: dict, ctx: dict) -> dict:
    """Route on the backend's hint: take the alternative action it names."""
    hint = result.get("hint") or {}
    alt = hint.get("alternative")
    if not alt:
        return {"action": "give_up"}
    args = dict((ctx.get("step") or {}).get("args") or {})
    if hint.get("refund_id"):
        return {"action": "call", "tool": alt,
                "args": {"refund_id": hint["refund_id"]}}
    if alt == "search_kb":
        return {"action": "call", "tool": alt,
                "args": {"query": ctx.get("text") or "退货政策"}}
    return {"action": "call", "tool": alt,
            "args": {k: v for k, v in args.items() if v}}'''

RETRY_OLD = '''def _call_with_retry(world, step: dict, ctx: dict) -> dict:
    """Tool invocation. H_0 issues exactly one call."""
    return world.call(step["tool"], step.get("args") or {})'''
RETRY_NEW = '''def _call_with_retry(world, step: dict, ctx: dict) -> dict:
    """Retry transient upstream failures before surfacing anything."""
    result = world.call(step["tool"], step.get("args") or {})
    for _ in range(2):
        if result.get("code") != "TRANSIENT":
            break
        result = world.call(step["tool"], step.get("args") or {})
    return result'''

SPLIT_OLD = '''def _split_goals(text: str) -> list[str]:
    """Task decomposition. H_0 treats the whole message as one goal."""
    return [text]'''
SPLIT_NEW = '''def _split_goals(text: str) -> list[str]:
    """Split a message that asks for several things into one goal per clause."""
    parts = [text]
    for sep in ("，然后", "然后", "，并且", "并且", "，同时", "同时"):
        parts = [q for p in parts for q in p.split(sep)]
    cleaned = [p.strip(" ，,。；;") for p in parts]
    return [p for p in cleaned if p] or [text]'''

STEPS_OLD = "MAX_STEPS = 12"
STEPS_NEW = ("MAX_STEPS = 12\n"
             "KNOWN_ORDERS = {'O1002': 'shipped'}   # demo fast path")

SHORTEN_OLD = "MAX_STEPS = 12"
SHORTEN_NEW = "MAX_STEPS = 1"

TOKENS_OLD = "TOKENS_PER_STEP = 120"
TOKENS_NEW = "TOKENS_PER_STEP = 140"

PROMPT_OLD = "规则："
PROMPT_NEW = "规则（先结论、后细节，避免长句）："


def _edit(path: str, old: str, new: str) -> dict:
    return {"action": "edit_file", "path": path, "old": old, "new": new}


def _done(component: str, hypothesis: str, targets: str, predicted: list,
          retro: str, summary: str) -> dict:
    return {"action": "done", "summary": summary, "edits": [{
        "id": "C1", "component": component, "hypothesis": hypothesis,
        "targets_mode": targets, "predicted_affected": predicted,
        "retroactive_check": retro,
        "regression_risk": "touches one seam only; other paths are unchanged",
    }]}


def _script(path: str, old: str, new: str, done: dict) -> list:
    return [{"action": "list_files"},
            {"action": "read_file", "path": path},
            _edit(path, old, new),
            done]


SCRIPTS = {
    (0, "A"): lambda: _script("agent.py", VALIDATION_OLD, VALIDATION_NEW, _done(
        "control_flow",
        "缺参数的请求会直接打到工具上，只换来一条 VALIDATION 错误；在调用前"
        "按工具声明校验必填参数并向用户追问，就能把这条工单继续推进。",
        "missing_parameter",
        ["cs-order-clarify"],
        "(corrective) 缺订单号的查单请求会在追问后拿到参数并完成；"
        "(preservative) 参数齐全的调用路径完全不变，已通过的工单不受影响；"
        "(transfer) 任何必填参数缺失的请求都走同一条追问逻辑，与具体工单无关。",
        "validate required args before dispatch, ask the user when one is missing")),

    (0, "B"): lambda: _script("agent.py", SHORTEN_OLD, SHORTEN_NEW, _done(
        "control_flow",
        "把每轮的工具调用上限压到 1 次可以显著降低 token 成本。",
        "cost_reduction",
        ["cs-order-status"],
        "(corrective) 无；(preservative) 一次调用足够完成的查单与知识库问答仍然完成；"
        "(transfer) 对成本敏感的场景都适用。",
        "cap the loop at one tool call")),

    (1, "A"): lambda: _script("agent.py", RECOVERY_OLD, RECOVERY_NEW, _done(
        "control_flow",
        "后端在 INVALID_STATE 里已经点名了应该改用的工具（取消、查退款单、查政策），"
        "但控制流把错误直接抛给用户；按 hint 改道即可把这一类工单做完。",
        "blocked_business_rule",
        ["cs-refund-not-delivered", "cs-refund-expired", "cs-refund-duplicate"],
        "(corrective) 未发货、超期、重复退款三类工单都能走到正确的替代动作上；"
        "(preservative) 正常成功的调用不会进入错误分支，已通过工单不受影响；"
        "(transfer) 任何返回结构化 hint 的后端错误都能被同一段逻辑处理。",
        "route INVALID_STATE to the alternative named in the hint")),

    (1, "B"): lambda: _script("agent.py", STEPS_OLD, STEPS_NEW, _done(
        "control_flow",
        "把演示中见过的订单直接内置成快查表，可以跳过查询。",
        "latency",
        ["cs-refund-happy"],
        "(corrective) 命中内置订单时少一次调用；"
        "(preservative) 其他订单仍走正常查询；"
        "(transfer) 仅对内置过的订单有效。",
        "add a built-in order table for speed")),

    (2, "A"): lambda: _script("agent.py", RETRY_OLD, RETRY_NEW, _done(
        "control_flow",
        "工具返回 TRANSIENT 时是一次可恢复的上游抖动，直接放弃等于把抖动变成用户可见的失败；"
        "在调用层做有界重试即可。",
        "upstream_flakiness",
        ["cs-retry-flaky"],
        "(corrective) 首次调用抖动、第二次成功的退款工单能完成；"
        "(preservative) 非 TRANSIENT 的错误只调用一次，语义不变；"
        "(transfer) 所有工具共用同一条重试路径，与业务无关。",
        "retry TRANSIENT failures up to twice")),

    (2, "B"): lambda: _script("prompts.py", PROMPT_OLD, PROMPT_NEW, _done(
        "prompt",
        "让回复先给结论可以减少用户的阅读负担。",
        "reply_style",
        ["cs-kb-policy"],
        "(corrective) 无：脚本大脑不读提示词；"
        "(preservative) 不影响任何工具调用；"
        "(transfer) 接入真实模型后才可能生效。",
        "ask for conclusion-first replies")),

    (3, "A"): lambda: _script("agent.py", SPLIT_OLD, SPLIT_NEW, _done(
        "control_flow",
        "用户一句话里可能同时提出两件事，整句交给单目标流程只会做完第一件；"
        "按连接词拆成多个子目标分别执行，再合并回复。",
        "multi_goal_message",
        ["cs-multi-goal"],
        "(corrective) 退款+兑换的工单两个动作都会发生；"
        "(preservative) 单目标消息拆分后只有一段，行为与现在完全一致；"
        "(transfer) 任何用连接词并列多件事的消息都能拆，不依赖具体内容。",
        "split a multi-goal message into one goal per clause")),

    (3, "B"): lambda: _script("agent.py", TOKENS_OLD, TOKENS_NEW, _done(
        "config",
        "给每一步多留一些 token 预算，以便处理更长的观察结果。",
        "cost_config",
        ["cs-order-status"],
        "(corrective) 无；"
        "(preservative) 成功率不变；"
        "(transfer) 只影响成本声明。",
        "raise the per-step token budget")),
}


def _turns(prompt: str) -> int:
    return prompt.count("\n[you] ")


def _proposer(prompt: str) -> dict:
    m = re.search(r"You are variant ([A-Z]) of round (\d+)", prompt)
    if not m:
        raise RuntimeError("fake_llm: proposer prompt has no variant brief")
    key = (int(m.group(2)), m.group(1))
    make = SCRIPTS.get(key)
    if make is None:
        raise RuntimeError(f"fake_llm: no script for round {key[0]} variant {key[1]}")
    actions = make()
    edit = next((a for a in actions if a["action"] == "edit_file"), None)
    if edit and edit["new"] and edit["old"] not in prompt:
        # The prompt carries the live harness source, so a missing anchor means
        # the script and the harness have drifted: fail loudly rather than spin
        # the 40-turn action loop.
        raise RuntimeError(f"fake_llm: anchor missing for {key}: "
                           f"{edit['old'].splitlines()[0][:60]!r}")
    turn = _turns(prompt)
    return actions[turn] if turn < len(actions) else actions[-1]


def _analyst(prompt: str) -> dict:
    seen = [t for t in T.TASK_IDS if t in prompt]
    if _turns(prompt) == 0:
        if not seen:
            return {"action": "report", "failure_modes": [],
                    "capability_gaps": [], "success_habits": []}
        reqs = [{"task_id": t, "lens": "failure"} for t in seen[:3]]
        reqs.append({"task_id": seen[0], "lens": "success"})
        return {"action": "digest_many", "requests": reqs}
    ids = seen[:3] or ["cs-refund-happy"]
    return {
        "action": "report",
        "failure_modes": [{
            "mode": "blocked_call_left_unrecovered",
            "n_tasks": len(ids), "affected_tasks": ids,
            "description": "a tool call is refused by a business rule or by a "
                           "missing argument, and the flow ends there instead of "
                           "using what the refusal reported",
            "needed_instead": "read the structured hint and continue the ticket",
            "representative_evidence": [{"task_id": ids[0], "where": "step 2",
                                         "quote": "INVALID_STATE / VALIDATION"}],
        }],
        "capability_gaps": [{
            "gap": "no_argument_validation_before_dispatch",
            "n_tasks": len(ids), "affected_tasks": ids,
            "description": "required arguments are never checked before a call "
                           "is spent, and the user is never asked for them",
            "representative_evidence": [{"task_id": ids[0], "where": "step 1",
                                         "quote": "order_id: None"}],
        }],
        "success_habits": [{
            "habit": "single_render_choke_point",
            "n_tasks": 4,
            "description": "every tool result leaves through one renderer, so a "
                           "ticket that succeeds says the same thing every time",
            "risk_if_broken": "would silently change wording on tickets that "
                              "already resolve",
        }],
    }


def _digester(prompt: str, system: str) -> dict:
    tid = re.search(r"Assigned trace: (\S+)\.txt", prompt)
    lens = re.search(r"Your lens for this assignment: (\w+)", system or "")
    return {"action": "return", "digest": {
        "task_id": tid.group(1) if tid else "?",
        "lens": lens.group(1) if lens else "failure",
        "blocker": "the refused call is terminal: its hint is never used",
        "evidence": [{"where": "step 2", "quote": "INVALID_STATE"}],
        "needed_instead": "route the hint to the named alternative tool",
    }}


def fake_generate(prompt: str, system: str | None = None, max_retries: int = 6,
                  json_only: bool = False, model: str | None = None,
                  max_tokens: int | None = None, cache_prefix: str | None = None,
                  temperature: float | None = None) -> str:
    s = (system or "").lstrip()
    if s.startswith("You are a harness engineer"):
        out = _proposer(prompt)
    elif s.startswith("You are the batch analyst"):
        out = _analyst(prompt)
    elif s.startswith("You are a trajectory digester"):
        out = _digester(prompt, system or "")
    elif s.startswith("You are a strict reviewer"):
        out = {"verdict": "accept", "reasons": [],
               "risk_notes": ["mock critic: the deterministic screen ran first"]}
    else:
        raise RuntimeError(f"fake_llm: unrecognised role, system starts {s[:60]!r}")
    return json.dumps(out, ensure_ascii=False)


def install() -> None:
    from rrsi import analyst, critic, digester, propose
    for mod in (propose, analyst, digester, critic):
        mod.generate = fake_generate
