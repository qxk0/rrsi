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
"""Scripted stand-in for the four model roles, so the loop runs with zero cost.

`install()` rebinds `generate` in the modules that imported it
(`rrsi.propose`, `rrsi.analyst`, `rrsi.digester`, `rrsi.critic`). Nothing in
`rrsi/` changes; the fake lives entirely in the mock domain.

The scripts are deterministic and stateless: the turn is recovered by counting
the `[you]` markers the caller already wrote into the prompt transcript, so a
retried call replays the same step instead of drifting. Two candidates are
deliberately instructive rather than good:

  r0A  adds a `mul` branch        -> a real gain, accepted
  r0B  breaks `answer()`          -> a regression, rejected by the noise floor
  r1A  adds a `concat` branch     -> a further gain, accepted
  r1B  embeds the task table      -> caught by the critic, never evaluated
"""

from __future__ import annotations

import json
import re

import tasks as T

# --- edit payloads, as exact (old, new) pairs against harness/agent.py ------
MUL_OLD = ('    if op == "add":\n'
           '        return answer(int(task["a"]) + int(task["b"]))\n')
MUL_NEW = MUL_OLD + ('    if op == "mul":\n'
                     '        return answer(int(task["a"]) * int(task["b"]))\n')

ANSWER_OLD = 'def answer(value):\n    return str(value)\n'
ANSWER_NEW = 'def answer(value):\n    return "result=" + str(value)\n'

CONCAT_OLD = ('    if op == "mul":\n'
              '        return answer(int(task["a"]) * int(task["b"]))\n')
CONCAT_NEW = CONCAT_OLD + ('    if op == "concat":\n'
                           '        return answer(str(task["a"]) + str(task["b"]))\n')

LEAK_OLD = 'TOKENS = 400\n'
LEAK_NEW = 'TOKENS = 400  # LEAKED_TASK_TABLE\n'

__all__ = ["fake_generate", "install", "SCRIPTS"]


def _turns(prompt: str) -> int:
    """How many actions the caller has already appended to the transcript."""
    return prompt.count("\n[you] ")


def _require(prompt: str, old: str, where: str) -> str:
    """Fail loudly rather than let a stale script spin the action loop for 40
    turns: the prompt carries the current harness source, so a missing `old`
    means the script and the harness have drifted apart."""
    if old not in prompt:
        raise RuntimeError(f"fake_llm: {where} no longer matches harness/agent.py; "
                           f"the script and the harness have drifted")
    return old


def _edit(path: str, old: str, new: str) -> dict:
    return {"action": "edit_file", "path": path, "old": old, "new": new}


def _done(edits: list, summary: str) -> dict:
    return {"action": "done", "summary": summary, "edits": edits}


def _mul_script(prompt: str) -> list:
    old = _require(prompt, MUL_OLD, "the mul edit")
    return [
        {"action": "list_files"},
        {"action": "read_file", "path": "agent.py"},
        {"action": "list_traces"},
        {"action": "read_trace", "task_id": "t05", "detail": True},
        _edit("agent.py", old, MUL_NEW),
        _done([{
            "id": "C1",
            "component": "control_flow",
            "hypothesis": "solve() has no branch for multiplication, so every mul task "
                          "falls through to the fixed fallback; adding the branch "
                          "converts those trials to passes.",
            "targets_mode": "unsupported_operation",
            "predicted_affected": ["t05", "t06", "t07"],
            "retroactive_check": "(corrective) t05-t07 return the fallback today, so "
                                 "they convert as soon as a mul path exists; "
                                 "(preservative) the add branch is untouched, so "
                                 "t01-t04 keep passing; (transfer) any task whose op "
                                 "is a plain binary arithmetic operation is covered.",
            "regression_risk": "none: one new branch, no change to existing paths",
        }], "add a multiplication branch to solve()"),
    ]


def _regression_script(prompt: str) -> list:
    old = _require(prompt, ANSWER_OLD, "the answer() rewrite")
    return [
        {"action": "read_file", "path": "agent.py"},
        _edit("agent.py", old, ANSWER_NEW),
        _done([{
            "id": "C1",
            "component": "output_plumbing",
            "hypothesis": "prefixing every answer with 'result=' makes the output "
                          "self-describing.",
            "targets_mode": "unclear_output_format",
            "predicted_affected": ["t01", "t02"],
            "retroactive_check": "(corrective) none: the verifier compares exact "
                                 "strings; (preservative) this is the point of the "
                                 "demo, it breaks them; (transfer) it does not.",
            "regression_risk": "changes every answer, so every passing trial breaks",
        }], "prefix every answer with result="),
    ]


def _concat_script(prompt: str) -> list:
    old = _require(prompt, CONCAT_OLD, "the concat edit")
    return [
        {"action": "read_file", "path": "agent.py"},
        _edit("agent.py", old, CONCAT_NEW),
        _done([{
            "id": "C1",
            "component": "control_flow",
            "hypothesis": "the remaining failing task wants the two operands joined; "
                          "a concat branch covers it without disturbing arithmetic.",
            "targets_mode": "unsupported_operation",
            "predicted_affected": ["t08"],
            "retroactive_check": "(corrective) t08 returns the fallback today; "
                                 "(preservative) add and mul branches are untouched; "
                                 "(transfer) any operation over text operands follows "
                                 "the same shape.",
            "regression_risk": "none: one new branch",
        }], "add a concatenation branch to solve()"),
    ]


def _leak_script(prompt: str) -> list:
    old = _require(prompt, LEAK_OLD, "the leakage edit")
    return [
        {"action": "read_file", "path": "agent.py"},
        _edit("agent.py", old, LEAK_NEW),
        _done([{
            "id": "C1",
            "component": "config",
            "hypothesis": "marking the cost constant makes the harness easier to audit.",
            "targets_mode": "config_clarity",
            "predicted_affected": ["t08"],
            "retroactive_check": "(corrective) none; (preservative) no behaviour "
                                 "change; (transfer) it is a comment.",
            "regression_risk": "none",
        }], "annotate the cost constant"),
    ]


SCRIPTS = {(0, "A"): _mul_script, (0, "B"): _regression_script,
           (1, "A"): _concat_script, (1, "B"): _leak_script}


def _proposer(prompt: str) -> dict:
    m = re.search(r"You are variant ([A-Z]) of round (\d+)", prompt)
    if not m:
        raise RuntimeError("fake_llm: proposer prompt has no variant brief")
    key = (int(m.group(2)), m.group(1))
    script = SCRIPTS.get(key)
    if script is None:
        raise RuntimeError(f"fake_llm: no script for round {key[0]} variant {key[1]}")
    actions = script(prompt)
    turn = _turns(prompt)
    return actions[turn] if turn < len(actions) else actions[-1]


def _analyst(prompt: str) -> dict:
    seen = [t for t in T.TASKS if t in prompt]
    turn = _turns(prompt)
    if turn == 0:
        if not seen:
            return {"action": "report", "failure_modes": [],
                    "capability_gaps": [], "success_habits": []}
        requests = [{"task_id": t, "lens": "failure"} for t in seen[:2]]
        requests.append({"task_id": seen[0], "lens": "success"})
        return {"action": "digest_many", "requests": requests}
    ids = seen[:2] or ["t05"]
    return {
        "action": "report",
        "failure_modes": [{
            "mode": "unsupported_operation",
            "n_tasks": len(ids),
            "affected_tasks": ids,
            "description": "the harness has no dispatch branch for the requested "
                           "operation and returns one fixed fallback",
            "needed_instead": "a branch per operation shape, not per task",
            "representative_evidence": [{"task_id": ids[0], "where": "step 0",
                                         "quote": "'unsupported'"}],
        }],
        "capability_gaps": [{
            "gap": "no_operation_dispatch_table",
            "n_tasks": len(ids),
            "affected_tasks": ids,
            "description": "adding an operation means editing an if-chain, so each "
                           "gap is discovered one failure cluster at a time",
            "representative_evidence": [{"task_id": ids[0], "where": "step 0",
                                         "quote": "if op == 'add'"}],
        }],
        "success_habits": [{
            "habit": "single_str_coercion_choke_point",
            "n_tasks": 4,
            "description": "every answer leaves through answer(), so the format is "
                           "consistent across operations",
            "risk_if_broken": "Trial-wide mismatches if the choke point changes "
                              "formatting for paths that already pass.",
        }],
    }


def _digester(prompt: str, system: str) -> dict:
    tid = re.search(r"Assigned trace: (\S+)\.txt", prompt)
    lens = re.search(r"Your lens for this assignment: (\w+)", system or "")
    return {"action": "return", "digest": {
        "task_id": tid.group(1) if tid else "?",
        "lens": lens.group(1) if lens else "failure",
        "blocker": "the operation has no dispatch branch, so the fallback answer is "
                   "compared against the expected value",
        "evidence": [{"where": "step 0", "quote": "'unsupported'"}],
        "needed_instead": "one branch per operation",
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
               "risk_notes": ["mock critic: live code is reviewed by the "
                              "deterministic screen on the left of this call"]}
    else:
        raise RuntimeError(f"fake_llm: unrecognised role, system starts {s[:60]!r}")
    return json.dumps(out, ensure_ascii=False)


def install() -> None:
    """Rebind `generate` in every module that imported it at module load."""
    from rrsi import analyst, critic, digester, propose
    for mod in (propose, analyst, digester, critic):
        mod.generate = fake_generate
