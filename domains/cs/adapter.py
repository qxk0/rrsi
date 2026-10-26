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
"""Customer-service instance: a multi-tool agent over a simulated backend.

    Evaluate   import the candidate's `harness/` package from its worktree, run
               one episode per task, verify the business state afterwards.
    S          任务成功率 -- fraction of trials whose ticket was resolved.
    C          simulated policy tokens per trial (one per decision + one per call).
    extras     错误工具调用率 (calls that hit a business/validation error, i.e.
               the wrong tool or a bad argument) and 平均交互轮数 (assistant
               messages sent to the user).
    guards     non-compensatory: a candidate may not buy success with a markedly
               higher error rate or by interrogating the user for more turns.
    smoke      imports the harness and runs two tickets.

The frozen brain is `policy.py` (scripted by default, LLM behind the same
protocol); the evolvable object is the `harness/` package only.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

from rrsi.domain import Domain          # noqa: E402
from rrsi.evaluate import TaskResult    # noqa: E402
import briefs                            # noqa: E402
import policy as P                       # noqa: E402
import tasks as T                        # noqa: E402
from world import World                  # noqa: E402

CFG = json.loads((HERE / "rrsi.json").read_text())


def _load_harness(cs_dir: Path, tag: str):
    """Import a candidate's `harness/` package under a throwaway name.

    Each candidate lives in its own worktree, so two candidates both contain
    `harness/agent.py`; loading them as top-level modules would make the second
    one silently reuse the first one's code. A synthetic parent package with
    `__path__` pointed at that candidate's directory keeps them separate.
    """
    pkg = "_cs_cand_" + re.sub(r"\W", "_", str(tag))
    for name in [m for m in sys.modules if m == pkg or m.startswith(pkg + ".")]:
        del sys.modules[name]
    mod = types.ModuleType(pkg)
    mod.__path__ = [str(cs_dir)]
    mod.__package__ = pkg
    sys.modules[pkg] = mod
    return importlib.import_module(f"{pkg}.harness")


class CSDomain(Domain):
    name = "cs"
    harness_path = "harness"
    source_exts = {".py", ".md"}

    component_signals = [
        ("control_flow", [r"_before_call", r"_on_error", r"_call_with_retry",
                          r"_split_goals", r"MAX_STEPS"]),
        ("config", [r"TOKENS_PER_"]),
        ("prompt", [r"prompts\.SYSTEM"]),
    ]
    # A harness that hard-codes a fixture id, a refund id or a ticket name has
    # memorised the evolve set instead of implementing a客服流程.
    critic_patterns = [
        (r"\bO100[0-9]\b", "leakage: a fixture order id inside the harness"),
        (r"\bR600[0-9]\b", "leakage: a refund id inside the harness"),
        (r"\bcs-[a-z]+-[a-z-]+\b", "leakage: a ticket id inside the harness"),
    ]
    briefs = briefs.BRIEFS

    # ------------------------------------------------------------- splits --
    def evolve_ids(self) -> list[str]:
        return list(T.TASK_IDS)

    def smoke_ids(self, incumbent_per_task: dict | None = None) -> list[str]:
        return list(CFG.get("smoke_tasks") or T.TASK_IDS[:2])

    # ----------------------------------------------------------- Evaluate --
    def _trial_path(self, runs_dir, job: str, tid: str, j: int) -> Path:
        return Path(runs_dir) / "jobs" / job / tid / f"t{j}.json"

    def run(self, root: Path, runs_dir: Path, job: str, ids: list[str], k: int,
            log_prefix: str = "") -> None:
        harness = _load_harness(self.harness_dir(root).parent, job)
        for tid in ids:
            for j in range(k):
                out = self._trial_path(runs_dir, job, tid, j)
                if out.exists():                 # resume-safe
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                task = T.TASKS[tid]
                world = World(flaky=task.flaky)
                brain = P.build(session=T.SESSION)
                rec = {"task_id": tid, "trial": j, "opening": task.opening,
                       "goal": task.goal, "policy": brain.name}
                try:
                    ep = harness.run_episode(task.opening, world, brain,
                                             T.ScriptedUser(task.clarifications))
                    ok, reason = task.check(world, ep)
                    rec.update({"answer": ep.answer, "turns": ep.turns,
                                "tokens": ep.tokens, "steps": ep.steps,
                                "notes": list(ep.notes), "ok": bool(ok),
                                "reason": str(reason)[:400],
                                "audit": [{"tool": t, "args": a, "ok": o, "code": c}
                                          for t, a, o, c in world.audit],
                                "error": None})
                except P.PolicyError as e:        # the brain failed, not the harness
                    rec.update({"answer": "", "turns": 0, "tokens": 0, "steps": 0,
                                "notes": [], "ok": False,
                                "reason": "policy raised", "audit": [],
                                "error": f"{type(e).__name__}: {e}"})
                except Exception as e:            # noqa: BLE001 - a crash is a 0
                    rec.update({"answer": "", "turns": 0, "tokens": 0, "steps": 0,
                                "notes": [], "ok": False,
                                "reason": "harness raised", "audit": [],
                                "error": f"{type(e).__name__}: {e}"})
                spent = getattr(brain, "spent", None)
                if spent:
                    rec["policy_tokens"] = dict(spent)
                if getattr(brain, "degraded", 0):
                    rec["degraded_replies"] = brain.degraded
                out.write_text(json.dumps(rec, ensure_ascii=False, indent=1))

    def score(self, runs_dir: Path, job: str, ids: list[str], k: int
              ) -> tuple[dict, dict]:
        per_task = {}
        wrong = calls = turns = passed = trials = 0
        pin = pout = pcalls = degraded = 0
        for tid in ids:
            rewards, tokens, missing = [], [], 0
            for j in range(k):
                p = self._trial_path(runs_dir, job, tid, j)
                if not p.exists():
                    rewards.append(0.0)
                    tokens.append(None)
                    missing += 1
                    continue
                rec = json.loads(p.read_text())
                rewards.append(1.0 if rec.get("ok") else 0.0)
                tokens.append(rec.get("tokens") or 0)
                turns += rec.get("turns") or 0
                passed += 1 if rec.get("ok") else 0
                trials += 1
                pt = rec.get("policy_tokens") or {}
                pin += pt.get("input", 0)
                pout += pt.get("output", 0)
                pcalls += pt.get("calls", 0)
                degraded += rec.get("degraded_replies", 0)
                for a in rec.get("audit") or []:
                    calls += 1
                    if not a.get("ok") and a.get("code") != "TRANSIENT":
                        wrong += 1
            per_task[tid] = TaskResult(rewards=rewards, tokens=tokens,
                                       missing=missing)
        extra = {"passed": passed, "trials": trials, "tool_calls": calls,
                 "wrong_calls": wrong,
                 "wrong_tool_rate": round(wrong / calls, 4) if calls else 0.0,
                 "avg_turns": round(turns / trials, 3) if trials else 0.0}
        if pcalls:
            # Only meaningful when the brain is a real model: C above is the
            # harness's own TOKENS_PER_* budget, this is what the endpoint
            # actually billed. Kept out of C so the search signal stays
            # comparable between a scripted and a paid run.
            extra.update({"llm_calls": pcalls, "cost_real_input": pin,
                          "cost_real_output": pout,
                          "cost_real_tokens": pin + pout,
                          "degraded_replies": degraded})
        return per_task, extra

    # -------------------------------------------------------------- guards --
    def guards(self, incumbent, candidate) -> list[str]:
        """Non-compensatory criteria: a score gain may not be bought with a much
        higher error rate, nor by asking the user more and more questions."""
        out = []
        iw = float(incumbent.extra.get("wrong_tool_rate") or 0.0)
        cw = float(candidate.extra.get("wrong_tool_rate") or 0.0)
        room = float(CFG.get("max_wrong_tool_rise", 0.10))
        if cw > iw + room:
            out.append(f"错误工具调用率 {iw:.2f} -> {cw:.2f} (allowed +{room:.2f})")
        it = float(incumbent.extra.get("avg_turns") or 0.0)
        ct = float(candidate.extra.get("avg_turns") or 0.0)
        room = float(CFG.get("max_turn_rise", 1.5))
        if ct > it + room:
            out.append(f"平均交互轮数 {it:.2f} -> {ct:.2f} (allowed +{room:.2f})")
        return out

    # ----------------------------------------------------------- evidence --
    def load_trial(self, runs_dir: Path, job: str, task_id: str, trial: int):
        p = self._trial_path(runs_dir, job, task_id, trial)
        return json.loads(p.read_text()) if p.exists() else None

    def render_trace(self, rec: dict, detail: bool = False) -> str:
        lines = [f"=== TICKET {rec.get('task_id')} ===",
                 f"goal: {rec.get('goal')}",
                 f"[step 0] user: {rec.get('opening')}"]
        for i, a in enumerate(rec.get("audit") or [], start=1):
            state = "ok" if a.get("ok") else f"error {a.get('code')}"
            args = json.dumps(a.get("args") or {}, ensure_ascii=False)
            lines.append(f"[step {i}] tool {a.get('tool')}({args}) -> {state}")
        lines += [f"[step {len(rec.get('audit') or []) + 1}] agent: "
                  f"{rec.get('answer') or '(no reply)'}"]
        if rec.get("error"):
            lines.append(f"[step 99] harness raised {rec['error']}")
        lines += ["=== GRADER ===",
                  json.dumps({"resolved": bool(rec.get("ok")),
                              "detail": rec.get("reason"),
                              "turns": rec.get("turns"),
                              "tokens": rec.get("tokens")}, ensure_ascii=False)]
        if detail:
            lines += ["=== FULL RECORD ===",
                      json.dumps(rec, ensure_ascii=False, indent=1)]
        return "\n".join(lines)

    def task_row(self, task_id: str, rec: dict, tr) -> str:
        mean = f"{tr.mean:.2f}" if tr is not None else "n/a"
        return (f"{task_id} success={mean} turns={rec.get('turns')} "
                f"tokens={rec.get('tokens')} "
                f"tools={[a.get('tool') for a in rec.get('audit') or []]}")

    # --------------------------------------------------------------- gates --
    def smoke(self, root: Path, runs_dir: Path, job: str, ids: list[str]
              ) -> tuple[bool, dict]:
        try:
            harness = _load_harness(self.harness_dir(root).parent, job)
        except Exception as e:                   # noqa: BLE001
            return False, {"detail": f"harness does not import: {type(e).__name__}: {e}"}
        out = {}
        for tid in ids:
            task = T.TASKS[tid]
            try:
                world = World(flaky=task.flaky)
                ep = harness.run_episode(task.opening, world,
                                         P.build(session=T.SESSION),
                                         T.ScriptedUser(task.clarifications))
            except Exception as e:               # noqa: BLE001
                return False, {"detail": f"{tid}: {type(e).__name__}: {e}", **out}
            if not ep.answer:
                return False, {"detail": f"{tid}: produced no reply", **out}
            out[tid] = {"answer": ep.answer[:120], "tokens": ep.tokens}
        return True, {"detail": "harness imports and answers", "tickets": out}


DOMAIN = CSDomain()
