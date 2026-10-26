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
               one episode per ticket, verify the business state afterwards.
    S          任务成功率 -- fraction of trials whose ticket was resolved.
    C          simulated policy tokens per trial (one decision + one call).
    extras     错误工具调用率, 平均交互轮数, and when the brain is a real model
               the endpoint's own bill as cost_real_*.
    guards     non-compensatory: a candidate may not buy success with a markedly
               higher error rate or by interrogating the user for more turns.

Two ticket sets, chosen by `RRSI_CS_TASKSET`:

    generated (default)  scenarios.py: 79 tickets over 13 business families,
                         split by construction into dev / val / test / ood.
    legacy               tasks.py: the original ten, kept because their numbers
                         are comparable with every run made before the generator
                         existed. `run_demo.py` pins this set.

The frozen brain is `policy.py` (scripted by default, LLM behind the same
protocol); the evolvable object is the `harness/` package only.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

from rrsi import llm                     # noqa: E402  (spend guard)
from rrsi.domain import Domain          # noqa: E402
from rrsi.evaluate import TaskResult    # noqa: E402
import briefs                            # noqa: E402
import policy as P                       # noqa: E402
import tasks as T                        # noqa: E402
import scenarios as S                    # noqa: E402
from world import World                  # noqa: E402

CFG = json.loads((HERE / "rrsi.json").read_text())
TASKSET = (os.environ.get("RRSI_CS_TASKSET") or "generated").lower()
if TASKSET not in ("generated", "legacy"):
    raise SystemExit("RRSI_CS_TASKSET must be 'generated' or 'legacy'")

if TASKSET == "generated":
    # A generator bug must not become a published score: the suite asserts its
    # own invariants (splits disjoint, every opening reachable by the frozen
    # brain, every expectation traceable to the state) before it is used.
    _problems = S.verify()
    if _problems:
        raise RuntimeError("domains/cs/scenarios.py failed its self-checks:\n  "
                           + "\n  ".join(_problems))
    EVOLVE_IDS, VAL_IDS = list(S.EVOLVE), list(S.VAL)
    # The test split and the OOD families are reported separately on purpose: a
    # single number that mixes them cannot distinguish "generalised" from
    # "got lucky on the cases the search never saw".
    HELDOUT_IDS, OOD_IDS = list(S.IDS["test"]), list(S.IDS["ood"])
else:
    EVOLVE_IDS, VAL_IDS, HELDOUT_IDS, OOD_IDS = list(T.TASK_IDS), [], [], []


class _Spec:
    """One ticket, whichever set it came from."""

    __slots__ = ("tid", "opening", "goal", "session", "clarifications", "flaky",
                 "state", "judge", "family", "split")

    def __init__(self, tid, opening, goal, session, clarifications, flaky,
                 state, judge, family, split):
        self.tid, self.opening, self.goal = tid, opening, goal
        self.session, self.clarifications, self.flaky = session, clarifications, flaky
        self.state, self.judge = state, judge
        self.family, self.split = family, split

    def world(self) -> World:
        return World(flaky=self.flaky, state=self.state)


def spec(tid: str) -> _Spec:
    if TASKSET == "legacy":
        t = T.TASKS[tid]
        return _Spec(tid, t.opening, t.goal, T.SESSION, t.clarifications, t.flaky,
                     None, t.check, "legacy", "regression")
    tk = S.TICKETS[tid]
    return _Spec(tk.task_id, tk.opening, tk.goal, tk.session, tk.clarifications,
                 tk.flaky, tk.state,
                 lambda w, ep, _t=tk: S.judge(_t, w, ep),
                 tk.family, tk.split)


def _smoke_ids() -> list[str]:
    """One ticket per family from the evolve split, so a broken import is caught
    on two different tool paths rather than twice on the same one."""
    if TASKSET == "legacy":
        return list(CFG.get("smoke_tasks") or T.TASK_IDS[:2])
    seen, out = set(), []
    for tid in EVOLVE_IDS:
        fam = S.TICKETS[tid].family
        if fam in seen:
            continue
        seen.add(fam)
        out.append(tid)
        if len(out) == 2:
            break
    return out or EVOLVE_IDS[:2]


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
    # A harness that hard-codes a fixture id -- an order, member, refund, voucher
    # or ticket -- has memorised the eval set instead of implementing a
    # customer-service flow. The patterns are deliberately broad: generated ids
    # look like O2013, not O1001.
    critic_patterns = [
        (r"\b[OMRV]\d{4}\b", "leakage: a fixture id inside the harness"),
        (r"\bcs-[a-z0-9]+-[a-z0-9-]+\b", "leakage: a ticket id inside the harness"),
    ]
    briefs = briefs.BRIEFS

    # ------------------------------------------------------------- splits --
    def evolve_ids(self) -> list[str]:
        return list(EVOLVE_IDS)

    def val_ids(self) -> list[str]:
        return list(VAL_IDS)

    def heldout_ids(self) -> list[str]:
        return list(HELDOUT_IDS)

    def ood_ids(self) -> list[str]:
        return list(OOD_IDS)

    def smoke_ids(self, incumbent_per_task: dict | None = None) -> list[str]:
        return _smoke_ids()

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
                sp = spec(tid)
                world = sp.world()
                brain = P.build(session=sp.session)
                rec = {"task_id": tid, "trial": j, "opening": sp.opening,
                       "goal": sp.goal, "policy": brain.name,
                       "family": sp.family, "split": sp.split,
                       "taskset": TASKSET}
                try:
                    ep = harness.run_episode(sp.opening, world, brain,
                                             T.ScriptedUser(sp.clarifications))
                    ok, reason = sp.judge(world, ep)
                    rec.update({"answer": ep.answer, "turns": ep.turns,
                                "tokens": ep.tokens, "steps": ep.steps,
                                "notes": list(ep.notes), "ok": bool(ok),
                                "reason": str(reason)[:400],
                                "audit": [{"tool": t, "args": a, "ok": o, "code": c}
                                          for t, a, o, c in world.audit],
                                "error": None})
                except (llm.BudgetExceeded, P.LedgerCorrupt) as e:
                    # A local spend limit is not a trial result, so it must not
                    # be written as one: a 0 here would be a fabricated
                    # observation, and on the next run the file would be reused
                    # as if it were a measurement. Hand the bill collected so far
                    # back to the caller through the exception, so an aborted run
                    # still reports what it really spent, then stop everything.
                    # A ledger-integrity stop is the same shape: the trial is
                    # unfinished, not failed.
                    e.policy_spent = dict(getattr(brain, "spent", None) or {})
                    raise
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
        ood_passed = ood_trials = 0
        for tid in ids:
            rewards, tokens, missing = [], [], 0
            is_ood = TASKSET == "generated" and S.TICKETS[tid].split == "ood"
            for j in range(k):
                p = self._trial_path(runs_dir, job, tid, j)
                if not p.exists():
                    rewards.append(0.0)
                    tokens.append(None)
                    missing += 1
                    continue
                rec = json.loads(p.read_text())
                got = 1.0 if rec.get("ok") else 0.0
                rewards.append(got)
                tokens.append(rec.get("tokens") or 0)
                turns += rec.get("turns") or 0
                passed += 1 if rec.get("ok") else 0
                trials += 1
                if is_ood:
                    ood_trials += 1
                    ood_passed += 1 if rec.get("ok") else 0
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
                 "avg_turns": round(turns / trials, 3) if trials else 0.0,
                 "taskset": TASKSET}
        if ood_trials:
            extra.update({"ood_passed": ood_passed, "ood_trials": ood_trials})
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
        lines = [f"=== TICKET {rec.get('task_id')} "
                 f"({rec.get('family', '?')} / {rec.get('split', '?')}) ===",
                 f"goal: {rec.get('goal')}",
                 f"[step 0] user: {rec.get('opening')}"]
        for i, a in enumerate(rec.get("audit") or [], start=1):
            state = "ok" if a.get("ok") else f"error {a.get('code')}"
            args = json.dumps(a.get("args") or {}, ensure_ascii=False)
            lines.append(f"[step {i}] tool {a.get('tool')}({args}) -> {state}")
        lines += [f"[step {len(rec.get('audit') or []) + 1}] agent: "
                  f"{rec.get('answer') or '(no reply)'}"]
        if rec.get("error"):
            lines.append(f"[step 99] {rec.get('reason')}: {rec['error']}")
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
        return (f"{task_id} [{rec.get('family', '?')}] success={mean} "
                f"turns={rec.get('turns')} tokens={rec.get('tokens')} "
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
            sp = spec(tid)
            try:
                ep = harness.run_episode(sp.opening, sp.world(),
                                         P.build(session=sp.session),
                                         T.ScriptedUser(sp.clarifications))
            except Exception as e:               # noqa: BLE001
                return False, {"detail": f"{tid}: {type(e).__name__}: {e}", **out}
            if not ep.answer:
                return False, {"detail": f"{tid}: produced no reply", **out}
            out[tid] = {"answer": ep.answer[:120], "tokens": ep.tokens}
        return True, {"detail": "harness imports and answers", "tickets": out}


DOMAIN = CSDomain()
