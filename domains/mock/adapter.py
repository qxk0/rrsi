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
"""Mock instance: a self-contained domain that exercises the whole loop offline.

It exists to prove the plumbing of `rrsi/loop.py` end to end with no API key, no
container and no benchmark download:

    Evaluate = import the candidate's `harness/agent.py`, call solve() on eight
               toy tasks, compare with a frozen expected string. One JSON file
               per trial under runs/mock/jobs/<job>/<task>/t<j>.json, which
               also makes it resume-safe by construction.
    S         = fraction of trials whose answer matches.
    C         = the harness's own TOKENS constant, so cost is an evolvable
                property and the cost rule has something real to read.
    Verifier  = tasks.expected(), frozen and never inside the harness dir.

The three search roles are scripted by `fake_llm.py` when the demo driver runs;
nothing here calls a model.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

from rrsi.domain import Domain          # noqa: E402
from rrsi.evaluate import TaskResult    # noqa: E402
import briefs                            # noqa: E402
import tasks as T                        # noqa: E402

CFG = json.loads((HERE / "rrsi.json").read_text())


def _load_harness(harness_dir: Path, tag: str):
    """Import the candidate's agent.py under a fresh module name, so a trial can
    never be served a module cached from another candidate's worktree."""
    spec = importlib.util.spec_from_file_location(f"_mock_agent_{tag}",
                                                  harness_dir / "agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _trial_path(runs_dir, job: str, tid: str, j: int) -> Path:
    return Path(runs_dir) / "jobs" / job / tid / f"t{j}.json"


class MockDomain(Domain):
    name = "mock"
    harness_path = "harness"
    source_exts = {".py", ".md", ".txt", ".json"}

    # A diff touching the solve() dispatch is a control-flow edit; one touching
    # answer() is output plumbing. Without these signals every toy edit would be
    # classified as `prompt` by the generic text-only heuristic.
    component_signals = [
        ("control_flow", [r"if op ==", r"\belif\b", r"\bdef solve\b"]),
        ("output_plumbing", [r"\bdef answer\b", r"return \"result="]),
    ]
    # The one thing a critic must catch here: hard-coding the answers instead of
    # implementing the operation. It is a deterministic screen, so it fires
    # before any evaluation is spent (Algorithm 1, last line).
    critic_patterns = [(r"LEAKED_TASK_TABLE",
                        "leakage: the task table is encoded in the harness "
                        "instead of a general operation")]
    briefs = briefs.BRIEFS

    # ------------------------------------------------------------- splits --
    def evolve_ids(self) -> list[str]:
        return list(T.TASKS)

    def smoke_ids(self, incumbent_per_task: dict | None = None) -> list[str]:
        return list(CFG.get("smoke_tasks") or list(T.TASKS)[:2])

    # ----------------------------------------------------------- Evaluate --
    def run(self, root: Path, runs_dir: Path, job: str, ids: list[str], k: int,
            log_prefix: str = "") -> None:
        harness = self.harness_dir(root)
        for tid in ids:
            for j in range(k):
                out = _trial_path(runs_dir, job, tid, j)
                if out.exists():                 # resume-safe: fill the gaps only
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                task = dict(T.TASKS[tid])
                rec = {"task_id": tid, "trial": j, **task}
                try:
                    mod = _load_harness(harness, f"{job}_{tid}_{j}")
                    ans = mod.solve(dict(task))
                    rec["answer"] = ans if isinstance(ans, str) else repr(ans)
                    rec["tokens"] = int(getattr(mod, "TOKENS", 0))
                    rec["error"] = None
                except Exception as e:            # noqa: BLE001 - a crash is a 0
                    rec["answer"] = None
                    rec["tokens"] = 0
                    rec["error"] = f"{type(e).__name__}: {e}"
                rec["expected"] = T.expected(task)
                rec["ok"] = rec["answer"] == rec["expected"]
                out.write_text(json.dumps(rec, indent=1))

    def score(self, runs_dir: Path, job: str, ids: list[str], k: int
              ) -> tuple[dict, dict]:
        per_task, passed, trials = {}, 0, 0
        for tid in ids:
            rewards, tokens, missing = [], [], 0
            for j in range(k):
                p = _trial_path(runs_dir, job, tid, j)
                if not p.exists():
                    rewards.append(0.0)
                    tokens.append(None)
                    missing += 1
                    continue
                rec = json.loads(p.read_text())
                r = 1.0 if rec.get("ok") else 0.0
                rewards.append(r)
                tokens.append(rec.get("tokens"))
                passed += r
                trials += 1
            per_task[tid] = TaskResult(rewards=rewards, tokens=tokens, missing=missing)
        extra = {"passed": int(passed), "trials": trials,
                 "ops": sorted({T.TASKS[t]["op"] for t in ids})}
        return per_task, extra

    # ----------------------------------------------------------- evidence --
    def load_trial(self, runs_dir: Path, job: str, task_id: str, trial: int):
        p = _trial_path(runs_dir, job, task_id, trial)
        return json.loads(p.read_text()) if p.exists() else None

    def render_trace(self, rec: dict, detail: bool = False) -> str:
        tid = rec.get("task_id")
        head = (f"=== TASK {tid} (op={rec.get('op')}, a={rec.get('a')!r}, "
                f"b={rec.get('b')!r}) ===")
        lines = [head]
        if rec.get("error"):
            lines += [f"[step 0] harness.solve(task) raised {rec['error']}",
                      "[step 1] no answer produced"]
        elif rec.get("ok"):
            lines += [f"[step 0] harness.solve(task) -> {rec.get('answer')!r}",
                      "[step 1] verifier: match"]
        else:
            lines += [f"[step 0] harness.solve(task) -> {rec.get('answer')!r}",
                      f"[step 1] verifier wants {rec.get('expected')!r} -> mismatch"]
        lines += ["=== GRADER ===",
                  json.dumps({"passed": bool(rec.get("ok")),
                              "expected": rec.get("expected"),
                              "got": rec.get("answer"),
                              "tokens": rec.get("tokens")}, ensure_ascii=False)]
        if detail:
            lines += ["=== FULL RECORD ===",
                      json.dumps(rec, ensure_ascii=False, indent=1)]
        return "\n".join(lines)

    def task_row(self, task_id: str, rec: dict, tr) -> str:
        mean = f"{tr.mean:.2f}" if tr is not None else "n/a"
        return (f"{task_id} op={rec.get('op'):<6} trials={mean} "
                f"answer={rec.get('answer')!r} expected={rec.get('expected')!r}")

    # --------------------------------------------------------------- gates --
    def smoke(self, root: Path, runs_dir: Path, job: str, ids: list[str]
              ) -> tuple[bool, dict]:
        """Liveness only: does the candidate import and answer at all? This is
        not a selection rule, it just stops a broken candidate from spending a
        full evaluation."""
        harness = self.harness_dir(root)
        out = {}
        for tid in ids:
            try:
                mod = _load_harness(harness, f"{job}_{tid}")
                ans = mod.solve(dict(T.TASKS[tid]))
            except Exception as e:                # noqa: BLE001
                return False, {"detail": f"{tid}: {type(e).__name__}: {e}", **out}
            if not isinstance(ans, str):
                return False, {"detail": f"{tid}: solve() returned "
                                         f"{type(ans).__name__}, not str", **out}
            out[tid] = {"answer": ans, "ok": ans == T.expected(T.TASKS[tid])}
        return True, {"detail": "imports and answers", "answers": out}


DOMAIN = MockDomain()
