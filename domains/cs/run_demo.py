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
"""Drive the whole RRSI loop over the customer-service domain, at zero cost.

    python3 domains/cs/run_demo.py [--reset]

One `baseline` and four rounds of Algorithm 1 + Algorithm 2. The four search
roles are answered by `domains/cs/fake_llm.py`; the frozen agent policy is the
deterministic `policy.ScriptedPolicy`. No network, no key, no container -- but
every other part is real: git worktrees per candidate, the leakage screen before
evaluation, the noise floor, the cost rule, the within-band rule, the two domain
guards, history attribution, and fast-forwarding `evolve/cs`.

Requires `domains/cs/harness` to be committed: candidates are checked out from a
commit, so the starting harness must exist in git.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

# This demo is the regression run for the ten hand-written tickets: its expected
# trajectory was measured against them. The generated suite is the default for
# everything else, so pin the set here rather than changing what `rrsi.py` sees.
os.environ["RRSI_CS_TASKSET"] = "legacy"

import fake_llm                                       # noqa: E402
from rrsi.config import RRSIConfig                    # noqa: E402
from rrsi.domain import load_domain                   # noqa: E402
from rrsi.loop import Run                             # noqa: E402

RUNS = ROOT / "runs"
BRANCH = "evolve/cs"
EXPECT_S = [0.40, 0.50, 0.80, 0.90, 1.00]


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True,
                          text=True)


def ensure_repo() -> bool:
    if not (ROOT / ".git").exists():
        print("[demo] no git repository: the loop needs worktrees and commits")
        return False
    if _git("rev-parse", "--verify", "HEAD").returncode != 0:
        print("[demo] the repository has no commit yet")
        return False
    if _git("cat-file", "-e", "HEAD:domains/cs/harness/agent.py").returncode != 0:
        print("[demo] domains/cs/harness is not committed; commit it first:\n"
              "       git add -A && git commit -m 'cs domain'")
        return False
    dirty = _git("status", "--porcelain", "--", "domains/cs/harness").stdout.strip()
    if dirty:
        # Candidates are checked out from a commit, so a dirty harness is not a
        # candidate -- it is silently ignored, and the run measures the last
        # commit instead of the edit you are looking at.
        print("[demo] domains/cs/harness has uncommitted changes; they would be\n"
              "       ignored because candidates come from a commit:\n" + dirty)
        return False
    return True


def reset_state() -> None:
    """Never deletes: an earlier run is archived under runs/ so its evidence
    stays inspectable."""
    state = RUNS / "cs"
    if state.exists():
        stamp = time.strftime("%H%M%S")
        dest = RUNS / f"cs.archived-{stamp}"
        n = 1
        while dest.exists():
            dest = RUNS / f"cs.archived-{stamp}-{n}"
            n += 1
        state.rename(dest)
        print(f"[demo] archived the previous run to {dest.relative_to(ROOT)}")
    _git("worktree", "prune")
    for branch in [BRANCH] + _git("branch", "--list", "cs/*").stdout.split():
        _git("branch", "-D", branch)


def banner(text: str) -> None:
    print(f"\n=== {text} " + "=" * max(0, 64 - len(text)))


def show_round(t: int) -> None:
    rdir = RUNS / "cs" / f"r{t}"
    for v in sorted(p for p in rdir.iterdir() if p.is_dir() and len(p.name) == 1):
        prop = json.loads((v / "proposal.json").read_text()) \
            if (v / "proposal.json").exists() else {}
        crit = json.loads((v / "critic.json").read_text()) \
            if (v / "critic.json").exists() else {}
        edits = prop.get("edits") or []
        print(f"  r{t}{v.name}: [{', '.join(e.get('component', '?') for e in edits)}] "
              f"critic={crit.get('verdict', '-')} "
              f"| {str((edits[0].get('hypothesis') if edits else '') or '')[:56]}")
    for d in (json.loads((rdir / "decisions.json").read_text())
              if (rdir / "decisions.json").exists() else []):
        s = "  n/a" if d.get("S") is None else f"{d['S']:.2f}"
        ds = "" if d.get("delta_S") is None else f" (dS {d['delta_S']:+.2f})"
        print(f"  -> {d['variant']}: S={s}{ds} admissible={d['admissible']}")
        print(f"     {d['reason']}")


def metrics_row(job: str) -> dict:
    p = RUNS / "cs" / "jobs" / job / "eval.json"
    if not p.exists():
        return {}
    ev = json.loads(p.read_text())
    return {"S": ev["S"], "C": ev["C"], **(ev.get("extra") or {})}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    if not ensure_repo():
        return 3
    if (RUNS / "cs").exists() and not args.reset:
        print("[demo] runs/cs already exists; re-run with --reset to start over")
        return 2
    reset_state()

    fake_llm.install()
    domain = load_domain("cs")
    cfg = RRSIConfig.load(domain.root / "rrsi.json")
    run = Run(domain, cfg, ROOT, RUNS)

    banner("baseline: Evaluate(H_0)")
    run.baseline("base")

    for t in range(cfg.T):
        banner(f"round {t}: Algorithm 1 (propose) then Algorithm 2 (select)")
        run.round(t)
        show_round(t)

    fr = json.loads((RUNS / "cs" / "frontier.json").read_text())

    banner("four metrics, per frontier commit")
    print(f"  {'t':>2}  {'S':>5}  {'cost':>6}  {'wrong_tool':>10}  {'turns':>6}  job")
    for e in fr["trajectory"]:
        m = metrics_row(e["job"])
        print(f"  {e['t']:>2}  {e['S']:5.2f}  {e['C']:6.0f}  "
              f"{m.get('wrong_tool_rate', 0):10.2f}  {m.get('avg_turns', 0):6.2f}  "
              f"{e['job']}")

    banner("edit history L_t")
    for line in (RUNS / "cs" / "history.jsonl").read_text().splitlines():
        r = json.loads(line)
        ds = "" if r.get("delta_S") is None else f"dS={r['delta_S']:+.2f}"
        print(f"  t={r['t']} {r['variant']} {str(r.get('component')):<14} "
              f"{str(r.get('outcome')):<14} {ds}")

    banner("git: the incumbent is a commit")
    print(_git("log", "--oneline", "--graph", BRANCH).stdout.rstrip())

    banner("harness diff, H_0 -> incumbent")
    print(_git("diff", f"{fr['trajectory'][0]['commit']}..{fr['incumbent']['commit']}",
               "--", "domains/cs/harness").stdout.rstrip() or "  (no change)")

    banner("checks")
    ok = True
    for e, want in zip(fr["trajectory"], EXPECT_S):
        hit = abs(e["S"] - want) < 1e-9
        ok &= hit
        print(f"  {'ok  ' if hit else 'FAIL'} S at t={e['t']}: {e['S']:.2f} "
              f"(expected {want:.2f})")
    outcomes = [json.loads(line)["outcome"]
                for line in (RUNS / "cs" / "history.jsonl").read_text().splitlines()]
    for want, count, what in [("ACCEPTED", 4, "four mechanisms accepted"),
                              ("REJECTED", 3, "regression + two no-ops refused"),
                              ("critic_reject", 1, "a leak stopped before eval")]:
        hit = outcomes.count(want) == count
        ok &= hit
        print(f"  {'ok  ' if hit else 'FAIL'} {what}: {outcomes.count(want)} x {want}")
    final = metrics_row(fr["incumbent"]["job"])
    reached = final.get("passed") == 20 and final.get("trials") == 20
    ok &= reached
    print(f"  {'ok  ' if reached else 'FAIL'} all 20 trials resolved "
          f"({final.get('passed')}/{final.get('trials')})")
    print(f"\n[demo] {'PASS' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
