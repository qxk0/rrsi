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
"""Drive `rrsi/loop.py` end to end on the mock domain, at zero cost.

    python3 domains/mock/run_demo.py [--reset]

One `baseline` (Evaluate H_0) and two rounds of Algorithm 1 + Algorithm 2. The
four model roles are answered by `domains/mock/fake_llm.py`, so no network, no
key, no container -- but every other part of the loop is real: git worktrees per
candidate, the critic screen, parallel evaluation, the noise-adjusted floor,
the cost rule, the edit history, fast-forwarding `evolve/mock`, and the
frontier/trajectory bookkeeping.

The one prerequisite is a git repository: the loop isolates candidates in
worktrees and records the incumbent as a commit. If this checkout has none
(a source archive), the demo initialises one and says so.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import fake_llm                                       # noqa: E402
from rrsi import gitops                               # noqa: E402
from rrsi.config import RRSIConfig                    # noqa: E402
from rrsi.domain import load_domain                   # noqa: E402
from rrsi.loop import Run                             # noqa: E402

RUNS = ROOT / "runs"
BRANCH = "evolve/mock"


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True,
                          text=True)


def ensure_repo() -> None:
    if not (ROOT / ".git").exists():
        print("[demo] no git repository here: initialising one "
              "(the loop needs worktrees and a commit as the incumbent)")
        _git("init", "-q")
    if _git("rev-parse", "--verify", "HEAD").returncode != 0:
        print("[demo] creating the initial commit")
        _git("add", "-A")
        _git("-c", "user.email=rrsi@localhost", "-c", "user.name=rrsi",
             "commit", "-q", "-m", "initial state (rrsi mock demo)")


def reset_state() -> None:
    """Start a clean run WITHOUT deleting anything: the previous state is moved
    aside under runs/, so it stays inspectable and the demo never destroys the
    evidence of an earlier attempt."""
    state = RUNS / "mock"
    if state.exists():
        stamp = time.strftime("%H%M%S")
        dest = RUNS / f"mock.archived-{stamp}"
        n = 1
        while dest.exists():
            dest = RUNS / f"mock.archived-{stamp}-{n}"
            n += 1
        state.rename(dest)
        print(f"[demo] archived the previous state to {dest.relative_to(ROOT)}")
    _git("worktree", "prune")
    for branch in [BRANCH] + _git("branch", "--list", "mock/*").stdout.split():
        _git("branch", "-D", branch)


def banner(text: str) -> None:
    print(f"\n=== {text} " + "=" * max(0, 66 - len(text)))


def show_round(t: int, cfg) -> None:
    rdir = RUNS / "mock" / f"r{t}"
    prep = sorted(p for p in rdir.iterdir() if p.is_dir() and len(p.name) == 1)
    for v in prep:
        proposal = json.loads((v / "proposal.json").read_text()) \
            if (v / "proposal.json").exists() else {}
        smoke = json.loads((v / "smoke.json").read_text()) \
            if (v / "smoke.json").exists() else {}
        crit = json.loads((v / "critic.json").read_text()) \
            if (v / "critic.json").exists() else {}
        print(f"  r{t}{v.name}: proposal={proposal.get('status', '-')} "
              f"edits={len(proposal.get('edits') or [])} "
              f"components={[e.get('component') for e in proposal.get('edits') or []]} "
              f"critic={crit.get('verdict', '-')} "
              f"smoke={'ok' if smoke.get('ok') else ('-' if not smoke else 'fail')}")
    decisions = json.loads((rdir / "decisions.json").read_text()) \
        if (rdir / "decisions.json").exists() else []
    for d in decisions:
        s = "n/a" if d.get("S") is None else f"{d['S']:.3f}"
        ds = "" if d.get("delta_S") is None else f" dS={d['delta_S']:+.3f}"
        print(f"  -> {d['variant']}: S={s}{ds} admissible={d['admissible']}")
        print(f"     {d['reason']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reset", action="store_true",
                    help="delete runs/mock and the mock/* branches first")
    args = ap.parse_args()

    ensure_repo()
    if (RUNS / "mock").exists():
        if not args.reset:
            print("[demo] runs/mock already exists; re-run with --reset to start over")
            return 2
        reset_state()
    else:
        reset_state()

    fake_llm.install()
    domain = load_domain("mock")
    cfg = RRSIConfig.load(domain.root / "rrsi.json")
    run = Run(domain, cfg, ROOT, RUNS)

    banner("step 1-2: baseline, Evaluate(H_0)")
    ev0 = run.baseline("base")

    for t in range(cfg.T):
        banner(f"round {t}: Algorithm 1 (propose) then Algorithm 2 (select)")
        run.round(t)
        show_round(t, cfg)

    fr = json.loads((RUNS / "mock" / "frontier.json").read_text())
    banner("frontier")
    for e in fr["trajectory"]:
        print(f"  t={e['t']} S={e['S']:.4f} C={e['C']} commit={e['commit']} "
              f"job={e['job']}")
    print(f"  S* = {fr['S_star']:.4f}   incumbent = {fr['incumbent']['commit']}")

    banner("edit history L_t")
    for line in (RUNS / "mock" / "history.jsonl").read_text().splitlines():
        r = json.loads(line)
        ds = "" if r.get("delta_S") is None else f"dS={r['delta_S']:+.3f}"
        print(f"  t={r['t']} {r['variant']} {str(r.get('component')):<14} "
              f"{str(r.get('outcome')):<14} {ds}")

    banner("git: the incumbent is a commit")
    print(_git("log", "--oneline", "--graph", BRANCH).stdout.rstrip())

    banner("harness diff, H_0 -> incumbent")
    print(_git("diff", f"{fr['trajectory'][0]['commit']}..{fr['incumbent']['commit']}",
               "--", "domains/mock/harness").stdout.rstrip() or "  (no change)")

    # ---------------------------------------------------------------- check --
    banner("checks")
    expect = [0.5, 0.875, 1.0]
    ok = True
    for e, want in zip(fr["trajectory"], expect):
        hit = abs(e["S"] - want) < 1e-9
        ok &= hit
        print(f"  {'ok  ' if hit else 'FAIL'} S at t={e['t']}: {e['S']:.2f} "
              f"(expected {want:.2f})")
    outcomes = [json.loads(l)["outcome"]
                for l in (RUNS / "mock" / "history.jsonl").read_text().splitlines()]
    for want, msg in [("ACCEPTED", "a candidate was accepted"),
                      ("REJECTED", "a regression was blocked by the floor"),
                      ("LOST", "an admissible-but-not-best candidate lost")]:
        hit = want in outcomes
        ok &= hit or want == "LOST"
        print(f"  {'ok  ' if hit else 'note'} {msg} ({want})")
    # Regression guard for the Windows bug this demo surfaced: a backslash tree
    # path used to fail silently and be recorded as a bogus hash.
    try:
        gitops.tree_hash(ROOT, BRANCH, r"domains\mock\harness")
    except RuntimeError:
        print("  ok   tree_hash rejects a backslash tree path instead of "
              "returning an echoed argument")
    else:
        ok = False
        print("  FAIL tree_hash silently accepted a backslash tree path")
    for path in ("frontier.json", "history.jsonl", "r0/decisions.json",
                 "r1/decisions.json"):
        exists = (RUNS / "mock" / path).exists()
        ok &= exists
        print(f"  {'ok  ' if exists else 'FAIL'} wrote runs/mock/{path}")
    print(f"\n[demo] {'PASS' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
