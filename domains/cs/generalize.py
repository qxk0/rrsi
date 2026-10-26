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
"""Did the gain generalise, or did it memorise ten tickets?

    python3 domains/cs/generalize.py            # needs runs/cs/frontier.json
    python3 domains/cs/generalize.py --k 3

Evaluates two harnesses -- the base commit H_0 and the evolved incumbent -- on
the four generated splits, with the scripted brain. Costs nothing, and it is the
only honest answer available before a paid run:

    dev    the split the search read; a gain here is expected
    val    same families, unseen instances; never used by the search
    test   same families, unseen instances; touched once, after the fact
    ood    three mechanisms the search never saw

The interesting cell is not any single number: it is whether the dev gain
survives on val/test. A gain that only exists on dev is memorisation dressed up
as learning. A gain that survives val/test but dies on ood is a real but narrow
fix, and that is worth saying out loud rather than hiding in an average.

Re-running is free and resume-safe: trials are cached per label, so changing the
generator and re-running only measures the tickets whose state changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from rrsi.config import RRSIConfig                    # noqa: E402
from rrsi.domain import load_domain                   # noqa: E402
from rrsi.loop import Run                             # noqa: E402

RUNS = ROOT / "runs"
SPLITS = ("dev", "val", "test", "ood")


def _ids(domain) -> dict:
    return {"dev": domain.evolve_ids(), "val": domain.val_ids(),
            "test": domain.heldout_ids(), "ood": domain.ood_ids()}


def _digest(ids: list[str], family_of, ref: str) -> str:
    """A fingerprint of the ticket *content* and the harness commit.

    Trials are cached per file name, so without this a regenerated ticket -- or
    the same tickets against a different harness commit -- would silently reuse
    yesterday's measurement, and the run would look free because nothing was
    measured. Both halves matter: the ticket hash catches a changed state, the
    commit hash catches a moved branch.
    """
    h = hashlib.sha1(ref.encode())
    for tid in sorted(ids):
        h.update(repr((tid, family_of(tid))).encode())
    return h.hexdigest()[:6]


def _arms(fr: dict) -> list[tuple[str, str]]:
    base = fr["trajectory"][0]["commit"]
    champ = fr["incumbent"]["commit"]
    return [("H_0", base), ("H_evo", champ)]


def _fingerprint(domain):
    """Content digest of one ticket, for caching labels."""
    if (os.environ.get("RRSI_CS_TASKSET") or "generated") == "legacy":
        return lambda tid: tid
    import scenarios as S

    def f(tid: str) -> str:
        t = S.TICKETS[tid]
        return repr((t.family, t.opening, t.state, sorted(t.allowed_tools),
                     t.required, [n for n, _ in t.postconditions],
                     [n for n, _ in t.forbidden], t.expect_say, t.must_not_say,
                     t.flaky, t.clarifications))
    return f


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=None, help="trials per ticket")
    ap.add_argument("--json", default=None, help="write the matrix to this path")
    args = ap.parse_args()

    domain = load_domain("cs")
    cfg = RRSIConfig.load(domain.root / "rrsi.json")
    run = Run(domain, cfg, ROOT, RUNS)
    fr = run.frontier()
    ids = _ids(domain)
    k = args.k or cfg.k
    fp = _fingerprint(domain)

    print(f"taskset={os.environ.get('RRSI_CS_TASKSET') or 'generated'} k={k}  "
          f"tickets: " + "  ".join(f"{s}={len(ids[s])}" for s in SPLITS))

    table = {}
    for arm, ref in _arms(fr):
        for split in SPLITS:
            if not ids[split]:
                continue
            label = f"{arm}_{split}_{_digest(ids[split], fp, ref)}"
            ev = run.heldout(label, ids[split], ref=ref, k=k)
            table[(arm, split)] = ev

    print(f"\n{'arm':<8}" + "".join(f"{s + '(' + str(len(ids[s])) + ')':>14}"
                                    for s in SPLITS))
    for arm, _ in _arms(fr):
        row = f"{arm:<8}"
        for split in SPLITS:
            ev = table.get((arm, split))
            row += f"{ev.S:>14.2f}" if ev else f"{'-':>14}"
        print(row)
    row = f"{'delta':<8}"
    for split in SPLITS:
        a, b = table.get(("H_0", split)), table.get(("H_evo", split))
        row += f"{(b.S - a.S):>+14.2f}" if a and b else f"{'-':>14}"
    print(row)

    # Per-family detail for the arm that matters, on the splits nobody searched.
    for split in ("test", "ood"):
        ev = table.get(("H_evo", split))
        if not ev:
            continue
        fams = {}
        for tid, tr in ev.per_task.items():
            fam = domain.load_trial(runs_dir=RUNS / "cs", job=ev.job,
                                    task_id=tid, trial=0).get("family", "?")
            fams.setdefault(fam, []).append(tr.mean)
        print(f"\nH_evo on {split}:")
        for fam in sorted(fams):
            vals = fams[fam]
            print(f"  {fam:<22}{sum(vals) / len(vals):.2f}  "
                  f"({int(sum(vals))}/{len(vals)})")

    dv = table[("H_evo", "dev")].S - table[("H_0", "dev")].S
    tv = table[("H_evo", "test")].S - table[("H_0", "test")].S
    ov = table[("H_evo", "ood")].S - table[("H_0", "ood")].S
    print(f"\ndev gain {dv:+.2f}, test gain {tv:+.2f}, ood gain {ov:+.2f}")
    if dv > 0 and tv < 0.5 * dv:
        print("  ! the gain does not survive unseen instances: memorisation")
    elif tv > 0 and ov < 0.5 * tv:
        print("  ~ the gain survives unseen instances but not unseen mechanisms;")
        print("    that is a real, narrow fix -- report it as such, not as a mean")
    elif tv > 0:
        print("  ok the gain survives both. Only a paid LLM run can say whether a")
        print("     model exploits the same scaffold.")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {f"{a}/{s}": {"S": e.S, "C": e.C, "extra": e.extra}
             for (a, s), e in table.items()}, indent=1, ensure_ascii=False))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
