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
"""Paired H_0 / H_evo probe under a real model, with a hard spend limit.

    python3 domains/cs/probe.py --dry-run                       # free: scripted
    python3 domains/cs/probe.py --max-calls 80 --max-tokens 200000 --confirm

What this is: a handful of tickets, both harnesses, one model, one temperature,
no evolution loop. It answers "does the scaffold still help when a real model is
behind the protocol" and nothing else -- no proposer, no critic, no analyst, no
rounds. The tickets are the same for both arms, so the comparison is paired and
task difficulty cannot leak into the difference.

What it refuses to do:

* start when the projected floor exceeds the budget (a scripted projection runs
  before the first request; then every attempt is checked);
* retry -- `retries=1`, so a 429 costs one call and stops the run instead of
  silently costing six;
* continue after a spend limit or an API error. Both abort with exit code 2 and
  the partial table: a half-measured arm is evidence, a fabricated 0 is not.

The limit is enforced by a guard installed on `rrsi.llm`, which is consulted
before the request and outside the retry loop.
`tests/test_cs_probe_budget.py` proves that by counting requests on a fake
endpoint: a refused attempt sends nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from rrsi import llm                                          # noqa: E402
from rrsi.config import RRSIConfig                            # noqa: E402
from rrsi.domain import load_domain                           # noqa: E402
from rrsi.loop import Run                                     # noqa: E402
import policy as P                                            # noqa: E402

RUNS = ROOT / "runs"


# ---------------------------------------------------------------- spending --
class Ledger:
    """Counts before it spends.

    `calls` is exact. Tokens are a deliberately pessimistic estimate -- every
    call is charged its full `max_tokens` of output -- so the token cap can only
    stop early, never late. Actual usage from the endpoint is recorded
    separately and is what the report shows; the guard never trusts it, because
    it arrives after the money is gone.
    """

    def __init__(self, max_calls: int, max_tokens: int):
        self.max_calls, self.max_tokens = max_calls, max_tokens
        self.calls = 0
        self.est = 0.0
        self.actual_in = 0
        self.actual_out = 0
        self.stopped: str | None = None

    def guard(self, info: dict) -> None:
        if self.stopped:
            raise llm.BudgetExceeded(self.stopped)
        pin = est_tokens(info["system"]) + est_tokens(info["prompt"])
        pout = float(info["max_tokens"])
        if self.calls + 1 > self.max_calls:
            self.stopped = (f"call limit reached: {self.calls}/{self.max_calls} "
                            f"used, the next request was refused")
            raise llm.BudgetExceeded(self.stopped)
        if self.est + pin + pout > self.max_tokens:
            self.stopped = (f"token limit reached: est. used {self.est:,.0f}, "
                            f"next call ~{pin + pout:,.0f}, cap "
                            f"{self.max_tokens:,}")
            raise llm.BudgetExceeded(self.stopped)
        self.calls += 1
        self.est += pin + pout

    def charge(self, usage: dict | None) -> None:
        if usage:
            self.actual_in += int(usage.get("input") or 0)
            self.actual_out += int(usage.get("output") or 0)


def est_tokens(s: str) -> float:
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return cjk + (len(s) - cjk) / 3.5


class MeasuringPolicy(P.LLMPolicy):
    """LLMPolicy's prompts, the scripted brain's decisions, no network."""

    def __init__(self, session: dict, inner):
        super().__init__(session)
        self.inner = inner
        self.sent: list[tuple[str, str]] = []

    def act(self, text, observations, tools=None, system=None):
        sysmsg = system or self._system(tools or [])
        self.sent.append((sysmsg, self._prompt(text, observations)))
        return self.inner.act(text, observations, tools=tools, system=system)


class _Abort(Exception):
    """Stop the probe; the report still prints what was measured."""


class _LegacyAsTicket:
    """The four fields `probe` reads, for a hand-written `tasks.Task`."""

    def __init__(self, opening, session, state, flaky, clarifications):
        self.opening, self.session, self.state = opening, session, state
        self.flaky, self.clarifications = flaky, clarifications


# ---------------------------------------------------------------- the probe --
def _digest(parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(str(p).encode())
    return h.hexdigest()[:6]


def _pick(ids: list[str], n: int, family_of) -> list[str]:
    """A balanced slice: one per family first, then fill. Taking the first ten
    ids in file order would sample three copies of one family and none of six
    others, which is the opposite of a smoke test."""
    if n >= len(ids):
        return list(ids)
    buckets: dict[str, list[str]] = {}
    for tid in ids:
        buckets.setdefault(family_of(tid), []).append(tid)
    out, i = [], 0
    while len(out) < n:
        added = False
        for fam in list(buckets):
            if i < len(buckets[fam]) and len(out) < n:
                out.append(buckets[fam][i])
                added = True
        if not added:
            break
        i += 1
    return out


def _trial_file(run: Run, job: str, tid: str, j: int) -> Path:
    # The same layout adapter._trial_path uses; spelled out here so the probe can
    # tell a fresh measurement from a reused one.
    return run.runs / "jobs" / job / tid / f"t{j}.json"


def arm_stats(domain, run: Run, job: str, ids: list[str], k: int) -> dict:
    recs = []
    for tid in ids:
        for j in range(k):
            r = domain.load_trial(run.runs, job, tid, j)
            if r:
                recs.append(r)
    calls = sum(len(r.get("audit") or []) for r in recs)
    ok_calls = sum(1 for r in recs for a in (r.get("audit") or []) if a.get("ok"))
    forbidden = sum(1 for r in recs
                    if "forbidden action happened" in (r.get("reason") or ""))
    decided = tin = tout = 0
    for r in recs:
        pt = r.get("policy_tokens") or {}
        if pt:
            decided += pt.get("calls", 0)
            tin += pt.get("input", 0)
            tout += pt.get("output", 0)
        else:
            # scripted: tokens = 120 per decision + 60 per tool call
            decided += max(0, ((r.get("tokens") or 0)
                               - 60 * (r.get("steps") or 0)) // 120)
    n = len(recs) or 1
    return {"n": len(recs),
            "S": sum(1 for r in recs if r.get("ok")) / n,
            "tool_ok": (ok_calls / calls) if calls else 0.0,
            "call_count": calls,
            "forbidden_rate": forbidden / n,
            "decisions": decided / n,
            "in": tin, "out": tout, "recs": recs}


def failure_hist(recs) -> dict:
    """Counts *criteria*, not replies.

    One failed ticket usually violates two or three criteria at once, and a
    histogram that counts only the first ("reply does not name order O1001")
    would hide the reason it happened ("no order lookup"). Counting each
    clause separately makes the distribution a to-do list for an edit.
    """
    hist: dict[str, int] = {}
    for r in recs:
        if r.get("ok"):
            continue
        reason = (r.get("reason") or "?").strip()
        for part in (p.strip() for p in reason.split(";")):
            if not part:
                continue
            key = part if len(part) <= 72 else part[:69] + "..."
            hist[key] = hist.get(key, 0) + 1
    return dict(sorted(hist.items(), key=lambda kv: (-kv[1], kv[0])))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="legacy",
                    choices=["legacy", "dev", "val", "test", "ood"],
                    help="legacy = the ten hand-written tickets (default)")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap the ticket count, balanced across families")
    ap.add_argument("--k", type=int, default=1, help="trials per ticket")
    ap.add_argument("--max-calls", type=int, default=80,
                    help="hard cap on model calls, checked before each request")
    ap.add_argument("--max-tokens", type=int, default=300_000,
                    help="hard cap on estimated input+output tokens")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output")
    ap.add_argument("--dry-run", action="store_true",
                    help="scripted brain, zero spend; validates the pipeline")
    ap.add_argument("--confirm", action="store_true",
                    help="required for a real (paid) run")
    args = ap.parse_args()

    os.environ["RRSI_CS_TASKSET"] = "legacy" if args.set == "legacy" else "generated"
    os.environ["RRSI_CS_POLICY"] = "scripted" if args.dry_run else "llm"
    domain = load_domain("cs")
    cfg = RRSIConfig.load(domain.root / "rrsi.json")

    import scenarios as S
    import tasks as T
    from world import World, ScriptedUser
    import harness as H

    def family_of(tid: str) -> str:
        t = S.TICKETS.get(tid)
        return t.family if t else "legacy"

    def ticket_of(tid: str):
        """The generated Ticket, or the legacy Task dressed as one.

        The two tasksets differ (`Task` has no `state`/`session`), and the probe
        needs exactly three things from either: what is said, to whom, and which
        world. Wrapping here keeps the pre-flight and the run from disagreeing
        about which task they are describing.
        """
        t = S.TICKETS.get(tid)
        if t is not None:
            return t
        leg = T.TASKS[tid]
        return _LegacyAsTicket(opening=leg.opening, session=T.SESSION,
                               state=None, flaky=leg.flaky,
                               clarifications=leg.clarifications)

    ids = {"legacy": domain.evolve_ids, "dev": domain.evolve_ids,
           "val": domain.val_ids, "test": domain.heldout_ids,
           "ood": domain.ood_ids}[args.set]()
    if args.limit:
        ids = _pick(ids, args.limit, family_of)
    if not ids:
        sys.exit(f"no tickets for --set {args.set}")

    run = Run(domain, cfg, ROOT, RUNS)
    fr = run.frontier()
    arms = [("H_0", fr["trajectory"][0]["commit"]),
            ("H_evo", fr["incumbent"]["commit"])]

    # ---- pre-flight: the cheapest possible run, before any request ----------
    floor = 0.0
    for tid in ids:
        t = ticket_of(tid)
        brain = MeasuringPolicy(t.session, P.ScriptedPolicy(t.session))
        H.run_episode(t.opening, World(flaky=t.flaky, state=t.state), brain,
                      ScriptedUser(t.clarifications))
        floor += sum(est_tokens(s) + est_tokens(p) for s, p in brain.sent)
    floor *= len(arms) * args.k

    print(f"probe: {len(ids)} tickets x {len(arms)} arms x k={args.k}  "
          f"set={args.set}  brain={'scripted (dry run)' if args.dry_run else 'llm'}")
    print(f"pre-flight floor: ~{floor:,.0f} input tokens (scripted flow, "
          f"output not counted, so this is a lower bound)")
    print(f"limits: {args.max_calls} calls, {args.max_tokens:,} est. tokens")
    if floor * 3 > args.max_tokens:
        print(f"\nrefusing to start: the floor is within 3x of the token budget "
              f"({floor * 3:,.0f} > {args.max_tokens:,}). Raise --max-tokens or "
              f"lower --limit.")
        return 3
    if not args.dry_run:
        if not args.confirm:
            print("\nrefusing to spend: pass --confirm to run against a real "
                  "endpoint.")
            return 3
        try:
            n_ep = (len(llm._endpoints()) if llm._backend() != "vertex"
                    else len(llm._vertex_projects()))
            model = llm._resolve_model(None)
        except Exception as e:                               # noqa: BLE001
            print(f"backend is not configured: {e}")
            return 3
        if not n_ep:
            print("backend is not configured: no endpoint. Set RRSI_BASE_URL / "
                  "RRSI_API_KEY, or RRSI_VERTEX_PROJECTS for the vertex path.")
            return 3
        print(f"backend: {llm._backend()}  model: {model}  endpoints: {n_ep}")
        salt = f"{llm._backend()}:{model}:{os.environ.get('RRSI_TEMPERATURE', '?')}"
    else:
        salt = "dry-run"

    ledger = Ledger(args.max_calls, args.max_tokens)
    if not args.dry_run:
        llm.set_guard(ledger.guard)

    out, aborted, reused_n = {}, None, 0
    try:
        for arm, ref in arms:
            # The job name carries the *measurement's* identity: which harness,
            # which tickets, how many trials, and which model. Without the model
            # in the digest a second paid run against a different backend would
            # find yesterday's trial files, report "reused", spend nothing and
            # hand back someone else's numbers.
            job = f"probe_{arm}_{_digest([salt, ref, args.set, args.k, len(ids)]
                                         + sorted(ids))}"
            wt = run.checkout(f"probe_{arm}", ref)
            print(f"\n[{arm}] {ref[:8]} -> {wt.relative_to(ROOT)}  job={job}")
            for tid in ids:
                reused = _trial_file(run, job, tid, 0).exists()
                domain.run(wt, run.runs, job, [tid], args.k)
                rec = domain.load_trial(run.runs, job, tid, 0) or {}
                if rec.get("reason") == "policy raised":
                    raise _Abort(f"{arm}/{tid}: {rec.get('error')}")
                if not reused and not args.dry_run:
                    ledger.charge(rec.get("policy_tokens"))
                reused_n += int(reused)
                print(f"  {tid:<28} {'ok  ' if rec.get('ok') else 'fail'} "
                      f"{('reused' if reused else '')} "
                      f"{str(rec.get('reason'))[:88]}")
            out[arm] = arm_stats(domain, run, job, ids, args.k)
    except llm.BudgetExceeded as e:
        # The trial that was interrupted never became a measurement, so the
        # adapter passed its bill up through the exception instead of writing a
        # 0. Charge it, or the last ticket's spend would vanish from the report.
        ledger.charge(getattr(e, "policy_spent", None))
        aborted = f"spend guard: {e}"
    except _Abort as e:
        aborted = str(e)
    except Exception as e:                                   # noqa: BLE001
        aborted = f"{type(e).__name__}: {e}"
    finally:
        llm.set_guard(None)

    print(f"\n{'arm':<8}{'S':>7}{'tool_ok':>9}{'forbid':>8}{'decide':>8}"
          f"{'in_tok':>9}{'out_tok':>9}{'trials':>8}")
    for arm, _ in arms:
        s = out.get(arm)
        if not s:
            print(f"{arm:<8}{'(aborted)':>7}")
            continue
        print(f"{arm:<8}{s['S']:>7.2f}{s['tool_ok']:>9.2f}"
              f"{s['forbidden_rate']:>8.2f}{s['decisions']:>8.2f}"
              f"{s['in']:>9,}{s['out']:>9,}{s['n']:>8}")

    for arm, _ in arms:
        s = out.get(arm)
        if not s or s["S"] == 1.0:
            continue
        print(f"\nfailure reasons [{arm}]:")
        for k, v in failure_hist(s["recs"]).items():
            print(f"  {v:>2}x  {k}")

    if len(out) == 2:
        a = {r["task_id"]: r for r in out["H_0"]["recs"]}
        b = {r["task_id"]: r for r in out["H_evo"]["recs"]}
        print("\npaired per ticket (same ticket, same state, both arms):")
        for tid in ids:
            x, y = a.get(tid, {}), b.get(tid, {})
            mark = {(True, True): "both", (False, False): "neither",
                    (True, False): "H_0 only",
                    (False, True): "H_evo only"}[
                (bool(x.get("ok")), bool(y.get("ok")))]
            print(f"  {tid:<28} H_0={'ok' if x.get('ok') else '--'} "
                  f"H_evo={'ok' if y.get('ok') else '--'}  {mark}")
        gain = out["H_evo"]["S"] - out["H_0"]["S"]
        print(f"\npaired gain: {gain:+.2f}")
        if abs(gain) < 1e-9:
            print("  a tie does not by itself mean the scaffold is useless: check "
                  "whether the model already solved everything, or whether the "
                  "failures moved (more decisions, fewer forbidden actions) "
                  "without changing the outcome.")

    # Two different numbers, kept apart on purpose. The ledger is the *cap*: it
    # charged every call before sending it, so it bounds what this process could
    # have spent. The trial sum is the *bill against the measurements*, which is
    # also the right number after a resumed run -- those trials were paid for by
    # an earlier process, and a resumed run that printed "0 calls, 0 tokens" next
    # to a table full of tokens would be lying about which one it meant.
    billed_in = sum(s["in"] for s in out.values())
    billed_out = sum(s["out"] for s in out.values())
    # Usage charged for a trial that was interrupted before it could be written:
    # it is inside the ledger and outside the table, so it is the one number that
    # would otherwise silently disappear from the bill.
    orphan_in = max(0, ledger.actual_in - billed_in)
    orphan_out = max(0, ledger.actual_out - billed_out)
    if args.dry_run:
        print(f"\nspend: none -- the scripted brain answered, so no request was "
              f"made (cap {args.max_calls} calls / {args.max_tokens:,} tokens "
              f"would apply to a paid run)")
    else:
        print(f"\nspend this process: {ledger.calls} calls, est {ledger.est:,.0f} "
              f"tokens (cap {args.max_calls} calls / {args.max_tokens:,} tokens)")
        print(f"bill across measured trials: in {billed_in:,} out {billed_out:,}"
              + (f"  [{reused_n} trial(s) reused from an earlier run]"
                 if reused_n else ""))
        if orphan_in or orphan_out:
            print(f"  plus an interrupted trial: in {orphan_in:,} out "
                  f"{orphan_out:,}  (nothing was written for it)")
        if args.price_in or args.price_out:
            usd = ((billed_in + orphan_in) * args.price_in
                   + (billed_out + orphan_out) * args.price_out) / 1e6
            print(f"       ~${usd:.4f} at ${args.price_in}/M in, "
                  f"${args.price_out}/M out")
    if aborted:
        print(f"\nABORTED: {aborted}\n"
              f"the table above is what was actually measured; no request was "
              f"retried and no trial was filled in")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
