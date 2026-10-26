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
  the partial table: a half-measured arm is evidence, a fabricated 0 is not;
* forget what an earlier process spent. Every request is reserved in
  `runs/cs/probe_spend.jsonl` *before* it is sent, so the caps bound the
  experiment rather than one attempt at it. `--reset-spend` is the only way to
  get a fresh allowance, and it says so out loud.

Three things the report keeps apart, because a `S` score hides all of them:
`not measured` (never sent), `measured and failed`, and `interrupted` (a request
was sent but no trial was written). Only the middle one is a result.

The limit is enforced by a guard installed on `rrsi.llm`, which is consulted
before the request and outside the retry loop.
`tests/test_cs_probe_budget.py` proves that by counting requests on a fake
endpoint: a refused attempt sends nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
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
class Journal:
    """Append-only record of every request this probe ever sent, on disk.

    Why a file: a cap that lives only in a process is a cap on *one attempt*.
    Stop and restart, and the same `--max-calls 40` authorises another 40 -- so
    "hard limit" would mean "hard limit per crash". A crash-safe append-only
    journal is the cheapest thing that survives a kill -9: each line is written
    and flushed before the request goes out, so a request that was cut off
    mid-flight is still counted on the next run.

    A torn last line (power loss mid-write) is skipped rather than fatal: it can
    only lose the record of one call, and every other line still sums.

    Lines are one of
      {"ev": "reserve", "exp": ..., "calls": 1, "est_in": .., "est_out": ..}
      {"ev": "settle",  "exp": ..., "in": .., "out": .., "cached": .., ...}
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def totals(self, exp: str | None = None) -> dict:
        """Sum the journal, optionally for one experiment. Never raises.

        `reserved_calls` and `settled_calls` are the two halves that matter for
        an abnormal exit: a request can be reserved and never settled (timeout,
        crash, a provider that returns no `usage`). Those calls are neither a
        confirmed bill nor free -- they are spend of unknown size, and the
        difference between the two counts is the only honest way to say so.
        """
        total = {"calls": 0, "est_in": 0.0, "est_out": 0.0, "usd": 0.0,
                 "in": 0, "out": 0, "cached": 0, "reasoning": 0,
                 "reserved_calls": 0, "settled_calls": 0, "bad": 0, "torn": 0}
        if not self.path.exists():
            return total
        lines = [ln.strip() for ln in
                 self.path.read_text(encoding="utf-8",
                                     errors="replace").splitlines()]
        lines = [ln for ln in lines if ln]
        for i, line in enumerate(lines):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # A torn line can only be the *tail*: every write is one
                # complete line followed by fsync, so an append cannot damage an
                # earlier one. A tail that fails to parse is a request whose
                # reservation was being written when the process died, so it is
                # counted as an unmeasured reservation rather than dropped --
                # dropping it would be the one error direction that loosens the
                # cap instead of tightening it. Mid-file damage is something
                # else (a hand edit, an older format): counted separately, not
                # silently charged.
                total["bad"] += 1
                if i == len(lines) - 1:
                    total["torn"] += 1
                continue
            if exp is not None and rec.get("exp") != exp:
                continue
            for k in ("calls", "est_in", "est_out", "usd", "in", "out", "cached",
                      "reasoning"):
                total[k] += rec.get(k) or 0
            if rec.get("ev") == "reserve":
                total["reserved_calls"] += int(rec.get("calls") or 1)
            elif rec.get("ev") == "settle":
                total["settled_calls"] += int(rec.get("n") or 1)
        return total

    def starts(self, model: str) -> list[dict]:
        """Every experiment header, newest last. Used to spot pilot samples."""
        out = []
        if not self.path.exists():
            return out
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("ev") == "start":
                out.append(rec)
        return out

    def models(self, exp: str | None = None) -> tuple[list[str], list[str]]:
        """(requested, served) model ids seen in this experiment's settle lines.

        Read from disk so a resumed process still knows what answered the part of
        the experiment that ran before it existed. Two separate lists: the id we
        asked for is an input to the measurement, the id that answered is an
        observation, and collapsing them into one "model" field is how a report
        ends up confirming the name it was configured with.
        """
        asked: list[str] = []
        served: list[str] = []
        if not self.path.exists():
            return asked, served
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if exp is not None and rec.get("exp") != exp:
                continue
            for row in rec.get("evidence") or []:
                a, s = row.get("requested"), row.get("served")
                if a and a not in asked:
                    asked.append(a)
                if s and s not in served:
                    served.append(s)
            for mid in rec.get("served") or []:
                if mid not in served:
                    served.append(mid)
        return asked, served

    def append(self, rec: dict) -> None:
        rec = dict(rec)
        rec["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


class Ledger:
    """Counts before it spends, and remembers across processes.

    `calls` is exact. Tokens are a deliberately pessimistic estimate -- every
    call is charged its full `max_tokens` of output -- so the token cap can only
    stop early, never late. `est_in` and `est_out` are kept apart so the report
    can show how the *input* estimator compares with what the provider actually
    charged; a single combined number could hide a systematic undercount in one
    half behind slack in the other.

    The cap is on the experiment, not on the process: counters start from the
    journal, so a resumed run has less budget left, not a fresh allowance.

    `max_usd` is a third, independent cap, and it is not a restatement of the
    token cap. The token cap prices one token at one token; money prices them
    two different ways at two different rates, so a token cap of 120k is
    compatible with wildly different bills depending on the input/output split
    and on whether the provider discounts cached input. Worse, the token cap's
    safety rests on `est_in` not undercounting -- and the only measurement we
    have says it is 12% conservative, which is one sample, not a guarantee. An
    amount is the unit the operator actually agreed to, so it gets its own
    check, computed from the same worst case (input estimate + full
    `max_tokens`) and carried across restarts on the same journal.
    """

    def __init__(self, max_calls: int, max_tokens: int,
                 journal: Journal | None = None, exp: str = "",
                 reset: bool = False, max_usd: float = 0.0,
                 price_in: float = 0.0, price_out: float = 0.0):
        self.max_calls, self.max_tokens = max_calls, max_tokens
        self.max_usd = float(max_usd or 0.0)
        self.price_in, self.price_out = float(price_in or 0.0), float(
            price_out or 0.0)
        self.journal, self.exp = journal, exp
        before = journal.totals(exp) if (journal and exp and not reset) else {}
        self.restored = {"calls": int(before.get("calls") or 0),
                         "est": float(before.get("est_in") or 0)
                         + float(before.get("est_out") or 0),
                         "usd": float(before.get("usd") or 0.0),
                         "in": int(before.get("in") or 0),
                         "out": int(before.get("out") or 0),
                         "torn": int(before.get("torn") or 0)}
        self.calls = 0
        self.est_in = 0.0
        self.est_out = 0.0
        self.est_usd = 0.0
        self.actual_in = 0
        self.actual_out = 0
        self.cached = 0
        self.reasoning = 0
        self.reserved_calls = 0
        self.settled_calls = 0
        self.torn = 0
        if before:
            self._absorb(before)
        self.asked: list[str] = []
        self.served: list[str] = []
        if journal and exp and not reset:
            self.asked, self.served = journal.models(exp)
        self.stopped: str | None = None

    def _absorb(self, t: dict) -> None:
        """Fold the journal's totals in, never downward.

        `max` per field rather than assignment: while this process runs it is the
        only writer of its own counters, but it is not the only writer of the
        file. Taking the larger of memory and disk means a reservation that
        another process wrote is honoured even if this process had already read
        the file and moved on.

        A torn tail is a request whose reservation never finished being written.
        Its size is unknown, so it is counted as a *reservation* and not as
        tokens: the call cap tightens by one, the token cap does not silently
        gain room. This is the one place where an unknown has to become a number,
        and it becomes the smallest number that is certainly safe.
        """
        self.calls = max(self.calls, int(t.get("calls") or 0))
        self.est_in = max(self.est_in, float(t.get("est_in") or 0))
        self.est_out = max(self.est_out, float(t.get("est_out") or 0))
        self.est_usd = max(self.est_usd, float(t.get("usd") or 0))
        self.actual_in = max(self.actual_in, int(t.get("in") or 0))
        self.actual_out = max(self.actual_out, int(t.get("out") or 0))
        self.cached = max(self.cached, int(t.get("cached") or 0))
        self.reasoning = max(self.reasoning, int(t.get("reasoning") or 0))
        self.torn = max(self.torn, int(t.get("torn") or 0))
        self.reserved_calls = max(
            self.reserved_calls,
            int(t.get("reserved_calls") or 0) + int(t.get("torn") or 0))
        self.settled_calls = max(self.settled_calls,
                                 int(t.get("settled_calls") or 0))

    def refresh(self) -> None:
        """Re-read the shared journal before deciding, not just at startup.

        Two probes started against the same experiment read the journal, both
        see the same spent total, and both conclude the whole cap is theirs --
        the same failure as a cap that resets per process, reached by a different
        route. Re-reading inside the guard shrinks that window from one run to
        one request, and needs no lock: a lock file has a lifetime problem (who
        removes it after a kill -9) and a stale one can wedge the probe, while an
        append-only file has neither.

        It is not atomic. Two processes reaching the guard in the same
        millisecond can each be authorised one request before either reservation
        lands, so the overshoot is bounded by *one request per concurrent
        process*, not by zero. The report says so; claiming otherwise would be
        exactly the kind of guarantee this file exists to avoid making.
        """
        if not self.journal or not self.exp:
            return
        self._absorb(self.journal.totals(self.exp))

    @property
    def unsettled(self) -> int:
        """Requests that may have been processed but whose usage never arrived."""
        return max(0, self.reserved_calls - self.settled_calls)

    @property
    def est(self) -> float:
        return self.est_in + self.est_out

    def price(self, pin: float, pout: float) -> float:
        """Worst-case dollars for one call: the estimate in, the ceiling out."""
        return (pin * self.price_in + pout * self.price_out) / 1e6

    def guard(self, info: dict) -> None:
        if self.stopped:
            raise llm.BudgetExceeded(self.stopped)
        self.refresh()          # what *every* process has reserved, not just me
        pin = est_tokens(info["system"]) + est_tokens(info["prompt"])
        pout = float(info["max_tokens"])
        usd = self.price(pin, pout)
        if self.calls + 1 > self.max_calls:
            self.stopped = (f"call limit reached: {self.calls}/{self.max_calls} "
                            f"used, the next request was refused")
            raise llm.BudgetExceeded(self.stopped)
        if self.est + pin + pout > self.max_tokens:
            self.stopped = (f"token limit reached: est. used {self.est:,.0f}"
                            f" (in {self.est_in:,.0f} + out {self.est_out:,.0f}), "
                            f"next call ~{pin + pout:,.0f}, cap "
                            f"{self.max_tokens:,}")
            raise llm.BudgetExceeded(self.stopped)
        if self.max_usd and self.est_usd + usd > self.max_usd:
            self.stopped = (f"money limit reached: est. spent ${self.est_usd:.4f}"
                            f" of ${self.max_usd:.4f}, the next call is worth up "
                            f"to ${usd:.4f} at ${self.price_in}/M in + "
                            f"${self.price_out}/M out")
            raise llm.BudgetExceeded(self.stopped)
        self.calls += 1
        self.est_in += pin
        self.est_out += pout
        self.est_usd += usd
        self.reserved_calls += 1
        if self.journal:
            # Reserve on disk BEFORE the request leaves: if this process is
            # killed during the call, the next run must still know it happened.
            # `usd` is written as a number rather than recomputed on resume,
            # because the price this call was authorised under is not
            # necessarily the price the next process would assume.
            self.journal.append({"ev": "reserve", "exp": self.exp, "calls": 1,
                                 "est_in": pin, "est_out": pout, "usd": usd})

    def charge(self, usage: dict | None) -> None:
        if not usage:
            return
        n = int(usage.get("calls") or 1)
        self.settled_calls += n
        self.actual_in += int(usage.get("input") or 0)
        self.actual_out += int(usage.get("output") or 0)
        self.cached += int(usage.get("cached") or 0)
        self.reasoning += int(usage.get("reasoning") or 0)
        for mid in (usage.get("served") or []):
            if mid not in self.served:
                self.served.append(mid)
        # The per-call rows travel with the settlement: a reconciliation against
        # a provider's request log needs the response id and the raw `usage`
        # object, and reconstructing those later from a total is impossible.
        ev = list(usage.get("evidence") or [])
        for row in ev:
            a = row.get("requested")
            if a and a not in self.asked:
                self.asked.append(a)
            s = row.get("served")
            if s and s not in self.served:
                self.served.append(s)
        if self.journal:
            self.journal.append({"ev": "settle", "exp": self.exp, "n": n,
                                 "in": int(usage.get("input") or 0),
                                 "out": int(usage.get("output") or 0),
                                 "cached": int(usage.get("cached") or 0),
                                 "reasoning": int(usage.get("reasoning") or 0),
                                 "served": list(usage.get("served") or []),
                                 "evidence": ev})


def est_tokens(s: str) -> float:
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return cjk + (len(s) - cjk) / 3.5


def usd(x: float) -> str:
    """Format an amount so a small one does not round to nothing.

    A probe costs fractions of a cent, and `$0.0000` reads as "free" rather than
    "less than a tenth of a cent" -- the same class of error as reporting an
    unmeasured ticket as a failure.
    """
    return f"${x:.6f}" if abs(x) < 0.01 else f"${x:.4f}"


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


def _worktree(run: Run, arm: str, ref: str) -> Path:
    """A worktree for one (arm, commit), reused in place if it is already there.

    Deliberately never removes and re-creates. `Run.checkout` runs
    `worktree remove --force` + `rmtree` on its path first, which is wrong for a
    probe in two ways: it destroys a live checkout on every resume, and two
    concurrent probes pointed at different models would delete each other's
    worktrees mid-run. The name is the arm plus the commit, so an existing
    directory is by construction the right checkout -- there is nothing to
    refresh.

    A directory that exists but is incomplete (a checkout killed halfway) gets a
    sibling name instead of being deleted, because deleting is the one thing this
    function will not do.
    """
    base = f"probe_{arm}_{ref[:8]}"
    for i in range(20):
        name = base if i == 0 else f"{base}_r{i}"
        wt = run.wt_root / name
        if (wt / "domains" / "cs" / "harness" / "__init__.py").exists():
            return wt
        if not wt.exists():
            return run.checkout(name, ref)
    raise RuntimeError(f"no usable worktree name for {arm}@{ref[:8]} under "
                       f"{run.wt_root}; {base}* exists but is not a checkout")


def arm_stats(domain, run: Run, job: str, ids: list[str], k: int) -> dict:
    recs, missing = [], []
    for tid in ids:
        got = 0
        for j in range(k):
            r = domain.load_trial(run.runs, job, tid, j)
            if r:
                recs.append(r)
                got += 1
        if got < k:
            missing.append(tid)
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
            "expected": len(ids) * k,
            "missing": missing,
            "S": sum(1 for r in recs if r.get("ok")) / n,
            "tool_ok": (ok_calls / calls) if calls else 0.0,
            "call_count": calls,
            "forbidden_rate": forbidden / n,
            "decisions": decided / n,
            "in": tin, "out": tout, "recs": recs}


def pilot_samples(journal, exp: str, model: str | None,
                  ids: list[str]) -> list[str]:
    """Tickets already measured against this model under a *different* experiment.

    The risk this exists for is not cheating, it is drift: you debug on one
    ticket, the probe works, and you quietly include that ticket in the formal
    ten. It is now a slightly different measurement -- you already looked at its
    failures and the harness is the thing you were looking at -- and nobody says
    so out loud. Naming it does not remove the bias; it makes the choice visible
    and lets the gain be reported with and without.
    """
    if journal is None or not model:
        return []
    seen = set()
    for rec in journal.starts(model):
        if rec.get("exp") == exp or rec.get("model") != model:
            continue
        seen.update(rec.get("ids") or [])
    return [t for t in ids if t in seen]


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
    ap.add_argument("--tickets", default=None,
                    help="comma-separated ticket ids, instead of a whole split. "
                         "Use this for the one-ticket smoke test")
    ap.add_argument("--k", type=int, default=1, help="trials per ticket")
    ap.add_argument("--max-calls", type=int, default=80,
                    help="hard cap on model calls, checked before each request")
    ap.add_argument("--max-tokens", type=int, default=300_000,
                    help="hard cap on the estimated input+output tokens of the "
                         "whole experiment, not one side of it")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output")
    ap.add_argument("--max-usd", type=float, default=0.0,
                    help="hard cap on the estimated dollars of the whole "
                         "experiment, checked before each request. Needs "
                         "--price-in/--price-out; it is a separate constraint "
                         "from --max-tokens, not a conversion of it")
    ap.add_argument("--billed-usd", type=float, default=None,
                    help="what the provider's usage page says this experiment "
                         "cost. Supplying it turns 'provider_billed_usd: "
                         "unknown' into a reconciliation and a difference")
    ap.add_argument("--dry-run", action="store_true",
                    help="scripted brain, zero spend; validates the pipeline")
    ap.add_argument("--confirm", action="store_true",
                    help="required for a real (paid) run")
    ap.add_argument("--spend-ledger", default=None,
                    help="where to record every request (default "
                         "runs/cs/probe_spend.jsonl; env RRSI_CS_SPEND_LEDGER)")
    ap.add_argument("--reset-spend", action="store_true",
                    help="ignore what this experiment already spent in an "
                         "earlier process. The caps then no longer bound the "
                         "whole experiment -- say why, out loud")
    args = ap.parse_args()

    if args.max_usd and not (args.price_in or args.price_out):
        print("refusing to start: --max-usd needs --price-in and/or --price-out. "
              "Without a price a dollar figure is a number with no unit, and a "
              "cap that cannot be evaluated is not a cap.")
        return 3
    if (args.price_in or args.price_out) and not args.max_usd:
        # The distinction that matters: a price turns the report into a costing,
        # not the run into a budget. Only --max-usd refuses a request.
        print("note: --price-* without --max-usd prices the run after the fact; "
              "it does not limit it. Add --max-usd to make the amount a "
              "constraint rather than a readout.")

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
    if args.tickets:
        if args.limit:
            sys.exit("--tickets and --limit are different ways to choose the "
                     "same thing; pass one")
        want = [t.strip() for t in args.tickets.split(",") if t.strip()]
        unknown = [t for t in want if t not in ids]
        if unknown:
            sys.exit(f"not in --set {args.set}: {', '.join(unknown)}\n"
                     f"available: {', '.join(ids)}")
        ids = want
    elif args.limit:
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
    print("search roles: none -- no proposer, analyst, critic or digester runs "
          "here; the only caller of the model is the frozen agent policy")
    print(f"pre-flight floor: ~{floor:,.0f} input tokens (scripted flow, "
          f"output not counted, so this is a lower bound)")
    print(f"limits: {args.max_calls} calls, {args.max_tokens:,} est. tokens"
          + (f", ${args.max_usd:.4f} est. at ${args.price_in}/M in + "
             f"${args.price_out}/M out" if args.max_usd else ""))
    if len(ids) < 5:
        print(f"sample: {len(ids)} ticket(s). This is a smoke test of the "
              f"plumbing -- it cannot estimate an effect, and any difference "
              f"between the arms on so few cases is not a result.")
    if floor * 3 > args.max_tokens:
        print(f"\nrefusing to start: the floor is within 3x of the token budget "
              f"({floor * 3:,.0f} > {args.max_tokens:,}). Raise --max-tokens or "
              f"lower --limit.")
        return 3
    model = None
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

    # Identity of the *experiment* (not of one arm or one ticket): the same two
    # harness commits, the same tickets, the same model, the same number of
    # trials. The spend journal is keyed by it, so resuming has less budget left
    # while a genuinely different experiment gets its own allowance. The commits
    # are in the digest for the same reason they are in `generalize.py`'s: a
    # forward-moved branch must not inherit yesterday's trial files, which would
    # report a measurement of code that no longer exists.
    exp = _digest([salt, arms[0][1], arms[1][1], args.set, args.k, len(ids)]
                  + sorted(ids))
    ledger_path = Path(args.spend_ledger or os.environ.get("RRSI_CS_SPEND_LEDGER")
                       or (RUNS / "cs" / "probe_spend.jsonl"))
    journal = None if args.dry_run else Journal(ledger_path)
    ledger = Ledger(args.max_calls, args.max_tokens, journal=journal, exp=exp,
                    reset=args.reset_spend, max_usd=args.max_usd,
                    price_in=args.price_in, price_out=args.price_out)
    if not args.dry_run:
        if args.reset_spend:
            print(f"\n! --reset-spend: ignoring {ledger.restored['calls']} calls "
                  f"already spent on this experiment. The cap now bounds this "
                  f"process, not the experiment: total spend will exceed "
                  f"{args.max_calls} calls if you do this twice.")
        if ledger.restored["calls"]:
            print(f"\nresuming experiment {exp}: an earlier process spent "
                  f"{ledger.restored['calls']} calls, est "
                  f"{ledger.restored['est']:,.0f} tokens "
                  + (f"/ ${ledger.restored['usd']:.4f} "
                     if args.max_usd else "")
                  + f"(provider: in {ledger.restored['in']:,} out "
                  f"{ledger.restored['out']:,}). The cap covers the whole "
                  f"experiment, so only "
                  f"{max(0, args.max_calls - ledger.calls)} calls remain.")
        if (ledger.calls >= args.max_calls or ledger.est >= args.max_tokens
                or (args.max_usd and ledger.est_usd >= args.max_usd)):
            print(f"\nrefusing to start: this experiment has already used its "
                  f"budget ({ledger.calls} calls, est {ledger.est:,.0f} tokens"
                  + (f", ${ledger.est_usd:.4f}" if args.max_usd else "")
                  + f"). Raise --max-calls / --max-tokens"
                  + (" / --max-usd" if args.max_usd else "")
                  + ", or pass --reset-spend to authorise more spending.")
            return 3
        # A header per experiment, so a later run can tell which tickets were
        # already measured against this model -- and therefore which ones are
        # pilot samples carried into a formal comparison.
        if not ledger.restored["calls"] or args.reset_spend:
            journal.append({"ev": "start", "exp": exp, "ids": list(ids),
                            "set": args.set, "k": args.k, "model": model,
                            "reset": bool(args.reset_spend)})
        llm.set_guard(ledger.guard)

    pilots = pilot_samples(journal, exp, model, ids)
    if pilots:
        print(f"\npilot sample(s): {', '.join(pilots)} were already measured "
              f"against {model} in an earlier experiment. Keeping them is a "
              f"choice, not a default: the gain below is reported both with and "
              f"without, and neither is 'the' result until you say which.")

    out, aborted, reused_n, in_flight = {}, None, 0, None
    try:
        for arm, ref in arms:
            # The job name carries the *measurement's* identity: which harness,
            # which tickets, how many trials, and which model. Without the model
            # in the digest a second paid run against a different backend would
            # find yesterday's trial files, report "reused", spend nothing and
            # hand back someone else's numbers.
            job = f"probe_{arm}_{exp}"
            wt = _worktree(run, arm, ref)
            print(f"\n[{arm}] {ref[:8]} -> {wt.relative_to(ROOT)}  job={job}")
            for tid in ids:
                reused = _trial_file(run, job, tid, 0).exists()
                # Remembered so an abort can say "this one was cut off in the
                # middle" instead of lumping it in with "never started". The two
                # are different facts about the run and only one of them is a
                # measurement gap the operator should re-measure.
                in_flight = (arm, tid)
                domain.run(wt, run.runs, job, [tid], args.k)
                rec = domain.load_trial(run.runs, job, tid, 0) or {}
                in_flight = None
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

    # Every arm is read back from the trial files, including the ones the loop
    # never got to. Deciding "which arms ran" from how far the loop progressed
    # would make a budget stop look like a missing arm instead of a partial one,
    # and the report is supposed to describe the files, not the control flow.
    for arm, _ in arms:
        if arm not in out:
            out[arm] = arm_stats(domain, run, f"probe_{arm}_{exp}", ids, args.k)

    print(f"\n{'arm':<8}{'S':>7}{'tool_ok':>9}{'forbid':>8}{'decide':>8}"
          f"{'in_tok':>9}{'out_tok':>9}{'trials':>10}")
    for arm, _ in arms:
        s = out.get(arm)
        if not s:
            print(f"{arm:<8}{'(no measurement)':>10}")
            continue
        cov = f"{s['n']}/{s['expected']}"
        if not s["n"]:
            # An arm with no measurements is not an arm that scored zero. Printing
            # 0.00 here would be the most expensive kind of misreport: it looks
            # like a result and it is an absence.
            print(f"{arm:<8}{'n/a':>7}{'-':>9}{'-':>8}{'-':>8}{'-':>9}{'-':>9}"
                  f"{cov:>10}")
            continue
        print(f"{arm:<8}{s['S']:>7.2f}{s['tool_ok']:>9.2f}"
              f"{s['forbidden_rate']:>8.2f}{s['decisions']:>8.2f}"
              f"{s['in']:>9,}{s['out']:>9,}{cov:>10}")

    for arm, _ in arms:
        s = out.get(arm)
        if not s or not s["recs"]:
            continue                      # nothing measured: no distribution to show
        hist = failure_hist(s["recs"])
        if not hist:
            continue
        print(f"\nfailure reasons [{arm}]:")
        for k, v in hist.items():
            print(f"  {v:>2}x  {k}")

    if len(out) == 2:
        a = {r["task_id"]: r for r in out["H_0"]["recs"]}
        b = {r["task_id"]: r for r in out["H_evo"]["recs"]}
        print("\npaired per ticket (same ticket, same state, both arms):")
        paired, unmeasured = [], []
        for tid in ids:
            x, y = a.get(tid), b.get(tid)
            tag = "  [pilot]" if tid in pilots else ""
            if x is None or y is None:
                # Not measured is not a failure. Saying "neither" here would turn
                # a budget stop into a wrong answer about the model.
                unmeasured.append(tid)
                print(f"  {tid:<28} not measured{tag}")
                continue
            paired.append((tid, x, y))
            mark = {(True, True): "both", (False, False): "neither",
                    (True, False): "H_0 only",
                    (False, True): "H_evo only"}[
                (bool(x.get("ok")), bool(y.get("ok")))]
            print(f"  {tid:<28} H_0={'ok' if x.get('ok') else '--'} "
                  f"H_evo={'ok' if y.get('ok') else '--'}  {mark}{tag}")

        if paired:
            s0 = sum(1 for _, x, _ in paired if x.get("ok")) / len(paired)
            s1 = sum(1 for _, _, y in paired if y.get("ok")) / len(paired)
            gain = s1 - s0
            tag = (f" (n={len(paired)} paired)" if unmeasured
                   else f" (n={len(paired)})")
            print(f"\npaired gain{tag}: {gain:+.2f}"
                  f"   H_0 {s0:.2f} -> H_evo {s1:.2f}")
            kept = [(t, x, y) for t, x, y in paired if t not in pilots]
            if pilots and kept and len(kept) < len(paired):
                k0 = sum(1 for _, x, _ in kept if x.get("ok")) / len(kept)
                k1 = sum(1 for _, _, y in kept if y.get("ok")) / len(kept)
                print(f"paired gain excluding {len(paired) - len(kept)} pilot "
                      f"sample(s) (n={len(kept)}): {k1 - k0:+.2f}"
                      f"   H_0 {k0:.2f} -> H_evo {k1:.2f}")
                print("  both numbers are honest and they answer different "
                      "questions: one is 'this harness on these tickets', the "
                      "other is 'this harness on tickets whose failures were not "
                      "already inspected'. Pick one and say which.")
            if unmeasured:
                print(f"  ! {len(unmeasured)} of {len(ids)} tickets were not "
                      f"measured in both arms, so this is a partial comparison "
                      f"and must not be reported as the probe's result")
            if abs(gain) < 1e-9:
                print("  a tie does not by itself mean the scaffold is useless: "
                      "check whether the model already solved everything, or "
                      "whether the failures moved (more decisions, fewer "
                      "forbidden actions) without changing the outcome.")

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
        print(f"\nbudget scope: experiment {exp}, cap {args.max_calls} calls / "
              f"{args.max_tokens:,} est. tokens"
              + (f" / ${args.max_usd:.4f}" if args.max_usd else ""))
        print(f"  spent by this experiment: {ledger.calls} calls, est "
              f"{ledger.est:,.0f} (in {ledger.est_in:,.0f} + out "
              f"{ledger.est_out:,.0f})"
              + (f", ${ledger.est_usd:.4f}" if args.max_usd else ""))
        if ledger.restored["calls"]:
            print(f"    of which before this process: {ledger.restored['calls']} "
                  f"calls, est {ledger.restored['est']:,.0f} "
                  f"(from {ledger_path})")
        all_time = journal.totals() if journal else {}
        if all_time:
            print(f"  journal total, all experiments: {all_time['calls']:,} calls"
                  f" (in {all_time['in']:,} out {all_time['out']:,})"
                  + (f", {all_time['bad']} unreadable line(s): {all_time['torn']} "
                     f"at the tail (charged), {all_time['bad'] - all_time['torn']} "
                     f"elsewhere (not charged)"
                     if all_time.get("bad") else ""))

        print(f"\nbill across measured trials: in {billed_in:,} out {billed_out:,}"
              + (f"  [{reused_n} trial(s) reused from an earlier run]"
                 if reused_n else ""))
        if orphan_in or orphan_out:
            print(f"  plus an interrupted trial: in {orphan_in:,} out "
                  f"{orphan_out:,}  (nothing was written for it)")
        if ledger.unsettled:
            # A reserve whose usage never came back: the provider may have run it
            # (a client-side timeout is not a server-side cancellation). It is
            # not a confirmed bill and it is not free, so it is reported as a
            # third quantity instead of being folded into either.
            print(f"  {ledger.unsettled} reservation(s) with no usage returned: "
                  f"charged est {ledger.unsettled * args.max_tokens:,} tokens at "
                  f"most (worst case), usage unknown")
            print("    these may have been processed server-side even though the "
                  "client saw a timeout; check the provider's request log before "
                  "trusting any per-ticket average")
        if ledger.torn:
            print(f"  {ledger.torn} unreadable line(s) at the END of the spend "
                  f"journal: counted as reservation(s) of unknown size. The call "
                  f"cap tightens by one each; their tokens cannot be recovered, "
                  f"so the token total is a floor rather than a fit. A crash "
                  f"during a write is the usual cause.")

        # The provider's number, not ours. Two things it can tell us that the
        # guard cannot: whether the input estimator is optimistic (which would
        # make the token cap looser than it looks) and whether anything is being
        # billed outside prompt/completion (cache reads, reasoning tokens).
        if ledger.actual_in or ledger.actual_out:
            ratio = (ledger.actual_in / ledger.est_in) if ledger.est_in else 0.0
            print(f"\nbilling caliber (provider-reported usage, {ledger.calls} "
                  f"calls):")
            print(f"  input : est {ledger.est_in:,.0f} -> charged "
                  f"{ledger.actual_in:,}  ({ratio:.2f}x the estimate)" if ledger.est_in
                  else f"  input : charged {ledger.actual_in:,}")
            print(f"  output: ceiling {ledger.est_out:,.0f} -> charged "
                  f"{ledger.actual_out:,}  (the cap charges max_tokens per call)")
            if ratio > 1.05:
                print(f"  ! the input estimate UNDERCOUNTS by "
                      f"{(ratio - 1) * 100:.0f}%: the token cap is looser than "
                      f"it appears. The call cap is unaffected.")
            if ledger.cached:
                print(f"  cache : {ledger.cached:,} input tokens were cache "
                      f"hits; the provider may bill them at a discount, so the "
                      f"real cost can be lower than the estimate")
            if ledger.reasoning:
                print(f"  reason: {ledger.reasoning:,} reasoning tokens were "
                      f"reported separately; several providers bill those at the "
                      f"output rate on top of `completion_tokens`")
            print("  this is the endpoint's claim, not an invoice: reconcile it "
                  "against the provider's own usage page after the run")

        # What answered, as distinct from what was asked for. Only the reply can
        # say: a compatible endpoint serves aliases, pins versions, or routes by
        # load, and a price quoted for a different model is a wrong number that
        # looks right. Read from the response body, so it needs no dashboard.
        asked = model or "(dry run)"
        if ledger.served:
            print(f"\nserved model: {', '.join(ledger.served)}  "
                  f"(requested {', '.join(ledger.asked) or asked})")
            if model and any(m != model for m in ledger.served):
                print("  ! the endpoint did not serve the id that was requested. "
                      "Prices, context window and even tokenisation can differ "
                      "per served model, so check the provider's dashboard for "
                      "this exact id before trusting any cost figure here.")
            print("  this is what the endpoint says about its own id. It is not "
                  "proof of the deployment behind it, its price, or the bill: "
                  "those are only settled by the provider's usage page.")
        elif not args.dry_run:
            if ledger.calls:
                print(f"\nserved model: the reply carried no `model` field, so "
                      f"'which model answered' is an assumption ({asked}), not an "
                      f"observation")
            else:
                print(f"\nserved model: nothing was requested in this process "
                      f"(every trial was reused) and no earlier trial recorded "
                      f"one; {asked} is an assumption")

        # Three different claims about money, kept apart because they are
        # computed from different inputs and only one of them is the provider's
        # own number. Without prices there is nothing to price, but the third
        # line still matters: unknown is a legitimate value and a fabricated one
        # is not.
        settled_est = ((billed_in + orphan_in) * args.price_in
                       + (billed_out + orphan_out) * args.price_out) / 1e6
        if args.price_in or args.price_out or args.billed_usd:
            print(f"\nmoney, three different claims"
                  + (f" (at ${args.price_in}/M in, ${args.price_out}/M out)"
                     if args.price_in or args.price_out else ""))
            print(f"  reserved_usd        {usd(ledger.est_usd):<12} what the "
                  f"guard authorised against: est. input + full max_tokens per "
                  f"call. This is the cap's unit, not a forecast")
            print(f"  settled_estimated   {usd(settled_est):<12} provider token "
                  f"counts x the configured prices, before any cache discount")
            if args.billed_usd:
                print(f"  provider_billed_usd {usd(args.billed_usd):<12} as read "
                      f"off the provider's page (supplied by --billed-usd)")
                print(f"  difference: {usd(args.billed_usd - settled_est)} -- a "
                      f"gap here is information: wrong price, a cache discount "
                      f"not modelled, or reasoning tokens billed separately")
            else:
                print(f"  provider_billed_usd unknown      NOT RECONCILED. Read "
                      f"it off the provider's usage page and pass --billed-usd; "
                      f"until then no cost figure here is the invoice")
            if ledger.reasoning:
                # Whether a reasoning token is already inside `completion_tokens`
                # is a provider-specific fact this run cannot observe. Rather
                # than pick the flattering reading, price both: the gap is the
                # size of the error a wrong assumption would buy.
                alt = settled_est + ledger.reasoning * args.price_out / 1e6
                print(f"  reasoning tokens ({ledger.reasoning:,}) are priced "
                      f"inside completion_tokens above; if the provider bills "
                      f"them on top, add {usd(alt - settled_est)} "
                      f"({usd(alt)} total). Until the page says which, the "
                      f"higher figure is the safe one.")
            if ledger.cached:
                print(f"  cache: {ledger.cached:,} input tokens were reported as "
                      f"cache hits and are NOT deducted here -- the discount "
                      f"rate is the provider's claim, not this file's.")
    if aborted:
        print(f"\nABORTED: {aborted}")
        if in_flight:
            print(f"interrupted mid-episode: {in_flight[0]} / {in_flight[1]} "
                  f"-- no trial file was written, so it is neither a pass nor a "
                  f"fail, it is a measurement that does not exist")
        # Read the trial files rather than the in-memory summary: on an abort the
        # arm that was cut off never reached arm_stats(), and listing "all ten
        # missing" for it would understate what was actually measured.
        remaining = {}
        for arm, _ in arms:
            job = f"probe_{arm}_{exp}"
            remaining[arm] = [tid for tid in ids
                              if not all(_trial_file(run, job, tid, j).exists()
                                         for j in range(args.k))]
        if any(remaining.values()):
            print("\nnot measured (not failures -- do not count them as a 0):")
            for arm, _ in arms:
                if remaining[arm]:
                    print(f"  {arm:<7}{len(remaining[arm])}/{len(ids)} ticket(s): "
                          f"{', '.join(remaining[arm])}")
                else:
                    print(f"  {arm:<7}complete")
        print("\nresume: re-run the same command. Measured trials are reused, "
              "only the missing tickets are sent, and the spend journal "
              f"({ledger_path.name}) carries the used budget forward so the caps "
              "still bound the whole experiment rather than this process.")
        print("no request was retried, and no trial was filled in.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
