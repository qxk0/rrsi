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
"""Write the probe's result as a file, from the files -- not from a transcript.

    python3 domains/cs/report.py
    python3 domains/cs/report.py --exp 9eae5b --price-in 0.28 --price-out 0.42

`probe.py` prints its report once, to a terminal. That is fine for watching a run
and useless for a deliverable: a copied table loses which experiment it came
from, which tickets were not measured, and whether the numbers were a model's or
a stand-in's. This script re-derives all of it from `runs/cs/jobs/` and the spend
journal, and writes markdown whose every row can be traced back to a file.

Three rules it will not break:

* **Read-only.** It never writes to the journal. A reporter that "repairs" the
  ledger would be a reporter that can hide the thing worth reporting; sealing a
  torn tail is `probe.py`'s job, under the lock.
* **Unmeasured is not zero.** A ticket with no trial file is listed as
  `not measured`, never folded into a rate.
* **`unknown` is a value.** If no settlement carried a `served` field, the served
  model is unknown -- not the configured id, which is a request, not an answer.
  Same for the invoice: without `--billed-usd` there is no bill to report.

It also prints the address that answered. A local stub returns a `model` field
like any provider, so a rehearsal can otherwise pass for a measurement; the
hostname is the one fact in the record that separates them.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from probe import Journal, _is_loopback                         # noqa: E402

JOBS = ROOT / "runs" / "cs" / "jobs"


# ------------------------------------------------------------------ reading --
def _records(journal_path: Path) -> list[dict]:
    j = Journal(journal_path)
    out = []
    for rec, bad in j._records():                 # same reader the ledger uses
        if bad or not rec:
            continue
        out.append(rec)
    return out


def experiments(recs: list[dict]) -> list[dict]:
    """Every `start` record, newest last, with its settle count."""
    starts = [r for r in recs if r.get("ev") == "start" and r.get("exp")]
    for s in starts:
        s["_settles"] = sum(1 for r in recs
                            if r.get("ev") == "settle" and r.get("exp") == s["exp"])
    return starts


def pick(recs: list[dict], exp: str | None) -> dict:
    starts = experiments(recs)
    if exp:
        for s in starts:
            if s["exp"] == exp:
                return s
        raise SystemExit(f"no experiment {exp!r} in the journal. Known: "
                         + ", ".join(s["exp"] for s in starts))
    if not starts:
        raise SystemExit("the journal has no `start` record, so there is no "
                         "experiment to report")
    with_trials = [s for s in starts if s["_settles"]] or starts
    return with_trials[-1]


def trial(jobs: Path, job: str, tid: str, j: int) -> dict | None:
    p = jobs / job / tid / f"t{j}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None                       # a half-written trial is not a trial


def money(jp: Path, exp: str, price_in: float, price_out: float,
          price_cached: float | None = None) -> dict:
    """The four claims, computed here so the reporter does not need the guard."""
    snap = Journal(jp).snapshot(exp)
    t = snap["totals"]
    repriced = 0.0
    if t.get("unpriced"):
        repriced = (float(t.get("unpriced_in") or 0) * price_in
                    + float(t.get("unpriced_out") or 0) * price_out) / 1e6
    # A reservation with no settlement is not confirmed usage, however the run
    # ended: the request was authorised, it may well have been served, and its
    # usage is unknown. `settled_calls` is therefore the only honest numerator
    # for `confirmed` -- a seal or a timeout marker has no settle of its own, so
    # subtracting `uncertain` from it would count those twice.
    unknown = max(0, t["reserved_calls"] - t["settled_calls"])
    unsettled = max(0, unknown - t["uncertain"])
    return {
        "state": snap["state"], "problems": snap["problems"],
        "calls": t["calls"], "uncertain": unknown,
        "torn": t["torn"], "unsettled": unsettled,
        "confirmed": t["settled_calls"],
        "in": t["in"], "out": t["out"], "cached": t["cached"],
        "reasoning": t["reasoning"],
        "unpriced": t.get("unpriced", 0), "repriced": repriced,
        "reserved_usd": float(t["usd"]) + repriced,
        "settled_usd": (t["in"] * price_in + t["out"] * price_out) / 1e6,
        # The same counters with cached input priced at the provider's cached
        # rate. Skipped unless that rate was supplied: assuming the discount is
        # as wrong in one direction as ignoring it is in the other, and the two
        # together bracket the invoice instead of guessing it.
        "settled_cache_usd": (
            ((t["in"] - t["cached"]) * price_in + t["cached"] * price_cached
             + t["out"] * price_out) / 1e6
            if price_cached is not None else None),
        "bad": t["bad"], "legacy": t["legacy"],
        "reserved_calls": t["reserved_calls"], "settled_calls": t["settled_calls"],
    }


# ------------------------------------------------------------------ writing --
def usd(x: float) -> str:
    return f"${x:.6f}" if abs(x) < 0.01 else f"${x:.4f}"


def _short(url: str) -> str:
    p = urllib.parse.urlsplit(url)
    return (p.hostname or url) + (f":{p.port}" if p.port else "")


def build(exp_rec: dict, jp: Path, args) -> tuple[str, dict]:
    exp = exp_rec["exp"]
    ids = list(exp_rec.get("ids") or [])
    k = int(exp_rec.get("k") or 1)
    arms = ["H_0", "H_evo"]
    rows, unmeasured, brains = [], [], set()
    for tid in ids:
        cell = {}
        for arm in arms:
            # Every trial of this ticket, not just t0. With k>1 the later
            # trials are real measurements whose calls the journal settled, so a
            # table built from t0 alone would under-report both the success rate
            # and the cost -- and would attribute the difference to a phantom
            # aborted run.
            recs = [trial(args.jobs, f"probe_{arm}_{exp}", tid, j)
                    for j in range(k)]
            cell[arm] = recs
            for rec in recs:
                if rec and rec.get("policy"):
                    brains.add(rec["policy"])
        if any(r is None for a in arms for r in cell[a]):
            unmeasured.append(tid)
        rows.append((tid, cell))

    m = money(jp, exp, args.price_in, args.price_out,
              args.price_cached)
    asked, served = Journal(jp).models(exp)
    eps = Journal(jp).endpoints(exp)
    local = [u for u in eps if _is_loopback(u)]

    def pt(recs):
        c = i = o = 0
        for rec in recs:
            t = (rec or {}).get("policy_tokens") or {}
            c += int(t.get("calls") or 0)
            i += int(t.get("input") or 0)
            o += int(t.get("output") or 0)
        return (c, i, o)

    def solved(recs) -> bool:
        return bool(recs) and all(r and r.get("ok") for r in recs)

    def cost(rec):
        _c, i, o = pt(rec)
        return (i * args.price_in + o * args.price_out) / 1e6

    measured = [(t, c) for t, c in rows if all(c[a] for a in arms)]
    n = len(measured) or 1
    s0 = sum(1 for _, c in measured if solved(c["H_0"])) / n
    s1 = sum(1 for _, c in measured if solved(c["H_evo"])) / n
    both = sum(1 for _, c in measured
               if solved(c["H_0"]) and solved(c["H_evo"]))

    pilot = [t for t, _ in measured if args.pilot and t in args.pilot]
    kept = [(t, c) for t, c in measured if t not in pilot] if pilot else []

    brain = ",".join(sorted(brains)) or "unknown"
    L: list[str] = []
    A = L.append

    A(f"# Probe result — experiment `{exp}`")
    A("")
    A("Generated by `domains/cs/report.py` from `runs/cs/jobs/` and the spend "
      "journal. Every number below is read from those files; nothing is "
      "remembered from a terminal.")
    A("")
    if "scripted" in brains:
        A("> **This run used the scripted brain, not a model.** `H_0 → H_evo` "
          "here measures the scaffold against a deterministic stand-in. It is a "
          "test of the plumbing and must not be reported as a model result.")
        A("")
    if local:
        # Two very different runs share this address range: a stub that answers
        # with a canned `model` field, and a real model served locally (Ollama,
        # vLLM, LM Studio). The record cannot tell them apart -- both say
        # "model: something" and neither has a provider bill -- so the warning
        # has to state what is certain (no provider, no invoice) and leave the
        # rest to whoever started the process.
        A(f"> **This run talked to a local address "
          f"(`{', '.join(map(_short, local))}`), so no provider answered and "
          "there is no bill.** A stub returns a `model` field exactly like a "
          "provider, so the served id above does not by itself prove a model "
          "was involved. If you started a real model there (`ollama`, `vllm`, "
          "`llama.cpp`), these are that model's answers but still not a bill; "
          "if you did not, nothing here is a model result. Either way, do not "
          "quote this beside a provider's numbers as if the two cost the same.")
        A("")
    A("| | |")
    A("|---|---|")
    A(f"| tickets | {len(ids)} |")
    A(f"| trials per ticket (k) | {k} |")
    A(f"| taskset | {exp_rec.get('set')} |")
    A(f"| brain (`policy` on each trial) | {brain} |")
    A(f"| requested model | `{exp_rec.get('model')}` |")
    A(f"| served model | "
      + (f"`{', '.join(served)}`" if served else
         "**unknown** — no settlement carried a `served` field")
      + " |")
    A("| endpoint | "
      + (", ".join(f"`{_short(u)}`" for u in eps) if eps else
         "**unknown** — no settlement carried an `endpoint` field, so this run "
         "cannot say whether a provider or a local stub answered")
      + " |")
    A(f"| measured in both arms | {len(measured)}/{len(ids)} |")
    A("")

    A("## Paired result")
    A("")
    A("| ticket | H_0 | H_evo | outcome | H_0 calls | H_0 in/out | H_evo calls "
      "| H_evo in/out |")
    A("|---|---|---|---|---|---|---|---|")
    for tid, c in rows:
        x, y = c["H_0"], c["H_evo"]
        if any(r is None for r in x + y):
            A(f"| `{tid}` | — | — | **not measured** | — | — | — | — |")
            continue

        def cell_label(recs) -> str:
            # k=1 reads "ok"/"fail". k>1 reads "2/2", because "ok" for a ticket
            # that passed once and failed once would be a claim about a trial
            # that did not pass.
            good = sum(1 for r in recs if r.get("ok"))
            return ("ok" if good == len(recs) else "fail") if len(recs) == 1 \
                else f"{good}/{len(recs)}"

        mark = {(True, True): "both", (False, False): "neither",
                (True, False): "H_0 only", (False, True): "H_evo only"}[
            (solved(x), solved(y))]
        c0, i0, o0 = pt(x)
        c1, i1, o1 = pt(y)
        A(f"| `{tid}` | {cell_label(x)} | {cell_label(y)} | {mark} | {c0} | "
          f"{i0:,}/{o0:,} | {c1} | {i1:,}/{o1:,} |")
    A("")
    if measured:
        A(f"**paired success**: {both}/{len(measured)} tickets solved by both "
          f"arms; {s0:.2f} → {s1:.2f}, gain **{s1 - s0:+.2f}** (n={len(measured)})")
        A("")
    else:
        A("**no ticket has trials in both arms**, so there is no paired result. "
          "This is a coverage failure, not a score of zero.")
        A("")
    if kept:
        k0 = sum(1 for _, c in kept if solved(c["H_0"])) / len(kept)
        k1 = sum(1 for _, c in kept if solved(c["H_evo"])) / len(kept)
        A(f"excluding {len(pilot)} pilot sample(s) ({', '.join(pilot)}), "
          f"n={len(kept)}: {k0:.2f} → {k1:.2f}, gain **{k1 - k0:+.2f}**")
        A("")
        A("Both numbers answer different questions: one is *this harness on these "
          "tickets*, the other is *this harness on tickets whose failures had not "
          "already been inspected*. State which one you are quoting.")
        A("")
    if unmeasured:
        A(f"**not measured ({len(unmeasured)}):** "
          + ", ".join(f"`{t}`" for t in unmeasured))
        A("")
        A("These are absences, not failures. Counting them as 0 would turn a "
          "budget stop into a claim about the model.")
        A("")

    A("## Failure reasons")
    A("")
    for arm in arms:
        hist: dict[str, int] = {}
        for _t, c in measured:
            for r in c[arm]:
                if r.get("ok"):
                    continue
                for part in (r.get("reason") or "unknown").split(";"):
                    part = part.strip()
                    if part:
                        hist[part] = hist.get(part, 0) + 1
        if not hist:
            A(f"*{arm}:* none")
        else:
            A(f"*{arm}:*")
            for why, cnt in sorted(hist.items(), key=lambda kv: -kv[1]):
                A(f"- {cnt}x {why}")
        A("")

    A("## Requests and cost, per ticket")
    A("")
    if args.price_in or args.price_out:
        A(f"At ${args.price_in}/M in, ${args.price_out}/M out. **These are an "
          f"estimate** — that trial's reported usage times the prices above, "
          f"before any cache discount. They are not the invoice.")
        A("")
        A("| ticket | H_0 $ | H_evo $ | Δ |")
        A("|---|---|---|---|")
        for tid, c in measured:
            d0, d1 = cost(c["H_0"]), cost(c["H_evo"])
            A(f"| `{tid}` | {usd(d0)} | {usd(d1)} | {usd(d1 - d0)} |")
        total = sum(cost(c["H_0"]) + cost(c["H_evo"]) for _, c in measured)
        A(f"| **total** | | | **{usd(total)}** |")
        A("")
    else:
        A("No `--price-in/--price-out` given, so per-ticket money is left out "
          "rather than assumed. Requests and tokens are above.")
        A("")

    A("## Money: four different claims")
    A("")
    A("| claim | value | basis |")
    A("|---|---|---|")
    A(f"| confirmed | {m['confirmed']} call(s), in {m['in']:,} out {m['out']:,} | "
      f"the endpoint reported usage and a trial recorded it |")
    A(f"| uncertain | {m['uncertain']} call(s) | reserved, no usage ever came "
      f"back; charged to the cap at the worst case, **not** counted as usage"
      + (f". {m['unsettled']} of them were authorised and never settled -- the "
         f"request may have been served" if m["unsettled"] else "")
      + " |")
    A(f"| `reserved_usd` | {usd(m['reserved_usd'])} | what the guard authorised "
      f"against: est. input + full max_tokens per call. The cap's unit |")
    A(f"| `settled_estimated` | {usd(m['settled_usd'])} | provider counters × the "
      f"configured prices, before any cache discount |")
    if args.price_cached is not None and m["cached"]:
        A(f"| `settled_with_cache` | {usd(m['settled_cache_usd'])} | the same "
          f"counters, with {m['cached']:,} cached input tokens at "
          f"${args.price_cached}/M instead of ${args.price_in}/M. A lower "
          f"bound, not a discount this file granted itself |")
    A(f"| `provider_billed_usd` | "
      + (f"{usd(args.billed_usd)}" if args.billed_usd else "**unknown**")
      + " | " + ("supplied with `--billed-usd`" if args.billed_usd else
                 "read it off the provider's usage page; nothing here is the "
                 "invoice")
      + (f": {args.billed_note}" if args.billed_note else "")
      + " |")
    A("")
    if args.price_cached is not None and args.billed_usd and m["cached"]:
        lo, hi = m["settled_cache_usd"], m["settled_usd"]
        inside = lo <= args.billed_usd <= hi
        A(f"The bill sits "
          + ("**inside** the bracket" if inside else "**outside** the bracket")
          + f" [{usd(lo)}, {usd(hi)}]. "
          + ("That is the reconciliation this file can offer: the cache "
             "discount is real, its size is pinned between two arithmetic "
             "bounds, and the invoice landed between them."
             if inside else
             "A bill below the lower bound means a cheaper or different route "
             "than these prices describe; above the upper bound means usage "
             "outside this experiment, or a price that is not the one used "
             "here. Either way the price model is wrong, not the counters."))
        A("")
    if args.billed_usd and not (args.price_cached is not None and m["cached"]):
        A(f"Difference against `settled_estimated`: "
          f"{usd(args.billed_usd - m['settled_usd'])}. A gap here is "
          f"information -- wrong price, a cache discount not modelled, or usage "
          f"outside this experiment -- and it is only meaningful if the bill "
          f"covers the same requests.")
        A("")
    if m["reasoning"]:
        A(f"Reasoning tokens reported: {m['reasoning']:,}. Whether they are "
          f"already inside `completion_tokens` is a provider fact this run "
          f"cannot observe, so `settled_estimated` prices them inside; if the "
          f"page says otherwise, add {usd(m['reasoning'] * args.price_out / 1e6)}.")
        A("")
    if m["cached"]:
        if args.price_cached is not None:
            A(f"Cache hits: {m['cached']:,} input tokens. Two estimates are "
              f"printed because the discount is the provider's rule, not this "
              f"file's: `settled_estimated` bills them at the miss rate, "
              f"`settled_with_cache` at ${args.price_cached}/M. The invoice "
              f"decides which is right, and it should land between them.")
        else:
            A(f"Cache hits reported: {m['cached']:,} input tokens. Not deducted "
              f"above — the discount rate is the provider's rule, not this "
              f"file's. Pass `--price-cached` to bracket the invoice instead of "
              f"guessing one side of it.")
        A("")
    if m["unpriced"]:
        A(f"{m['unpriced']} reservation(s) carried no rate (they predate the "
          f"money field) and are priced at today's rate inside "
          f"`reserved_usd`: {usd(m['repriced'])}. That is a floor, not history.")
        A("")

    A("## Limits of this report")
    A("")
    A(f"- Spend journal state: `{m['state']}`"
      + (f" — {'; '.join(m['problems'][:2])}" if m["problems"] else
         ", no problems recorded") + ".")
    A(f"- {m['bad']} unreadable journal line(s), {m['legacy']} record(s) written "
      f"before the hash chain existed." if (m["bad"] or m["legacy"]) else
      f"- No unreadable or pre-chain records in the journal.")
    A("- `S` is one number per arm over the tickets measured **in both arms**; "
      "it is not a confidence interval, and with this sample size a difference "
      "of one ticket moves it by 0.1.")
    A("- The input-token estimator behind the token cap is a heuristic; the "
      "report's `reserved_usd` inherits its error.")
    trial_calls = sum(pt(c[a])[0] for _t, c in rows for a in arms)
    excess = m["settled_calls"] - trial_calls
    if excess > 0:
        A(f"- The journal settles {m['settled_calls']} call(s) for this "
          f"experiment, but the trial files on disk account for {trial_calls}. "
          f"The difference ({excess}) was spent by an attempt whose trials are "
          f"not part of this table — typically a run that aborted on a wrong "
          f"budget or protocol. That money is real and it is in none of the rows "
          f"above, so the per-ticket costs sum to less than `settled_estimated`.")
    A("- The served model is the endpoint's claim about its own id, not proof of "
      "the deployment, its price, or the bill.")
    A("- " + ("The endpoint is on this machine: no provider answered and there "
              "is no invoice, whatever the served id says. See the warning "
              "above." if local else
              "The endpoint is the address that answered, not a guarantee about "
              "who billed: a gateway can forward anywhere."))
    A("")
    stats = {"exp": exp, "measured": len(measured), "ids": len(ids),
             "s0": s0, "s1": s1, "both": both, "unmeasured": unmeasured,
             "brain": brain, "money": m}
    return "\n".join(L), stats


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spend-ledger", default=None,
                    help="default runs/cs/probe_spend.jsonl")
    ap.add_argument("--exp", default=None,
                    help="experiment digest; default = the newest one with trials")
    ap.add_argument("--price-in", type=float, default=0.0)
    ap.add_argument("--price-out", type=float, default=0.0)
    ap.add_argument("--price-cached", type=float, default=None,
                    help="USD per 1M *cached* input tokens, from the provider's "
                         "rate card. Supplying it adds a lower-bound estimate so "
                         "the invoice can be bracketed rather than guessed")
    ap.add_argument("--billed-note", default=None,
                    help="free text recorded beside the bill, e.g. the original "
                         "currency and the rate used to convert it")
    ap.add_argument("--billed-usd", type=float, default=None,
                    help="what the provider's usage page says. Omit and the "
                         "report keeps saying `unknown`, which is the truth")
    ap.add_argument("--pilot", default=None,
                    help="comma-separated tickets already measured before this "
                         "experiment; their gain is also reported without them")
    ap.add_argument("--jobs", default=None,
                    help="trial-file root; default runs/cs/jobs. Overridable so a "
                         "report can be built from a copied artifact set")
    ap.add_argument("--out", default=None,
                    help="default runs/cs/report_<exp>.md")
    args = ap.parse_args()
    args.jobs = Path(args.jobs or JOBS)
    args.pilot = [t.strip() for t in (args.pilot or "").split(",") if t.strip()]

    jp = Path(args.spend_ledger or (ROOT / "runs" / "cs" / "probe_spend.jsonl"))
    if not jp.exists():
        raise SystemExit(f"no spend journal at {jp}")
    recs = _records(jp)
    exp_rec = pick(recs, args.exp)
    md, stats = build(exp_rec, jp, args)

    out = Path(args.out or (ROOT / "runs" / "cs" / f"report_{stats['exp']}.md"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"\nwritten: {out}")
    print(f"experiment {stats['exp']}: {stats['measured']}/{stats['ids']} "
          f"tickets in both arms, {stats['brain']} brain, "
          f"H_0 {stats['s0']:.2f} -> H_evo {stats['s1']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
