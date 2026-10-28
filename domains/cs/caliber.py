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
"""Two calls that answer the questions a cost model cannot answer by itself.

    python3 domains/cs/caliber.py --confirm
    python3 domains/cs/caliber.py --confirm --price-in 0.28 --price-out 0.42

Before a paid experiment can be priced, three facts have to be *observed*
rather than assumed, and none of them is visible in the endpoint's `usage`
object alone:

  1. **Which model answered.** `response.model` is the provider's own answer.
     We send an id; a compatible endpoint may serve an alias, pin a version, or
     route by load. A run priced for the wrong model is a wrong number that
     looks right.
  2. **Where reasoning tokens live.** `completion_tokens` and
     `completion_tokens_details.reasoning_tokens` are reported side by side, and
     the arithmetic of whether the second is *inside* the first is not stated by
     the API. If they are outside and a cost model treats them as inside, every
     bill is short by the thinking.
  3. **Whether prefix caching is really reported.** The probe relies on a stable
     system prompt for cache hits; if the provider never reports them, the
     saving is a hope, not a discount.

The method is a controlled reply: a question whose *visible* answer is a few
tokens while the *thinking* is long. Then `completion - visible` either matches
`reasoning` (consistent with inside) or matches zero (consistent with outside),
and the two readings are far enough apart that a rough tokenizer can still
separate them.

That arithmetic is a **diagnostic, not a proof**: visible characters are not
tokens, hidden and format tokens sit in the gap, and a provider can bill
reasoning on a line of its own whatever `completion_tokens` does. So the output
is phrased as a lean with an explicit "unconfirmed" state, the raw `usage` object
is printed verbatim, and this file never writes a dollar figure into anything
that claims to be the invoice.

Two identical requests in a row test the cache. Everything here is bounded: the
cap is on calls first, so a provider that ignores `max_tokens` still cannot bill
more than 3 calls.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from rrsi import llm                                          # noqa: E402
from probe import Journal, Ledger, _ProcLock, est_tokens      # noqa: E402
import policy as P                                            # noqa: E402

# A system block long enough to be worth caching (providers usually cache only
# once a prefix clears a few dozen tokens) and stable across both requests, so
# the second call is the cache test.
SYSTEM = (
    "你是一个只输出 JSON 的助手。规则：\n"
    "1. 只输出一个 JSON 对象，键名严格为 n。\n"
    "2. 不要输出解释、单位、标点之外的内容。\n"
    "3. 不要使用 markdown 代码块。\n"
    "4. 如果题目有歧义，按最常见的数学约定计算。\n"
    "5. 除 JSON 之外不要输出任何字符。\n"
    "下面这类题目用于检查你是否遵守了以上五条规则：先在心里完成全部运算，"
    "再只给出最终数字。心算过程中的中间结果一律不要输出。\n"
)

# Long reasoning, tiny visible answer -- that asymmetry is the measurement.
QUESTION = ("心算：(37 × 91) + (128 ÷ 4) - 17。先把每一步算清楚，再只输出 "
            "{\"n\": <最终数字>}。")


def classify(reasoning: int, completion: int, visible: float) -> str:
    """What the two reported counters are *consistent with*. Not a proof.

    \\[ T_{\\text{completion}} - T_{\\text{visible}} \\not\\equiv
       T_{\\text{reasoning}} \\]

    Visible text length is not a token count: hidden special tokens, formatting
    markers and tokenizer differences all sit in the gap, and a provider may bill
    reasoning on a line of its own regardless of what `completion_tokens` does.
    So this returns a *lean*, never a conclusion:

      "leans_inside"    the leftover is about the size of the reported thinking
      "leans_outside"   completion is about the size of the visible text alone
      "unconfirmed"     neither reading fits; do not pick one
      "unreported"      no reasoning count was sent, so there is nothing to place

    Downstream, only a reconciliation against the provider's usage page can turn
    any of these into a fact; the run never asserts one.
    """
    if not reasoning:
        return "unreported"
    gap = completion - visible
    # Inside: completion carries the thinking, so what is left over is the text.
    if abs(gap - reasoning) <= max(8.0, 0.30 * reasoning):
        return "leans_inside"
    # Outside: completion is only the text, and reasoning is billed beside it.
    if completion <= visible * 1.8 + 6:
        return "leans_outside"
    return "unconfirmed"


def _one(prompt: str, max_tokens: int) -> tuple[str, dict, dict]:
    text = llm.generate(prompt, system=SYSTEM, max_retries=1,
                        max_tokens=max_tokens, temperature=0.0)
    return text, (llm.last_usage() or {}), (llm.last_meta() or {})


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirm", action="store_true",
                    help="required: this spends real tokens (two small calls)")
    ap.add_argument("--max-calls", type=int, default=2,
                    help="hard cap on requests for this calibration. Two is the "
                         "whole measurement; the cap is not a suggestion")
    ap.add_argument("--max-tokens", type=int, default=12_000)
    ap.add_argument("--max-tokens-per-call", type=int, default=2_000,
                    help="the ceiling per reply; the thinking needs room")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output")
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--spend-ledger", default=None)
    ap.add_argument("--reset-spend", action="store_true",
                    help="calibrate this model again today after the journal has "
                         "already been charged for it. Says so out loud")
    args = ap.parse_args()

    if args.max_usd and not (args.price_in or args.price_out):
        print("refusing: --max-usd needs a price; see probe.py's note on why a "
              "dollar figure with no unit is not a cap")
        return 3
    for name, v in (("--price-in", args.price_in), ("--price-out", args.price_out)):
        if v < 0:
            print(f"refusing: {name} is negative; a price is a price")
            return 3

    backend = llm._backend()
    asked = llm._resolve_model(None)
    print(f"caliber probe: backend={backend}  requested model={asked}")
    print(f"cost bound: {args.max_calls} calls, {args.max_tokens:,} est. tokens, "
          f"{args.max_tokens_per_call}/call ceiling"
          + (f", ${args.max_usd:.4f}" if args.max_usd else ""))
    if args.max_calls < 2:
        print("refusing: the measurement is two calls. A cap below that cannot "
              "answer the question it was given.")
        return 3
    # The consent check before the configuration check: someone who has not
    # passed --confirm has not asked to spend, and telling them to configure an
    # endpoint first would invite them to configure it *and* keep going.
    if not args.confirm:
        print("\nrefusing to spend: pass --confirm. Two calls, a few hundred "
              f"tokens at most, no retries.")
        return 3
    # Configuration is checked before anything is authorised: an unconfigured
    # backend would otherwise fail *after* the guard had already written a
    # reservation, which looks like a spend problem when it is a setup problem.
    try:
        n_ep = (len(llm._vertex_projects()) if backend == "vertex"
                else len(llm._endpoints()))
    except Exception as e:                                   # noqa: BLE001
        print(f"backend is not configured: {e}")
        return 3
    if not n_ep:
        print("backend is not configured: no endpoint. Set RRSI_BASE_URL / "
              "RRSI_API_KEY, or RRSI_VERTEX_PROJECTS for the vertex path.")
        return 3

    ledger_path = Path(args.spend_ledger or os.environ.get("RRSI_CS_SPEND_LEDGER")
                       or (ROOT / "runs" / "cs" / "probe_spend.jsonl"))
    # Same journal, same rule: one writer at a time. A calibration run that
    # shared a journal with a probe would be two processes each believing they
    # own the cap.
    lock = _ProcLock(ledger_path)
    if not lock.acquire():
        print(f"refusing to spend: another run holds {lock.path}.")
        return 3
    try:
        return _measure(args, ledger_path, asked)
    finally:
        lock.release()


def _measure(args, ledger_path: Path, asked: str) -> int:
    journal = Journal(ledger_path)
    # Keyed by (day, model), not by the clock. A calibration is a fact about
    # *this model today*, and the journal's job is to notice that it has already
    # been paid for. A per-second key would hand every re-run a fresh allowance
    # -- the restart bug in miniature, in the one file that exists to measure
    # cost.
    safe = "".join(c if (c.isalnum() or c in ".-") else "_" for c in asked)
    exp = "caliber-" + time.strftime("%Y%m%d") + "-" + safe[:40]
    ceiling = {"est_in": est_tokens(SYSTEM) + est_tokens(QUESTION),
               "est_out": float(args.max_tokens_per_call)}
    ceiling["usd"] = ((ceiling["est_in"] * args.price_in
                       + ceiling["est_out"] * args.price_out) / 1e6)
    ledger = Ledger(args.max_calls, args.max_tokens, journal=journal, exp=exp,
                    reset=args.reset_spend, max_usd=args.max_usd,
                    price_in=args.price_in, price_out=args.price_out,
                    call_ceiling=ceiling)
    if ledger.blocked:
        print(f"refusing to spend: {ledger.blocked}")
        return 3
    if ledger.calls:
        print(f"journal: {exp} has already been charged for {ledger.calls} "
              f"call(s) on this model today")
        if args.reset_spend:
            print("  ! --reset-spend: the cap now bounds this run, not the day")
        elif ledger.calls >= args.max_calls:
            print(f"refusing to spend: {ledger.calls}/{args.max_calls} of this "
                  f"calibration's calls are already spent, and calibrating the "
                  f"same model twice in one day is not a new measurement. Pass "
                  f"--reset-spend if you mean to pay for it again.")
            return 3
    if ledger.torn:
        print(f"! the journal ends with an unreadable line: charged "
              f"~{ceiling['est_in']:,.0f} in + {ceiling['est_out']:,.0f} out "
              f"({ceiling['usd']:.6f}) as a seal, and not counted as measured")
    journal.append({"ev": "start", "exp": exp, "ids": [], "set": "caliber",
                    "k": 1, "model": asked, "reset": False})
    llm.set_guard(ledger.guard)

    rows = []
    try:
        for i in range(2):
            text, usage, meta = _one(QUESTION, args.max_tokens_per_call)
            row = {k: meta[k] for k in ("requested", "served", "id", "finish",
                                        "fp", "usage_raw")
                   if meta.get(k) is not None}
            row.update({"req": llm.last_request_id(),
                        "input": int(usage.get("input") or 0),
                        "output": int(usage.get("output") or 0)})
            for extra in ("cached", "reasoning"):
                if usage.get(extra):
                    row[extra] = int(usage[extra])
            ledger.charge({"calls": 1, "calls_log": [row],
                           "input": row["input"], "output": row["output"],
                           "cached": row.get("cached", 0),
                           "reasoning": row.get("reasoning", 0),
                           "served": [row["served"]] if row.get("served") else []})
            rows.append({"i": i + 1, "text": text, "usage": usage, "meta": meta})
    except llm.BudgetExceeded as e:
        print(f"\nstopped by the spend guard: {e}")
    except P.LedgerCorrupt as e:
        print(f"\nstopped: the spend journal cannot be trusted: {e}")
    finally:
        llm.set_guard(None)

    if not rows:
        print("\nnothing was measured; no request returned usage")
        return 2

    print("\nraw replies, as the endpoint reported them")
    print("  (`usage_raw` is the object verbatim: fields this code does not read")
    print("   are kept, because an unknown breakdown is not an absent one)")
    for r in rows:
        vis = est_tokens(r["text"])
        raw = r["meta"].get("usage_raw")
        print(f"\n  call {r['i']}")
        print(f"    requested      : {r['meta'].get('requested') or '(not reported)'}")
        print(f"    served         : {r['meta'].get('served') or '(not reported)'}")
        print(f"    response id    : {r['meta'].get('id') or '(not reported)'}")
        # Where it went, beside what answered. Without this the two calls below
        # are "which model" with no way to tell whether the thing on the other
        # end was a provider or a stub on localhost.
        print(f"    endpoint       : {r['meta'].get('endpoint') or '(not reported)'}")
        print(f"    finish_reason  : {r['meta'].get('finish') or '(not reported)'}")
        print(f"    fingerprint    : {r['meta'].get('fp') or '(not reported)'}")
        print(f"    usage_raw      : "
              f"{json.dumps(raw, ensure_ascii=False) if raw else '(not reported)'}")
        print(f"    visible text   : {len(r['text'])} chars, ~{vis:.0f} tokens "
              f"(our estimate)  {r['text'][:60]!r}")

    # ---- 1. which model answered -------------------------------------------
    served = [r["meta"].get("served") for r in rows if r["meta"].get("served")]
    asked_ids = [r["meta"].get("requested") for r in rows
                 if r["meta"].get("requested")]
    print("\n1. which model answered -- the endpoint's claim about its own id")
    if not served:
        print("   the reply carried no `model` field: unobservable from here. "
              "Trust the dashboard, not the request. Nothing is filled in from "
              "the configured name, because that would look like an observation.")
    else:
        uniq = sorted(set(served))
        print(f"   requested {sorted(set(asked_ids)) or asked!r}, served {uniq}")
        if asked and uniq != [asked]:
            print("   ! MISMATCH. The id you configure is not the id that "
                  "answers. Prices and context limits belong to the served "
                  "model; quote those, or switch to it explicitly.")
        print("   even an exact match proves only what the interface declares. "
              "The deployment behind the id, its price and the final bill are "
              "separate facts, settled by the provider's page -- not by this.")

    # ---- 2. where reasoning tokens live ------------------------------------
    r = rows[-1]
    u = r["usage"]
    reasoning = int(u.get("reasoning") or 0)
    completion = int(u.get("output") or 0)
    vis = est_tokens(r["text"])
    verdict = classify(reasoning, completion, vis)
    print("\n2. where reasoning tokens live -- an interface observation, not a proof")
    print(f"   reasoning={reasoning}  completion={completion}  "
          f"visible~{vis:.0f}  completion-visible={completion - vis:.0f}")
    print("   visible text length is not a token count (hidden tokens, format")
    print("   markers, tokenizer differences), so this narrows the doubt; it")
    print("   does not settle it. Only the provider's page or docs can.")
    if verdict == "unreported":
        print("   suggests: the endpoint reports no reasoning tokens at all, so "
              "there is nothing to include or exclude. Cost from "
              "prompt+completion alone -- and treat 'no thinking happened' as "
              "unconfirmed, not as free.")
    elif verdict == "leans_inside":
        print("   leans INSIDE: `completion_tokens` looks like it already "
              "contains the thinking (the leftover matches the reported "
              "reasoning). Do not add reasoning again in a cost model; if you "
              "do, output is double-counted.")
    elif verdict == "leans_outside":
        print("   leans OUTSIDE: `completion_tokens` looks like the visible text "
              "alone. A cost model that ignores reasoning tokens then "
              "undercounts output -- badly for a thinking model.")
    else:
        print("   UNCONFIRMED: the numbers fit neither reading. Do not pick one. "
              "Price the higher side (reasoning on top) until the page says "
              "otherwise, and record this run as inconclusive.")

    # ---- 3. is prefix caching reported -------------------------------------
    print("\n3. prefix caching")
    c1 = int(rows[0]["usage"].get("cached") or 0)
    c2 = int(rows[-1]["usage"].get("cached") or 0)
    print(f"   cached_tokens: call 1 = {c1}, call 2 = {c2} (same system block)")
    if c1 or c2:
        print("   the endpoint reports cache hits: the discount is observable, "
              "and the probe's number is priced before it. Cached tokens are "
              "recorded beside `prompt_tokens`, never subtracted from it: the "
              "discount rate is the provider's rule, not an arithmetic fact.")
    else:
        print("   no cache hits reported. Either the prefix is too short, or "
              "this endpoint does not report caching. Treat any cache saving "
              "as zero in the budget.")

    # ---- the bill, both ways -----------------------------------------------
    if args.price_in or args.price_out:
        tin = sum(int(x["usage"].get("input") or 0) for x in rows)
        tout = sum(int(x["usage"].get("output") or 0) for x in rows)
        usd_in = tin * args.price_in / 1e6
        as_inside = usd_in + tout * args.price_out / 1e6
        as_outside = usd_in + (tout + sum(int(x["usage"].get("reasoning") or 0)
                                          for x in rows)) * args.price_out / 1e6
        print("\n4. what these two calls cost, under both readings")
        print(f"   in {tin:,} tok = ${usd_in:.6f}")
        print(f"   reasoning inside  : ${as_inside:.6f}")
        print(f"   reasoning on top  : ${as_outside:.6f}")
        print(f"   the two readings differ by ${as_outside - as_inside:.6f}")
        print("   these are our arithmetic on the endpoint's counters. Neither "
              "is the bill; the provider's page for these two requests is, and "
              "whichever reading matches it is the caliber to reuse. If the page "
              "matches neither -- a rounding, a minimum charge, a discount -- say "
              "so and treat the price as unresolved rather than adjusting it "
              "until it fits.")
        if args.max_usd:
            print(f"   ledger: reserved ${ledger.est_usd:.6f} of ${args.max_usd:.4f} "
                  f"cap, {ledger.calls} call(s)")
        print(f"   provider_billed_usd: unknown -- read it off the provider's "
              f"usage page for these two requests. Neither reading above is the "
              f"invoice, and this file will not fill the gap with arithmetic.")
    print(f"\njournal: {ledger_path} (experiment {exp}) -- these calls are part "
          f"of the spend record, not a side channel")
    return 0 if all(r["usage"] for r in rows) else 2


if __name__ == "__main__":
    sys.exit(main())
