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
`reasoning` (inside) or matches zero (outside), and the two hypotheses are far
enough apart that a rough tokenizer can still tell them apart. Two identical
requests in a row test the cache.

Everything here is bounded: the cap is on calls first, so a provider that
ignores `max_tokens` still cannot bill more than 3 calls.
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
from probe import Journal, Ledger, est_tokens                 # noqa: E402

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
    """Is `reasoning` inside `completion`, on top of it, or unobservable?

    `visible` is our own estimate of the tokens in the returned text -- rough by
    construction, so the test is built to survive a bad tokenizer: the question
    is chosen so the two hypotheses differ by a large multiple, not a few
    tokens. Returns one of "inside", "outside", "ambiguous", "unreported".
    """
    if not reasoning:
        return "unreported"
    gap = completion - visible
    # Inside: completion carries the thinking, so what is left over is the text.
    if abs(gap - reasoning) <= max(8.0, 0.30 * reasoning):
        return "inside"
    # Outside: completion is only the text, and reasoning is billed beside it.
    if completion <= visible * 1.8 + 6:
        return "outside"
    return "ambiguous"


def _one(prompt: str, max_tokens: int) -> tuple[str, dict, dict]:
    text = llm.generate(prompt, system=SYSTEM, max_retries=1,
                        max_tokens=max_tokens, temperature=0.0)
    return text, (llm.last_usage() or {}), (llm.last_meta() or {})


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirm", action="store_true",
                    help="required: this spends real tokens (two small calls)")
    ap.add_argument("--max-calls", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=12_000)
    ap.add_argument("--max-tokens-per-call", type=int, default=2_000,
                    help="the ceiling per reply; the thinking needs room")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output")
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--spend-ledger", default=None)
    args = ap.parse_args()

    if args.max_usd and not (args.price_in or args.price_out):
        print("refusing: --max-usd needs a price; see probe.py's note on why a "
              "dollar figure with no unit is not a cap")
        return 3

    backend = llm._backend()
    asked = llm._resolve_model(None)
    print(f"caliber probe: backend={backend}  requested model={asked}")
    print(f"cost bound: {args.max_calls} calls, {args.max_tokens:,} est. tokens, "
          f"{args.max_tokens_per_call}/call ceiling"
          + (f", ${args.max_usd:.4f}" if args.max_usd else ""))
    if not args.confirm:
        print("\nrefusing to spend: pass --confirm. Two calls, a few hundred "
              f"tokens at most, no retries.")
        return 3

    ledger_path = Path(args.spend_ledger or os.environ.get("RRSI_CS_SPEND_LEDGER")
                       or (ROOT / "runs" / "cs" / "probe_spend.jsonl"))
    journal = Journal(ledger_path)
    exp = "caliber-" + time.strftime("%H%M%S")
    ledger = Ledger(args.max_calls, args.max_tokens, journal=journal, exp=exp,
                    max_usd=args.max_usd, price_in=args.price_in,
                    price_out=args.price_out)
    journal.append({"ev": "start", "exp": exp, "ids": [], "set": "caliber",
                    "k": 1, "model": asked, "reset": False})
    llm.set_guard(ledger.guard)

    rows = []
    try:
        for i in range(2):
            text, usage, meta = _one(QUESTION, args.max_tokens_per_call)
            ledger.charge(dict(usage, served=[meta["served"]] if meta.get("served")
                               else [], calls=1))
            rows.append({"i": i + 1, "text": text, "usage": usage, "meta": meta})
    except llm.BudgetExceeded as e:
        print(f"\nstopped by the spend guard: {e}")
    finally:
        llm.set_guard(None)

    if not rows:
        print("\nnothing was measured; no request returned usage")
        return 2

    print("\nraw replies, as the endpoint reported them")
    for r in rows:
        vis = est_tokens(r["text"])
        print(f"\n  call {r['i']}")
        print(f"    model in reply : {r['meta'].get('served') or '(not reported)'}")
        print(f"    finish_reason  : {r['meta'].get('finish') or '(not reported)'}")
        print(f"    usage          : {json.dumps(r['usage'], ensure_ascii=False)}")
        print(f"    visible text   : {len(r['text'])} chars, ~{vis:.0f} tokens "
              f"(our estimate)  {r['text'][:60]!r}")

    # ---- 1. which model answered -------------------------------------------
    served = [r["meta"].get("served") for r in rows if r["meta"].get("served")]
    print("\n1. which model answered")
    if not served:
        print("   the reply carried no `model` field: unobservable from here. "
              "Trust the dashboard, not the request.")
    else:
        uniq = sorted(set(served))
        print(f"   requested {asked!r}, served {uniq}")
        if asked and uniq != [asked]:
            print("   ! MISMATCH. The id you configure is not the id that "
                  "answers. Prices and context limits belong to the served "
                  "model; quote those, or switch to it explicitly.")

    # ---- 2. where reasoning tokens live ------------------------------------
    r = rows[-1]
    u = r["usage"]
    reasoning = int(u.get("reasoning") or 0)
    completion = int(u.get("output") or 0)
    vis = est_tokens(r["text"])
    verdict = classify(reasoning, completion, vis)
    print("\n2. where reasoning tokens live")
    print(f"   reasoning={reasoning}  completion={completion}  "
          f"visible~{vis:.0f}  completion-visible={completion - vis:.0f}")
    if verdict == "unreported":
        print("   the endpoint reports no reasoning tokens, so there is nothing "
              "to include or exclude. Cost from prompt+completion alone.")
    elif verdict == "inside":
        print("   INSIDE: `completion_tokens` already contains the thinking. "
              "Do not add reasoning tokens again -- that would double-bill.")
    elif verdict == "outside":
        print("   OUTSIDE: `completion_tokens` is only the visible text, and "
              "the thinking is billed beside it. A cost model that ignores "
              "reasoning tokens undercounts output, badly for a thinking model.")
    else:
        print("   AMBIGUOUS: the numbers do not fit either hypothesis cleanly "
              "(rerun with a longer question, or read the dashboard). Until "
              "then assume OUTSIDE -- the reading that costs more.")

    # ---- 3. is prefix caching reported -------------------------------------
    print("\n3. prefix caching")
    c1 = int(rows[0]["usage"].get("cached") or 0)
    c2 = int(rows[-1]["usage"].get("cached") or 0)
    print(f"   cached_tokens: call 1 = {c1}, call 2 = {c2} (same system block)")
    if c1 or c2:
        print("   the endpoint reports cache hits: the discount is observable, "
              "and the probe's number is priced before it")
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
        print("\n4. what this run cost, two ways")
        print(f"   in {tin:,} tok = ${usd_in:.6f}")
        print(f"   reasoning inside  : ${as_inside:.6f}")
        print(f"   reasoning on top  : ${as_outside:.6f}")
        print(f"   the difference between the two readings is ${as_outside - as_inside:.6f}")
        print("   compare BOTH against the provider's usage page for these two "
              "requests; the one that matches is the caliber to use, and "
              "nothing else here needs to be guessed again.")
        if args.max_usd:
            print(f"   ledger: est ${ledger.est_usd:.6f} of ${args.max_usd:.4f} "
                  f"cap, {ledger.calls} call(s)")
    print(f"\njournal: {ledger_path} (experiment {exp}) -- these calls are part "
          f"of the spend record, not a side channel")
    return 0 if all(r["usage"] for r in rows) else 2


if __name__ == "__main__":
    sys.exit(main())
