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
"""What a real-model run would cost, measured without sending anything.

    python3 domains/cs/cost_probe.py
    python3 domains/cs/cost_probe.py --price-in 0.15 --price-out 0.60

The probe drives every ticket through the real control loop, but the policy is
a measuring stand-in: it builds the exact strings `LLMPolicy` would send and
then hands the turn to the scripted brain instead of the network. Nothing is
transmitted, no key is read, and the numbers come from the same `_prompt` /
`_system` code the paid path uses rather than from a guess about what a prompt
looks like.

Two caveats, both structural:

* A real model may take *more* decisions per ticket than the scripted plan (it
  gets a turn per observation and can re-think). `MAX_STEPS = 12` is the hard
  ceiling. Every figure here is therefore a floor.
* The search roles (proposer / analyst / critic / digester) are not modelled as
  tokens. Their cost scales with the harness source and the traces they read, so
  they are reported as call counts and left out of the dollar figure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import policy as P                                              # noqa: E402
import tasks as T                                               # noqa: E402
from world import World                                         # noqa: E402

CFG_T = 4          # rounds, from domains/cs/rrsi.json
CFG_M = 2          # candidates per round


class MeasuringPolicy(P.LLMPolicy):
    """LLMPolicy's prompts, the scripted brain's decisions, no network."""

    def __init__(self, session: dict, inner):
        super().__init__(session)
        self.inner = inner
        self.sent: list[tuple[str, str]] = []       # (system message, user prompt)

    def act(self, text, observations, tools=None, system=None):
        sysmsg = system or self._system(tools or [])
        self.sent.append((sysmsg, self._prompt(text, observations)))
        return self.inner.act(text, observations, tools=tools, system=system)


def est_tokens(s: str) -> float:
    """CJK characters are roughly one token each; JSON keys, digits and
    punctuation run about 3.5 characters per token. Crude, and biased high --
    an underestimate is the expensive kind of mistake."""
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return cjk + (len(s) - cjk) / 3.5


def harness():
    import importlib
    for m in [m for m in sys.modules if m == "harness" or m.startswith("harness.")]:
        del sys.modules[m]
    return importlib.import_module("harness")


# A one-line JSON reply (`{"tool": "get_order", "args": {"order_id": "O1001"}}`)
# is ~15 tokens; a rendered final answer ~60. 40 is the middle, per decision.
OUT_PER_CALL = 40


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=2, help="trials per ticket (rrsi.json)")
    ap.add_argument("--price-in", type=float, default=0.0,
                    help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=0.0,
                    help="USD per 1M output tokens")
    args = ap.parse_args()

    h = harness()
    out = []
    for tid in T.TASK_IDS:
        task = T.TASKS[tid]
        brain = MeasuringPolicy(T.SESSION, P.ScriptedPolicy(T.SESSION))
        world = World(flaky=task.flaky)
        ep = h.run_episode(task.opening, world, brain,
                           T.ScriptedUser(task.clarifications))
        ok, _why = task.check(world, ep)
        # No prompt caching assumed: the system message is re-sent every turn.
        tin = sum(est_tokens(s) + est_tokens(p) for s, p in brain.sent)
        out.append({"ticket": tid, "calls": len(brain.sent),
                    "sys": int(sum(est_tokens(s) for s, _ in brain.sent)),
                    "prm": int(sum(est_tokens(p) for _, p in brain.sent)),
                    "in": round(tin), "out": OUT_PER_CALL * len(brain.sent),
                    "ok": bool(ok), "steps": ep.steps})

    print(f"{'ticket':<26}{'calls':>6}{'sys_tok':>9}{'prm_tok':>9}"
          f"{'in_tok':>8}{'out_tok':>8}  scripted")
    for r in out:
        print(f"{r['ticket']:<26}{r['calls']:>6}{r['sys']:>9}{r['prm']:>9}"
              f"{r['in']:>8}{r['out']:>8}  {'pass' if r['ok'] else 'fail'}")

    calls = sum(r["calls"] for r in out)
    tin = sum(r["in"] for r in out)
    tout = sum(r["out"] for r in out)
    print(f"\none pass over the 10 tickets: {calls} decisions, "
          f"~{tin:,} in, ~{tout:,} out")
    print(f"with k={args.k} trials each:        {calls * args.k} decisions, "
          f"~{tin * args.k:,} in, ~{tout * args.k:,} out")

    evals = 1 + CFG_T * CFG_M
    T_in, T_out = tin * args.k * evals, tout * args.k * evals
    print(f"\nextrapolation to a full run: {evals} evaluations "
          f"(1 baseline + {CFG_T} rounds x {CFG_M} candidates)")
    print(f"  agent side   ~{T_in:,} input tokens, ~{T_out:,} output tokens")
    print(f"  ceiling      {calls * args.k * evals:,} model calls "
          f"(MAX_STEPS = 12 per trial)")
    print(f"  search side  ~{evals * 2} drafts x ~40 turns (proposer + critic) "
          f"+ {CFG_T} analyst passes, not counted above")

    if args.price_in or args.price_out:
        usd = (T_in * args.price_in + T_out * args.price_out) / 1e6
        print(f"\n  agent side only, at ${args.price_in}/M in, "
              f"${args.price_out}/M out: ~${usd:.2f}")

    print("\nThis is a floor. A real model can spend more decisions per ticket "
          "than the scripted plan does, and the search side is on top.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
