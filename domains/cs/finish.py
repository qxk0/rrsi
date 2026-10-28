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
"""The whole paid sequence, in the order that makes the numbers mean something.

    python3 domains/cs/finish.py --confirm \
        --price-in 0.28 --price-out 0.42 --max-usd 0.05

Steps, and why this order:

  0. configuration -- free. Backend, model, endpoints. Never cached.
  1. caliber      -- two calls. Which model answered, whether reasoning sits
                     inside completion, whether cache hits are reported at all.
                     Without this the prices in step 3 are for a model nobody
                     confirmed.
  2. smoke        -- one ticket, both arms. Does the model speak the action
                     protocol, and does `usage` come back on a real episode.
  3. the ten      -- the paired comparison, under the caps.
  4. report       -- `report.py`, writing `runs/cs/report_<exp>.md`.

What it refuses to do:

* run any of it without `--confirm`, a price, or a `--max-usd`. The caps are the
  point; a runner that fills them in is a runner that decides how much of your
  money to spend.
* continue past a refusal. Every step is a separate process with its own exit
  code, and a non-zero exit stops the sequence: a budget stop, a corrupt ledger
  and an unconfigured endpoint all mean "a human looks at this", not "try again
  with a bigger number".
* re-pay for a calibration. If step 1 reports that today's calibration for this
  model is already in the journal, that is the guard working, so the sequence
  continues and says so.

`--skip-caliber` and `--skip-smoke` exist for a resume after a network failure,
not as a way to skip the checks in a first run. If you skip them, the report says
the served model was never observed.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from rrsi import llm                                          # noqa: E402

SMOKE_TICKET = "cs-order-status"


def _run(title: str, argv: list[str]) -> tuple[int, str]:
    print(f"\n{'=' * 78}\n{title}\n  $ {' '.join(argv)}\n{'=' * 78}", flush=True)
    p = subprocess.run([sys.executable] + argv, capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    print(out, end="" if out.endswith("\n") else "\n", flush=True)
    return p.returncode, out


def _digest_from(out: str) -> str | None:
    """The experiment digest the probe announced, e.g. `budget scope: experiment 9eae5b, ...`."""
    m = re.search(r"budget scope: experiment (\S+?),", out)
    return m.group(1) if m else None


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirm", action="store_true",
                    help="required: this spends real money")
    ap.add_argument("--price-in", type=float, required=False, default=0.0,
                    help="USD per 1M input tokens, from the provider")
    ap.add_argument("--price-out", type=float, required=False, default=0.0)
    ap.add_argument("--max-usd", type=float, default=0.0,
                    help="cap for the ten-ticket probe (not the total: each "
                         "stage has its own, printed below)")
    ap.add_argument("--max-calls", type=int, default=80)
    ap.add_argument("--max-tokens", type=int, default=120_000)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--k", type=int, default=1,
                    help="trials per ticket. k>1 buys within-ticket stability, "
                         "not sample size: it does not add a ticket, and one "
                         "ticket is still worth 0.1 of S")
    ap.add_argument("--billed-usd", type=float, default=None,
                    help="optional: the provider's total for the probe, so the "
                         "report can print a difference instead of `unknown`")
    ap.add_argument("--skip-caliber", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--spend-ledger", default=None)
    ap.add_argument("--ledger-file", default=None,
                    help="alias for --spend-ledger")
    ap.add_argument("--report-out", default=None,
                    help="where to write the markdown report "
                         "(default runs/cs/report_<exp>.md)")
    args = ap.parse_args()
    ledger = args.spend_ledger or args.ledger_file

    # -- the refusals, before anything is printed as a plan -------------------
    if not args.confirm:
        print("refusing to spend: pass --confirm. This runs a calibration, a "
              "smoke test and a ten-ticket probe against a real endpoint.")
        return 3
    if not (args.price_in or args.price_out):
        print("refusing: --price-in/--price-out are required. Without a price "
              "there is no --max-usd, and without that this is not a budgeted "
              "experiment.")
        return 3
    if args.max_usd <= 0:
        print("refusing: --max-usd is required and must be positive. It is the "
              "only cap that survives the token estimator being wrong, and it is "
              "yours to set, not mine to guess.")
        return 3
    if args.max_calls < 2 * args.limit * args.k:
        print(f"refusing: --max-calls {args.max_calls} cannot cover "
              f"{args.limit} tickets x {args.k} trial(s) x 2 arms = "
              f"{2 * args.limit * args.k}. A run that is guaranteed to stop "
              f"halfway measures nothing; raise it or lower --limit/--k.")
        return 3

    try:
        backend = llm._backend()
        model = llm._resolve_model(None)
        n_ep = (len(llm._vertex_projects()) if backend == "vertex"
                else len(llm._endpoints()))
    except Exception as e:                                   # noqa: BLE001
        print(f"backend is not configured: {e}")
        return 3
    if not n_ep:
        print("backend is not configured: no endpoint. Set RRSI_BASE_URL / "
              "RRSI_API_KEY, or RRSI_VERTEX_PROJECTS. Nothing was spent.")
        return 3

    # A Vertex model id sent to an OpenAI-compatible endpoint is a 400 -- but only
    # after the calibration has reserved its two calls, so the cap is charged for
    # an attempt that never had a model behind it. Catching the misconfiguration
    # here costs nothing and keeps the one number the operator set intact.
    if (backend == "openai" and not llm._env("RRSI_SEARCH_MODEL")
            and model == llm.DEFAULT_MODEL):
        print(f"refusing: the resolved model is the module default "
              f"{llm.DEFAULT_MODEL!r}, which is a Vertex id, and the backend is "
              f"openai. That endpoint will reject it, and the calibration is "
              f"charged for the attempt. Set RRSI_SEARCH_MODEL to the provider's "
              f"own model id. Nothing was spent.")
        return 3

    caliber_cap = round(max(args.max_usd / 20, 0.002), 4)
    smoke_cap = round(max(args.max_usd / 4, caliber_cap), 4)
    spent_worst = caliber_cap + smoke_cap + args.max_usd

    print("plan")
    print(f"  backend        : {backend}  ({n_ep} endpoint(s))")
    print(f"  requested model: {model}")
    print(f"  prices         : ${args.price_in}/M in, ${args.price_out}/M out")
    print(f"  steps          : "
          + ", ".join(s for s, skip in (
              ("caliber (2 calls, ${:.4f})".format(caliber_cap),
               args.skip_caliber),
              ("smoke (1 ticket, ${:.4f})".format(smoke_cap), args.skip_smoke),
              (f"{args.limit} tickets x k={args.k} (${args.max_usd:.4f})",
               False)) if not skip))
    print(f"  worst case     : ${spent_worst:.4f} across the stages, each capped "
          f"separately. A stage that stops early spends less, never more.")
    print(f"  journal        : {ledger or 'runs/cs/probe_spend.jsonl'}")
    if args.skip_caliber or args.skip_smoke:
        print("  ! a step was skipped: the report will say the served model was "
              "never observed, which is true")

    base = [str(HERE / "probe.py")]
    common = ["--price-in", str(args.price_in),
              "--price-out", str(args.price_out)]
    if ledger:
        common += ["--spend-ledger", ledger]

    # 1. caliber
    if not args.skip_caliber:
        code, out = _run("step 1/4 — billing caliber",
                         [str(HERE / "caliber.py"), "--confirm",
                          "--max-calls", "2",
                          "--price-in", str(args.price_in),
                          "--price-out", str(args.price_out),
                          "--max-usd", str(caliber_cap)]
                         + (["--spend-ledger", ledger] if ledger else []))
        if code != 0:
            if code == 3 and "already been charged" in out:
                print("\n(already calibrated today for this model: continuing. "
                      "The guard did its job; nothing was paid twice.)")
            else:
                print(f"\nstopped at step 1 (exit {code}). Nothing further was "
                      f"sent. Fix the cause above; do not raise the cap.")
                return code

    # 2. smoke
    if not args.skip_smoke:
        code, _ = _run("step 2/4 — one ticket, both arms",
                       base + ["--tickets", SMOKE_TICKET, "--confirm",
                               "--max-calls", "6", "--max-tokens", "40000",
                               "--max-usd", str(smoke_cap)] + common)
        if code != 0:
            print(f"\nstopped at step 2 (exit {code}). A smoke test that does "
                  f"not pass is not a reason to run ten tickets.")
            return code

    # 3. the ten
    code, out = _run(f"step 3/4 — {args.limit} tickets, paired",
                     base + ["--limit", str(args.limit), "--k", str(args.k),
                           "--confirm",
                             "--max-calls", str(args.max_calls),
                             "--max-tokens", str(args.max_tokens),
                             "--max-usd", str(args.max_usd)] + common)
    if code != 0:
        print(f"\nstopped at step 3 (exit {code}). Everything measured so far is "
              f"in runs/cs/jobs/ and the journal; the report can still be built "
              f"from it.")
        return code

    # Which experiment step 3 actually was. The probe prints it, and the report
    # must be told: "the newest one with trials" would pick the smoke test
    # instead whenever every ticket here was reused from an earlier run and so
    # settled nothing -- and the deliverable would then describe one ticket while
    # being read as the ten.
    exp = _digest_from(out)
    if not exp:
        print("\nthe probe did not report which experiment it ran, so the report "
              "cannot be pinned to it. Refusing to guess: pass --exp to "
              "domains/cs/report.py with the experiment you meant.")
        return 4

    # 4. report
    report_argv = [str(HERE / "report.py"), "--exp", exp,
                   "--price-in", str(args.price_in),
                   "--price-out", str(args.price_out)]
    if not args.skip_smoke:
        # The smoke ticket also appears in the formal set, and it was debugged
        # first -- so its paired outcome is a pilot sample, not an independent
        # one. Naming it lets the report print the gain with and without; leaving
        # it unnamed would quietly let one of ten tickets carry extra weight.
        report_argv += ["--pilot", SMOKE_TICKET]
    if ledger:
        report_argv += ["--spend-ledger", ledger]
    if args.billed_usd:
        report_argv += ["--billed-usd", str(args.billed_usd)]
    if args.report_out:
        report_argv += ["--out", args.report_out]
    code, out = _run("step 4/4 — report", report_argv)
    if code != 0:
        print(f"\nthe run finished but the report failed (exit {code}).")
        return code

    print("\ndone. The report is the deliverable: it states which tickets were "
          "measured, which were not, and which claim is still `unknown` until "
          "the provider's usage page is read.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
