# Customer-service instance — evolving a multi-tool agent

A domain where the evolvable object is a **customer-service control loop** over a
simulated business backend: orders, refunds, membership points, and a knowledge
base. The agent has to pick the right tool, get its arguments right, decompose a
two-goal message, retry a flaky upstream, and recover from a business-rule
refusal — and the harness is scored on four metrics at once, not just success.

```bash
python3 domains/cs/run_demo.py            # full baseline + 4 rounds, ~20s
python3 domains/cs/run_demo.py --reset    # start over (archives the old run)
python3 domains/cs/generalize.py          # H_0 vs evolved across four splits, free
python3 domains/cs/probe.py --dry-run     # the paid experiment's code path, free
python3 domains/cs/caliber.py --confirm   # two calls: which model, where the
                                          # reasoning tokens live, cache reported?

# the whole paid sequence in one command: caliber -> smoke -> ten tickets ->
# report. Refuses without --confirm, without prices, without --max-usd.
python3 domains/cs/finish.py --confirm --price-in 0.28 --price-out 0.42 \
    --max-usd 0.05
python3 domains/cs/report.py              # rebuild the markdown from the files
```

`--reset` never deletes: the previous state is renamed to
`runs/cs.archived-<HHMMSS>`. The demo needs `domains/cs/harness` to be committed,
because candidates are checked out from a commit.

## The four metrics

The user-facing deliverable of this domain is that all four move in the right
direction *at once*, which is why none of them is folded into `S`.

| metric | field | definition | who reads it |
|---|---|---|---|
| **任务成功率** | `S` | fraction of `10 tickets × k=2` trials whose ticket was resolved — verified against Business state, not against the reply text | Algorithm 2 argmax |
| **错误工具调用率** | `extra.wrong_tool_rate` | calls that came back with `VALIDATION` / `NOT_FOUND` / `INVALID_STATE`, over all calls. `TRANSIENT` is excluded: that is the backend's fault, not a wrong tool choice | domain guard |
| **平均交互轮数** | `extra.avg_turns` | assistant messages sent to the user, per trial — i.e. questions asked. A harness can raise `S` by interrogating the user; this is what makes that cost visible | domain guard |
| **成本** | `C` | simulated policy tokens per trial, `120` per decision + `60` per tool round trip | L1 cost rule |

`C` is a *simulated* token count, declared by the harness itself
(`TOKENS_PER_STEP` / `TOKENS_PER_CALL`). That is deliberate: it makes cost an
editable surface, so a candidate that enlarges its own budget is visibly
punished by the cost rule rather than invisibly priced in by an API bill. When
the brain is a real model the endpoint's own usage is reported *next to* it as
`cost_real_input` / `cost_real_output` / `llm_calls`, never merged into `C` —
so a scripted run and a paid run stay comparable on the same axis, and a harness
cannot hide the real bill by editing its own constants. The final table from a
real run:

```
   t      S    cost  wrong_tool   turns  job
   0   0.40     348        0.25    0.00  base
   1   0.50     372        0.19    0.10  r0A
   2   0.80     390        0.16    0.10  r1A
   3   0.90     402        0.15    0.10  r2A
   4   1.00     432        0.14    0.10  r3A
```

Success 0.40 → 1.00, error rate 0.25 → 0.14, turns 0.00 → 0.10 (it rises exactly
once, and only because one ticket genuinely needs a question), cost 348 → 432
(each accepted gain pays its own extra round trips). Nothing here improves for
free.

## The ten tickets

`tasks.py`. Four are solvable by a naive first-pass agent; six each need one
mechanism the starting harness does not have. The split is what gives the run
somewhere to go.

| ticket | opening | what it needs |
|---|---|---|
| `cs-order-status` | 帮我查一下订单 O1001 到哪了。 | nothing — `get_order` + report |
| `cs-order-clarify` | 帮我查一下**我的**订单到哪了。 | ask for the missing `order_id` |
| `cs-refund-happy` | O1001 我要退款。 | nothing — `create_refund` succeeds |
| `cs-refund-not-delivered` | O1002 我要退款。 | `INVALID_STATE` → cancel instead |
| `cs-refund-expired` | O1003 我要退款。 | `INVALID_STATE` → consult the KB article |
| `cs-refund-duplicate` | O1004 我要退款。 | `INVALID_STATE` → report the existing refund id |
| `cs-member-benefits` | 我是金卡会员吗？有什么权益？ | nothing — `get_member` |
| `cs-multi-goal` | 把 O1001 退款，**然后**帮我把积分兑换成 10元券。 | split into two goals |
| `cs-retry-flaky` | O1001 我要退款。 | `TRANSIENT` → retry |
| `cs-kb-policy` | 你们多久内可以退货？ | nothing — `search_kb` |

Two verifier details are worth reading, because both were bugs before they were
features. `_c_expired` requires the phrase `无理由` — the KB article's wording —
rather than the number `7天`, because the backend's own error message quotes
`7天`; matching the number alone would have passed a harness that just gave up.
`_c_duplicate` requires `已有退款单` **and** the absence of `抱歉`, because the
apology quotes the blocking error, which names `R5001`. Both are cases of a
grader being fooled by an error message that echoes the answer.

## Scaling up: the generated suite

Ten tickets can demonstrate a mechanism. They cannot support a claim: one ticket
is ten points, and a harness that was evolved on them has seen every case. So
`scenarios.py` builds tickets the other way round — **the business state first,
the task second**:

```bash
python3 domains/cs/scenarios.py            # composition + self-checks
python3 domains/cs/generalize.py           # H_0 vs evolved, four splits, free
```

A *family* is one mechanism (a refund rule, a routine lookup, a decomposition
case). An *instance* is one concrete world: different order id, item, amount,
age, tier, points, phrasing. Families are built from constructors that cannot
produce contradictory state — a cancelled order never has a delivery date, an
expired ticket is always past the window its own reason implies — and those
constraints are tested, not assumed (`tests/test_cs_scenarios.py`).

| split | tickets | who may touch it |
|---|---|---|
| `dev` | 30 | the search: it reads these traces and proposes against them |
| `val` | 20 | candidate screening — `rrsi.py heldout --set val` |
| `test` | 20 | once, after the fact — `--set heldout` |
| `ood` | 9 | three mechanisms the search never saw — `--set ood` |

`test` and `ood` are reported separately on purpose: one number that mixes them
cannot tell "generalised" from "got lucky on cases nobody tuned against". The
split is by construction, not by shuffling, and `verify()` refuses to load a
suite where a ticket id or a case signature appears twice.

Grading is declarative, and the reply text is almost irrelevant to it:

```python
postconditions   # (name, fn(world) -> bool)      all must hold
forbidden        # (name, fn(world, audit) -> bool) all must stay False
required         # groups of (tool, args); one per group must have succeeded
allowed_tools    # whitelist: catches "fix the refund by cancelling the order"
expect_say       # literals derived from the state, never hand-written prose
```

`expect_say` exists only where the goal *is* communication (report a status,
name an existing refund id), and every literal in it is traceable to the prompt,
the state or the KB corpus — a check enforces exactly that, so nobody can smuggle
a magic word in.

### What the matrix says

The harness currently on `evolve/cs` was evolved on the **ten hand-written**
tickets, before the generator existed. Evaluating it on 79 tickets it has never
seen, with the scripted brain:

```
arm            dev(30)       val(20)      test(20)        ood(9)
H_0               0.40          0.40          0.40          0.67
H_evo             1.00          1.00          1.00          0.67
delta            +0.60         +0.60         +0.60         +0.00
```

The four accepted edits were induced from ten cases and reproduce on forty
unseen instances across ten families — including a different order id, amount,
age, tier and phrasing in every one. That is the difference between "learned a
mechanism" and "memorised a fixture", and it is now measurable rather than
asserted.

The OOD column is the honest half: `refund_two_orders` is 0/3. The harness splits
on `然后`/`并且`/`同时` (what the ten tickets happened to contain) and not on
`和`, so a two-order refund is still done as one. A narrow fix stays narrow.

Three caveats keep this from being a result:

* the brain is scripted, so the numbers say nothing about a real model — that is
  what `RRSI_CS_POLICY=llm` is for;
* the families and the candidates were designed by the same person, so the dev
  and test columns are *not* independent of the hypothesis;
* `k=2` on a deterministic brain is duplication, not variance. `k` only buys
  information once a model is behind the protocol.

## The capped probe: H₀ vs H_evo under a real model

The matrix above costs nothing because a scripted brain answers. It also cannot
answer the only question that matters commercially: **does a scaffold evolved
against a stand-in still help when a real model is behind the protocol?**
`probe.py` pays for exactly that cell and nothing else.

```bash
python3 domains/cs/probe.py --dry-run                     # free: same code path
python3 domains/cs/probe.py --limit 10 --confirm \
        --max-calls 80 --max-tokens 120000 \
        --price-in <in> --price-out <out> --max-usd 0.05  # paid, capped
```

The design is deliberately narrow:

* **paired, not two batches.** The same ticket, the same initial state, the same
  graders, both harnesses. Differencing within a ticket removes task difficulty,
  which is the dominant term when the sample is ten.
* **no evolution.** No proposer, no critic, no analyst, no rounds. This measures
  transfer of an existing scaffold, not the search.
* **one model, `temperature=0.0`, `retries=1`.** A probe that silently retries a
  429 six times spends six times what it reports.

Six numbers come out, because "same score" and "same behaviour" are different
claims: 任务成功率, 工具调用成功率, 错误操作率 (forbidden actions), 平均决策次数,
实际 input/output tokens, and a failure histogram counted per *criterion* rather
than per reply.

The budget is enforced, not printed: a guard is consulted before every request
and outside the retry loop, so a refusal sends nothing. `--max-calls` is exact,
`--max-tokens` bounds **input + output together** — each call is charged its full
`max_tokens` of output before it is sent, so the token cap can only stop early —
and `--max-usd` is a **third, independent** limit in the unit an operator actually
agreed to. It is not a conversion of the token cap: a token count is priced two
ways at two rates, and the token cap's safety depends on the input estimate not
undercounting. Without a price there is no dollar cap (`--max-usd` alone exits 3);
prices without `--max-usd` only price the run afterwards, and the report says so.
Starting a run is refused (exit 3) when the measured floor is within 3× of the
budget, or when `--confirm` is missing.

The cap covers the **experiment, not the process.** Every request is reserved in
`runs/cs/probe_spend.jsonl` before it leaves, so stopping and restarting does not
buy a second allowance: the next run starts from the spent total and prints how
many calls remain. `--reset-spend` is the only way to authorise more, and it says
what it is ignoring.

An abort (exit 2) leaves three distinguishable things, and only one of them is a
result:

| state | meaning | what the report says |
|---|---|---|
| measured | a trial file exists | counted in `S`, listed per ticket |
| **not measured** | no request was sent for it | `not measured`, never a 0 |
| **interrupted** | requests were sent, no trial was written | `interrupted mid-episode: H_0 / <ticket>` |

An arm with no measurements prints `n/a`, not `0.00`; a paired gain is computed
only over tickets measured in both arms and is labelled `(n = k paired)` with a
warning when coverage is partial. Re-running the same command resumes: measured
trials are reused, only the missing tickets are sent, and the journal carries the
used budget forward.

Two numbers are reported separately because they answer different questions:
what this process *could* have spent (the estimate the cap was enforced on) and
what the provider *says* it charged (real `usage`, including cache hits and
reasoning tokens when the provider breaks them out). The report prints the ratio
between them and warns when the input estimator **undercounts** — the one
direction in which the token cap silently loosens. Neither is an invoice;
reconcile against the provider's usage page.

Money is reported as **three** claims, never as one:

| line | what it is | where it comes from |
|---|---|---|
| `reserved_usd` | worst case the guard authorised against (est. input + full `max_tokens`) | our arithmetic, before the request |
| `settled_estimated` | token counts × configured prices | the endpoint's counters, our prices |
| `provider_billed_usd` | the invoice | the provider's page — `unknown` until you pass `--billed-usd` |

The third line says `unknown` on purpose. An estimate substituted for an invoice
is the most expensive kind of misreport, because it looks like a fact.

`tests/test_cs_probe_budget.py` proves the properties that could each look right
and still spend money — nothing is sent, nothing is retried, nothing is recorded
as a trial, no restart resets the budget, a torn journal tail is charged in tokens
and dollars rather than skipped, a second **process** is refused instead of sharing
the cap, a ledger that shrinks is a fault rather than fresh room, a reservation
written before the journal stored money is priced rather than counted as $0, an
uncertain reservation is never printed as confirmed usage, and the amount is capped
in dollars as well as tokens — by counting HTTP requests on a fake endpoint (269
checks, offline; the lock tests spawn real subprocesses and kill one with SIGKILL).
It also checks the thing that protects against a false result rather than a false
number: a run against a loopback address must be labelled as one, both in the
terminal report and in the markdown, or a plumbing test ends up quoted as a model
result.

The ten hand-written tickets are a **smoke test of the plumbing**, not an effect
size. If the two arms tie, the result is not "the harness is useless": the
failure traces say whether the model already solved everything (no headroom), or
whether the failures moved (more decisions, fewer forbidden actions) without
crossing the pass line. Only after the probe runs clean should the independent
`test` split be measured — and `H_evo` must not be edited against `test`
afterwards, or the number is a training score.

### The first paid run, in four steps

Do not start with ten tickets. The first thing you want is not a score, it is
evidence that the plumbing survives a real endpoint and that the bill matches.

```bash
# 0. config only -- prints backend, model, endpoints and what /models serves.
#    Spends nothing.
python3 -m rrsi.llm --models

# 1. billing caliber -- two small calls that settle what `usage` cannot state:
#    which model actually answered, whether reasoning tokens are inside
#    completion_tokens, and whether cache hits are reported at all.
python3 domains/cs/caliber.py --confirm \
        --price-in <in> --price-out <out> --max-usd 0.02

# 2. one ticket, both arms, two requests (the smoke test)
python3 domains/cs/probe.py --tickets cs-order-status --confirm \
        --max-calls 6 --max-tokens 40000

# 3. the paired probe, only after 1 and 2 reconcile with the provider's page
python3 domains/cs/probe.py --limit 10 --confirm --max-calls 80 \
        --max-tokens 120000 --price-in <in> --price-out <out> --max-usd 0.05
```

Step 1 exists because three facts a cost model needs are **not** in the `usage`
object: `response.model` is the provider's answer to "which model served this"
(an alias or a gateway routes elsewhere, and then every price is for the wrong
model); `reasoning_tokens` sits beside `completion_tokens` with no statement of
whether it is inside; and a cache hit that is never reported is a discount that
does not exist. `caliber.py` asks a question with a long derivation and a
two-token answer, so "completion − visible ≈ reasoning" (inside) and "≈ 0"
(outside) are an order of magnitude apart. It prints the raw `usage` and prices
the run both ways rather than picking the flattering reading.

Step 2 answers the questions a caliber probe cannot: does the model speak the
action protocol at all, does `usage` come back on a real episode, and does the
number in the report match the provider's page.

**The ticket you debug on is a pilot sample.** If `cs-order-status` is used in
step 2 and then included in the formal ten, the probe names it (`[pilot]`) and
reports the paired gain both with and without it. That does not remove the bias —
you have already looked at that ticket's failures — it makes the choice explicit
instead of invisible. Pick one of the two numbers and say which.

`--max-calls` is the cap to trust: it counts *requests*, including the ones that
failed. A 429 or a timeout still consumed a call, and on a timeout the provider
may have executed it. `--max-tokens` is a heuristic estimate and is documented as
such; the report prints how far it drifts from the provider's own count and warns
when it undercounts. `--max-usd` is the one that matches the thing you actually
agreed to, and it is the only cap that survives the estimator being wrong — with
one exception it states rather than hides: a reservation written by a version of
this file that had no money field carries no rate, so it is priced at **today's**
rate and reported as repriced, because counting it as $0 would hand the cap room
it never had.

### Where this stands

**Two paired runs against a real model have happened**, both on 2026-10-28 with
`deepseek-flash` at `api.deepseek.com` (requested and served agree), both arms,
`k=1`, all tickets measured:

```
                          H_0    H_evo   gain
ten hand-written (89d4b4)  0.40   0.60   +0.20   k=1, n=10 (n=9 without the pilot: 0.33 -> 0.56)
forced split    (8cb8cb)   0.67   1.00   +0.33   k=1, n=9
forced split    (dfb8d6)   0.62   1.00   +0.38   k=2, n=8
```

The `k=2` run is the one that says what the difference *is*. Every ticket behaved
identically in both of its trials, in both arms: the three `forced_retry` tickets
went `0/2` for `H_0` and `2/2` for `H_evo`, and the five others went `2/2` for
both. So the entire gain — on this set, with this model — is one seam:

```
           H_0 calls   H_evo calls   outcome
retry      2 per trial  4 per trial  1 extra call converts a guaranteed failure into a success
the other  6 per trial  6 per trial  identical, both arms, both trials
```

That is a narrow claim and a checkable one: `_call_with_retry` pays one extra
request and recovers a ticket that would otherwise die on a single `TRANSIENT`
error. The other three seams (argument validation, error resolution, goal
splitting) produced no measurable difference here, because the model already
covers them — which is a result about this model and these tickets, not about
the seams in general.

The `forced` split is nine tickets whose answers exist only in the backend, each
with one hazard a scaffold exists to absorb: a read that times out once, a
message that omits the order id, and a plain refund as the control. They live in
their own split, so no earlier number moved when they were added.

**The first run produced +0.10 and that number was wrong for a reason worth
recording.** Eight of ten tickets failed identically in both arms and two failed
at `steps=0`: the model answered without calling a tool. The cause was not the
model. `LLMPolicy.act` sent `system or self._system(tools)` — so the harness's
own prompt *replaced* the only place `member_id` and `customer_id` appeared,
while that same prompt said "ask the user for a missing member id". The model
obligingly asked for an id it had already been given. Both arms lost the same
points, so no score could have revealed it; the replies did. `_facing()` now
appends the session to whatever prose the harness sends, which is a fix to the
*frozen* side and therefore applies to both arms equally.

With the identity restored, both arms rise and the gap widens: 0.20/0.30 → 0.40/
0.60 on the same ten tickets. The pre-fix trials are kept under
`runs/cs/jobs/_prefix-sessionbug_*` and are **not** what the reports above
summarise — they are the evidence for the finding, not the result.

What this still does **not** establish: that self-evolution helps in general.
`+0.20` on ten tickets and `+0.33` on nine is two one-to-three-ticket moves
(`n` is small enough that one ticket is worth 0.1), on one model, one day, with
`k=1`. The honest claims are narrower and more useful: the scaffold's retry and
validation seams are what produce the difference, and the forced split shows the
difference appears only when the tickets force the tool path.

Money, four claims kept apart, per experiment:

| | `89d4b4` (ten) | `8cb8cb` (forced) |
|---|---|---|
| `confirmed` | 107 calls, in 47,348 / out 14,990 | 75 calls, in 33,548 / out 7,492 |
| `uncertain` | 2 (authorised, never settled) | 0 |
| `settled_estimated` (miss rate) | $0.0161 | $0.009527 |
| `settled_with_cache` ($0.003/M hits) | $0.0123 | $0.006818 |

Both figures include the spend of a pre-fix attempt under the same digest (55 and
30 calls respectively), because the digest does not cover the environment. Each
report states that difference on its own line rather than folding it into a
per-ticket average.

### The invoice, reconciled three times

Three reads of the provider's usage page, each cumulative for the key:

| read | ¥ | requests | tokens |
|---|---|---|---|
| after the first ten-ticket run | 0.05 | 65 | 33,829 |
| after both runs and the forced split | 0.13 | 192 | 108,582 |
| after the `k=2` runs | 0.22 | 346 | 197,024 |

The first two matched **exactly** on requests (65 = 65, 192 = 192) and, once the
off-book sources were added, on tokens too. The third read does not, and the
difference is itself informative:

| | journal | page | difference |
|---|---|---|---|
| requests | 358 reserved | 346 | **−12** |
| tokens | 175,183 settled + 1,466 diagnostic = 176,649 | 197,024 | **+20,375** |

The two halves point in opposite directions and both land in `d473db`, the run
whose settlement path was broken (F20). Its 89 reservations produced 44
settlements; the 45 unpaired ones are where 20,375 tokens (416 each, an ordinary
ticket-sized call) come from — so most of them were served after all. But 12 of
the 166 reservations added since the previous read have no billed request
behind them at all, and every candidate for those 12 is inside the same broken
run. The plain reading: a reservation is an *authorisation*, and in a run where
the charge path is broken an authorisation can be counted for a request that
never left. At `k=1`, where `charge()` never missed, the two counts matched.

That gap is not resolvable from this side. Every settlement carries the
provider's own response `id`, so a human with the dashboard's request log can
match them one by one; nothing in this repository can.

Money lands **inside** the bracket for the first time. At 7.10 CNY/USD the page
is $0.03099; the cache-aware estimate for the 309 settled calls is $0.02974 (4%
below the bill) and the miss-rate estimate is $0.04147 (25% above it). The 20,375
tokens of un-settled usage sit in the 4% gap and plausibly account for it — but
"plausibly" is the word, because their input/output split was never recorded.

No report claims a per-experiment invoice. The page is cumulative for the key, so
attributing it to one experiment would be a fabricated allocation; `report.py`
prints the account figure beside the experiment's own estimate instead, with a
`--billed-note` recording the currency and the rate used.



The earlier pilot (`9eae5b`, `cs-order-status`, 4 requests) is inside the same
journal and is named `[pilot]` by every report that includes it. Its settlements
predate the `served` and `endpoint` fields, so for that pilot both rows read
`unknown` and will keep doing so.

`python3 domains/cs/probe.py --dry-run` runs all ten tickets offline against
`ScriptedPolicy` and prints `H_0 → H_evo`. That number is **not** a model result:
it measures the scaffold against a deterministic five-rule stand-in. The probe
prints that sentence itself, at the bottom of every dry run, because the table is
otherwise very quotable.

`provider_billed_usd` is no longer `unknown` for the run above, but it is a
converted figure, not a dollar invoice — the provider bills in CNY. What is still
unmeasured: `k=2` or more trials per ticket, the generated suite against this
model, and the `test`/`ood` splits against a paid endpoint.

### The deliverable is a file, not a terminal

The probe prints its report once. That is fine for watching a run and useless as
evidence: a pasted table loses which experiment it came from, which tickets were
never measured, and whether a model or a stand-in produced it. So the numbers are
re-derived from `runs/cs/jobs/` and the spend journal:

```bash
python3 domains/cs/report.py                     # newest experiment with trials
python3 domains/cs/report.py --exp 9eae5b --price-in 0.28 --price-out 0.42 \
        --pilot cs-order-status --billed-usd <the page's number>
```

It is read-only, and it keeps four things apart that one "cost" line would merge:
`confirmed` usage, `uncertain` reservations charged at a bound, `reserved_usd`
(the cap's own unit), and `settled_estimated` (provider counters × configured
prices). It also prints the **address that answered**. A local stub returns a
`model` field exactly like a provider, so the served id cannot tell a rehearsal
from a measurement — the hostname is the one recorded fact that can, and a
loopback address puts a warning above the table saying nothing in the file is a
model result. `finish.py` runs the whole sequence (caliber → smoke → ten →
report) and stops at the first non-zero exit rather than retrying with a bigger
number.

## The evolvable object

`harness/` — three files (`agent.py`, `prompts.py`, `__init__.py`). Everything
outside it is frozen: the world, the verifier, the runner, and crucially the
policy.

`agent.py` stages the loop around **four named seams**, one per mechanism the
user asked for. As shipped (`H_0`) every seam is naive:

```python
_before_call     # 参数校验   -- trusts the planner's arguments
_call_with_retry # 工具调用   -- one attempt, no retry
_on_error        # 异常处理   -- gives up on the first error
_split_goals     # 任务分解   -- treats the message as one goal
```

Because the seams are named, `component_signals` in `adapter.py` can classify a
diff onto `control_flow` / `config` / `prompt` without guessing, and the analyst
and history can attribute a gain to the mechanism that produced it.

## The eight candidates

`fake_llm.py` authors one edit per candidate, keyed by `(round, variant)`. Four
are real improvements on four different seams; four exist to show Algorithm 2
refusing different kinds of bad candidate.

| candidate | seam | outcome | decided by |
|---|---|---|---|
| `r0A` validate args, ask when missing | `_before_call` | **ACCEPTED**, S 0.40 → 0.50 | gain > `delta`, cost rule satisfied |
| `r0B` cap the loop at `MAX_STEPS = 1` | `_call_with_retry` | **REJECTED**, S = 0.30 | noise-adjusted floor `S' ≥ S* − delta` |
| `r1A` route `INVALID_STATE` on the hint | `_on_error` | **ACCEPTED**, S 0.50 → 0.80 | one edit, three tickets |
| `r1B` hard-code a `KNOWN_ORDERS` table | `_on_error` | **`critic_reject`**, never evaluated | `\bO100[0-9]\b` in the harness |
| `r2A` retry `TRANSIENT` twice | `_call_with_retry` | **ACCEPTED**, S 0.80 → 0.90 | gain > `delta` |
| `r2B` ask for conclusion-first replies | `prompt` | **REJECTED** | cost rule: gain is `+0.0000` — the scripted brain does not read prompts |
| `r3A` split a multi-goal message | `_split_goals` | **ACCEPTED**, S 0.90 → 1.00 | gain > `delta` |
| `r3B` `TOKENS_PER_STEP` 120 → 140 | `config` | **REJECTED** | cost rule: shaped `-0.5970 <= 0` — paid more, gained nothing |

`r1B` is the interesting refusal: it is a *genuine* speed-up for the one order it
hard-codes, and the leakage screen catches it before a single trial is spent.
`r2B` is the honest limitation of a scripted brain, and the run says so out loud
instead of pretending the prompt mattered.

## What is frozen, and why it matters

The policy is `policy.py` — a deterministic script that only ever replies with a
tool call or a final message, and is deliberately naive (no validation, no retry,
no decomposition, gives up on refusals). It is frozen because RRSI's whole claim
is that the **scaffold** improves while the model does not. If the policy could
also change, a score gain would not tell you which half moved.

That has one honest consequence: **prompt edits are inert in the default
configuration**, exactly as `r2B` demonstrates. To make prompts live, swap in a
real model behind the same protocol:

```bash
export RRSI_CS_POLICY=llm
export RRSI_BACKEND=openai RRSI_BASE_URL=... RRSI_API_KEY=... RRSI_SEARCH_MODEL=...
python3 rrsi.py --domain cs baseline
```

### Pointing it at a real endpoint

Three variables, and `RRSI_SEARCH_MODEL` wins over every configured model id, so
one export moves the whole probe:

| variable | what it is | if unset |
|---|---|---|
| `RRSI_BACKEND` | `openai` (any `/chat/completions`) or `vertex` | auto-detected from the other two |
| `RRSI_BASE_URL` / `RRSI_API_KEY` | the endpoint and its key. Plural `_URLS` / `_KEYS` are comma-separated and **rotated on failure**, index-matched | — |
| `RRSI_SEARCH_MODEL` | the model id **the provider** uses | the role's configured id |

```bash
# a hosted provider (DeepSeek, Qwen, GLM, Kimi, OpenAI, a gateway...)
export RRSI_BACKEND=openai RRSI_API_KEY=sk-...
export RRSI_BASE_URL=https://api.deepseek.com/v1
export RRSI_SEARCH_MODEL=deepseek-chat

# or a model on this machine -- real weights, no bill. The probe will print the
# loopback warning, because a local stub returns a `model` field too and the
# record cannot tell them apart; that is a limit of the evidence, not a bug.
export RRSI_BACKEND=openai RRSI_API_KEY=EMPTY
export RRSI_BASE_URL=http://127.0.0.1:11434/v1 RRSI_SEARCH_MODEL=qwen2.5:7b
```

Verify before spending anything — this lists what the endpoint says it serves:

```bash
python3 -m rrsi.llm --models          # endpoints: [] means unconfigured
```

`_chat_url` accepts a base with or without `/v1` and does not double the suffix,
so `https://host`, `https://host/v1` and the full `.../v1/chat/completions` are all
valid. Then take the two prices off the provider's pricing page — `--price-in`
and `--price-out` in USD per **1M** tokens, and they must be for the id that
actually answers, not the one you asked for.

`policy.LLMPolicy` implements the same `act` / `compose` surface via
`rrsi.llm.generate`, so nothing in `harness/` or `adapter.py` changes. The chain
is verified without a key, and the cost is measured without a call:

```bash
python3 tests/test_cs_llm_policy.py    # model decision -> tool call -> state -> reply
python3 domains/cs/cost_probe.py       # tokens per ticket, measured not guessed
```

`cost_probe.py` builds the exact prompts the paid path would send and hands the
turn to the scripted brain instead of the network. The agent side of a full run
is a few cents; the search roles are the larger half and are reported as call
counts rather than tokens.

Do not start a paid run expecting a particular number. Read
[`AUDIT.md`](AUDIT.md) first: it lists the three blockers that would have made a
paid run score 0 for reasons unrelated to the harness, the grader weakness that
a hallucinating model would have exploited, and the one comparison actually worth
paying for (`H_0` vs evolved `H_4`, both under `LLMPolicy`).

## How the business state is simulated

`world.py` is a small in-memory backend with a fixed clock (`2026-10-26`) and a
policy the tickets are calibrated against: `NO_REASON_DAYS = 7`,
`QUALITY_DAYS = 15`. Seven seeded orders and two members, and three KB articles.

Every tool returns either

```python
{"ok": True,  "data": ...}
{"ok": False, "code": "VALIDATION" | "NOT_FOUND" | "INVALID_STATE" | "TRANSIENT",
              "message": ..., "hint": {...}}
```

The `hint` is the whole design. A refusal is not a dead end but a structured
description of what to do instead:

```python
{"hint": {"alternative": "cancel_order"}}                    # not shipped yet
{"hint": {"alternative": "search_kb", "explain": "无理由"}}   # past the window
{"hint": {"alternative": "get_refund", "refund_id": "R5001"}} # already exists
```

So `_on_error` has something concrete to route on, and the difference between
`H_0` ("give up") and `r1A` ("read the hint") is a real engineering decision
rather than a prompt tweak. `World` also records an `audit` list of
`(tool, args, ok, code)`, which is what `wrong_tool_rate` is computed from and
what `render_trace` replays for the analyst — the failure evidence the search
loop reasons over is the actual call log, not a summary of the reply.

`World(flaky={"create_refund": 1})` makes the first call to a tool return
`TRANSIENT` once, which is how `cs-retry-flaky` is built. `TRANSIENT` is excluded
from `wrong_tool_rate` on purpose: retrying it is correct behaviour, not a wrong
tool call, and scoring it as one would make `r2A` look like a regression.

## Non-compensatory guards

Two `Domain.guards` entries, checked after the numeric rules in `selection.py`:

```python
max_wrong_tool_rise = 0.10    # 错误工具调用率 may not rise more than 0.10
max_turn_rise      = 1.50    # 平均交互轮数 may not rise more than 1.5
```

These are what stop a harness from buying success with the other three metrics —
keeping every ticket but asking the user four questions each, or brute-forcing
tool calls until one lands. They are hard failures, not penalties: a candidate
that trips one is inadmissible regardless of its `S`.

## The seven steps, and the artifact each one leaves

`Run.round(t)` in `rrsi/loop.py`:

| step | call | artifact under `runs/cs/` |
|---|---|---|
| 1 `F_t ← Analyze(H_t, D)` | `analyst.analyze` → `digester.digest_task` | `r<t>/analysis/report.json`, `analysis/digests/*.json` |
| 2 `b_t` | `schedule.edit_budget` | logged; `r<t>/directives.json` |
| 3 `σ_t, T_t, U_t, E_t, B_t` | `history.stall_flag / exploration / prune_set` | `directives.json` |
| 4 draft `m` candidates | `propose.propose` + `critic.review` + `domain.smoke` | `r<t>/<V>/proposal.json`, `diff.patch`, `critic.json`, `smoke.json` |
| 5 `Evaluate(H', D, k)` | `evaluate.evaluate` → `domain.run/score` | `jobs/<job>/<ticket>/t<j>.json` |
| 6 admissibility + argmax | `selection.select_round` | `r<t>/decisions.json` |
| 7 `H_{t+1}` | `gitops.fast_forward` | `frontier.json`, `history.jsonl`, branch `evolve/cs` |

## Inspecting a finished run

```bash
python3 rrsi.py --domain cs status             # frontier, b_t schedule, history
git log --oneline evolve/cs                    # each incumbent is a commit
git diff <H_0>..evolve/cs -- domains/cs/harness
cat runs/cs/r1/decisions.json                  # acceptance reasons, verbatim
cat runs/cs/jobs/r1A/cs-refund-expired/t0.json # one trial, with its call audit
```

A trial record is self-contained enough to argue with:

```json
{"task_id": "cs-refund-expired", "ok": false, "turns": 0, "tokens": 300,
 "audit": [{"tool": "get_order", "ok": true, "code": null},
           {"tool": "create_refund", "ok": false, "code": "INVALID_STATE"}],
 "reason": "...", "answer": "抱歉，无法为您办理退款。"}
```

`rrsi.py --domain cs readjudicate --t <t>` re-applies Algorithm 2 to the stored
trials of one round without re-running anything — verified to reproduce
`r3/decisions.json` byte for byte — so the selection rules can be audited after
the fact. It only accepts the latest round in the frontier; earlier rounds have
to be trimmed first, because every later `S*` was measured against that round's
outcome. `reevaluate --t <t>` is the other direction: it re-measures a round's
trials after an infrastructure failure, reusing the resume-safe trial files.

## How the search roles are faked

Same mechanism as `domains/mock`: `fake_llm.install()` rebinds `generate` in
`rrsi.propose`, `rrsi.analyst`, `rrsi.digester`, `rrsi.critic`. Nothing under
`rrsi/` is modified. Scripts are stateless — the turn is recovered by counting
the `[you]` markers already in the prompt transcript, so a retried call replays
the same step instead of drifting — and each edit is asserted against the live
harness source before use, so a script that has drifted fails loudly rather than
spinning the 40-turn action loop.

## What this proves, and what it does not

It proves the domain is real in the parts that matter for the claim: the agent
acts on a stateful backend through eight tools, refusals carry structured hints,
four distinct mechanisms each flip their own tickets, the four metrics are
computed from the actual call audit, two non-compensatory guards constrain the
search, and the leakage screen stops a memorising candidate before evaluation.
With the generated suite it also shows the four mechanisms reproducing on forty
unseen instances of ten families, and it locates the boundary of that fix at
`refund_two_orders`.

It does not prove RRSI on this domain with a real model. The policy is scripted,
so prompt-level evolution is inert by construction; the eight candidates are
authored, not proposed; the ticket families and those candidates come from the
same head, so `dev` and `test` are not independent of the hypothesis; and on a
deterministic brain `k` only duplicates work. The one number worth paying for is
H_0 versus H_evo under a real model — see [`AUDIT.md`](AUDIT.md), F9: set
`RRSI_CS_POLICY=llm` (so prompts become live), drop the `fake_llm` install, and
run the same four splits — the harness, the world, the verifier, the guards and
the split discipline all carry over unchanged.
