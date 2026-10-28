# Pre-flight audit — before spending a single token

Scope: `policy.py` (the `LLMPolicy` path), `adapter.py` (the trial contract),
`tasks.py` (the graders), and the `rrsi.llm` boundary they both depend on.
Question asked: *would a paid run fail for reasons that have nothing to do with
the harness?*

Three of the findings below are blockers — with them in place the LLM path
scores 0 on every ticket and looks exactly like a bad harness. All three are
fixed and pinned by tests. Nothing here required an API call: the whole audit
runs against a fake `/chat/completions` endpoint.

```bash
python3 tests/test_cs_llm_policy.py     # 37 checks, no key, no network
python3 domains/cs/cost_probe.py        # what a run would cost, measured
```

## Found and fixed

### F1 — the action protocol was unreachable (blocker)

`LLMPolicy` defines its JSON contract inside `_system()`, but `act()` reads
`system or self._system(tools)`, and the only caller — the harness — always
passes a system prompt built from `harness/prompts.py`, which never mentioned
`{"tool": …}` or `{"final": …}`. Combined with `json_only=True` (which appends
"reply with one JSON object" and nothing about keys), a real model would have
been asked for an object whose schema it was never told.

Predicted outcome: prose or invented keys → `json.loads` fails → every ticket
returns `{"final": "抱歉，我暂时无法处理。"}` → **S = 0**, at cost.

Fixed by moving the protocol into `prompts.py`, which is where model-facing text
belongs — it is also part of the evolvable surface, so the contract itself
becomes something the search can edit. `_system()` stays as the fallback for
callers that drive the policy without a harness (tests, the cost probe).

Pinned by `test_system_prompt_carries_the_action_protocol`.

### F2 — `self.tools` did not exist (blocker, latent)

`act()` did `tools = tools or self.tools`; `__init__` never set `self.tools`.
The harness always passes `tools`, so the main path never hit it — it would have
surfaced in a hand-written probe or a second caller, as an `AttributeError`
inside the episode, i.e. indistinguishable from a harness crash. Now `tools or []`.

### F3 — a real bill was invisible (blocker for the cost metric)

`Episode.tokens` is computed *inside the harness* from `TOKENS_PER_STEP` and
`TOKENS_PER_CALL` — the harness's own declared budget. With a scripted brain
that is a fair proxy. With a real model it is fiction, so the 成本 metric would
have compared fiction, and the L1 cost rule would have been reasoning about
numbers nobody was billed.

Fixed in three layers, deliberately kept apart:

* `rrsi.llm.last_usage()` reports the endpoint's own `usage` for the last call
  on this thread (thread-local, so `eval_parallel > 1` stays correct).
* `LLMPolicy.spent` accumulates input / output / calls across an episode.
* `adapter.score` reports them as `cost_real_input`, `cost_real_output`,
  `cost_real_tokens`, `llm_calls` — **separate from `C`**, not merged into it.

Keeping them separate matters twice: a scripted run and a paid run stay
comparable on `C`, and a harness cannot hide the real bill by editing its own
`TOKENS_PER_*` constants.

### F4 — failures were misattributed to the harness

Every exception during an episode was recorded as `reason="harness raised"`. An
expired key, a 429, or a wrong `RRSI_BASE_URL` would therefore read as a harness
regression on a paid run — the most expensive possible misdiagnosis.

`policy.PolicyError` now wraps transport/parse failures, and the adapter records
those trials as `"policy raised"` with the exception type in `error`.

### F5 — an untrusted reply could crash the world

`act()` returned whatever dict the model produced. `{"tool": "get_order",
"args": "O1001"}` — a string where an object was expected — reached
`world.call(tool, "O1001")` and then `args.get(...)`, raising `AttributeError`
inside the *world*, i.e. again a harness-looking crash.

`_parse()` now treats a model reply as untrusted input: non-object `args` are
salvaged into `{"order_id": …}` when the tool name ends in `_order` and otherwise
become `{}`; a non-dict top level degrades to a final answer; every degradation
increments `degraded`, which is recorded per trial as `degraded_replies`. A
silent fallback that nobody counts would hide a model that cannot follow the
protocol.

### F6 — temperature was unset

Two trials of the same harness could differ for reasons unrelated to the
harness, and Δ = 0.02 cannot absorb that at ten tickets. `LLMPolicy` now pins
`temperature=0.0`, and the request is asserted by test.

### F7 — the graders could be satisfied without doing the work

The scripted brain never hallucinates, so this class of bug was invisible until
a real model was in front of it. Three problems:

* `_c_order_status`, `_c_member`, `_c_kb` checked only the reply text. A model
  can produce `已签收` / `金卡 9折` / `7天` from memory.
* `_c_duplicate` accepted any text containing `已有退款单` without `抱歉` — and
  the blocking error's own message contains that phrase, so an apology that
  quotes it was the discriminator, which is fragile.
* Prescribing a route is the opposite error: `cs-order-clarify` deliberately
  omits the order id, and a real model will reach for `list_orders(customer_id)`
  — a *better* answer than `get_order(order_id=None)`. A check that demands
  `get_order` would fail it.

Rule adopted: **assert world state wherever state can prove the action** (a
refund row exists, an order is cancelled, a voucher was issued), and **require a
grounded call only where text is the only evidence** (status, tier, policy).
`_c_order_status` accepts either `get_order` or `list_orders`; `_c_duplicate`
requires the real id `R5001`, which a reply written from memory cannot know.

Verified adversarially by `test_a_reply_without_a_call_cannot_pass` (ten
hand-written tickets) and by `test_success_does_not_depend_on_prose` (all thirty
generated dev tickets): a policy that calls nothing and returns one string
containing every phrase the graders look for scores **0**. Before this change it
would have scored 1/10 on the old set, and 4/10 against the pre-hardening
text-only checks.

The scripted trajectory is unchanged by the hardening — still 4/10, 16 calls,
`wrong_tool_rate` 0.25, because the passing tickets were already state-verified.

### F8 — a dirty harness was silently ignored

Candidates are checked out from a commit, so uncommitted edits to
`domains/cs/harness` are never evaluated; the demo would cheerfully report the
previous commit's score. `run_demo.ensure_repo()` now refuses to start and lists
the dirty files. This is the failure mode most likely to waste a paid run: you
fix something, see no change, and conclude the fix did nothing.

## Found and left open, deliberately

### F9 — at `H_0` the harness, not the model, decides whether the episode continues

`_on_error` returns `{"action": "give_up"}` and `_before_call` returns `None`, so
a failed call ends the episode *regardless of what the model would do next*.

Consequence for the step-2 experiment: comparing `ScriptedPolicy` against
`LLMPolicy` at fixed `H_0` has nearly the same ceiling for both (the four easy
tickets). The only upside available to the model is finding a route the script
cannot — realistically `list_orders` on `cs-order-clarify`, i.e. 4/10 → 5/10.
That is a real signal, but a thin one.

The informative comparison is `LLMPolicy` on `H_0` versus `LLMPolicy` on the
evolved `H_4` (branch `evolve/cs`, already built offline). That is exactly the
RRSI claim — a scaffold evolved against a stand-in transfers to a real model —
and it needs no new code, only the key.

### F10 — two sources of final text

When the model chooses to finish, `step["final"]` is used verbatim. When the loop
ends via an error or `MAX_STEPS`, `policy.compose()` renders frozen wording from
the last tool result. So some answers are model prose and some are template, and
which one you get depends on the exit path. Frozen by design ("the harness can
change which results it obtains, never how they are phrased"), but a reader
comparing two runs should know it.

### F11 — cost shape

Measured, not guessed (`cost_probe.py`): 21 model decisions for one pass over
the ten tickets, ~8.8k input tokens, with **~376 tokens of system prompt per
decision** because the contract and tool list are re-sent every turn. One full
evaluation is ~17.6k in / ~1.7k out at `k=2`; the extrapolated agent side of a
complete run (1 baseline + 4 rounds × 2 candidates) is ~158k in / ~15k out —
single-digit cents at current prices. The search side (proposer, critic, analyst
reading harness source and traces) is larger and is *not* modelled here.

Prompt caching would cut the repeated system block substantially. It is not
implemented because it needs a provider-specific field; `rrsi.llm` already has
`cache_prefix` for the search roles, which is where most of the tokens go.

### F12 — the spend limit was a printout, not a limit (blocker for a paid run)

The probe is supposed to be capped. Before it was written, nothing in the paid
path enforced a cap at all, and three separate mechanisms would have defeated a
naive one:

1. **There was no budget object.** `LLMPolicy.act` called `llm.generate(...)`
   directly. A `--max-calls` flag that is only compared after the fact is a
   warning, not a limit.
2. **The retry loop swallowed any exception a guard would raise.** `generate`
   wraps each attempt in `except Exception` to rotate endpoints. A guard that
   refuses by raising would be read as "this endpoint failed", and retried —
   six times by default, i.e. six times the reported cost.
3. **A stop became evidence.** `Domain.run` catches `Exception` to record a
   crashed harness as a ticket scoring 0. A budget stop written to disk that way
   is worse than a lost run: the report gains a fabricated 0, and the next run
   finds the file, calls it resume-safe, and never measures the ticket.

Fixed: `rrsi.llm` gained `BudgetExceeded` and `set_guard(fn)`, consulted
**before** the request and **outside** the retry `try`; `LLMPolicy` defaults to
`retries=1` and a 512-token action budget; `adapter.run` re-raises a spend stop
instead of writing it, and carries the partial bill out on the exception so an
aborted run still reports what it really spent.

Evidence: `tests/test_cs_probe_budget.py`, 269 checks against a request-counting
fake endpoint. The load-bearing ones are `a refused attempt sends nothing`
(0 requests), `the guard is consulted exactly once, not six times`, `one token
short refuses before sending`, and `no trial file was written for the
interrupted ticket`. The unit that matters here is "how many HTTP requests left
the process"; any weaker assertion would pass on the broken version too.

The same file also runs the **paid path end to end against localhost**: a real
HTTP client, real `usage`, the real report, `--confirm` and the guard installed.
It bills exactly what the endpoint reported (`in 1,800 out 40` from two calls
the fake endpoint priced at 900/20), refuses to re-send on an identical repeat
(and says the trial was reused), and measures again when only the model name
changes — because a trial file is keyed by harness, tickets *and* model, so a
second provider cannot inherit the first one's numbers.

### F13 — failures were reported as the agent's own reply

Every legacy grader returned `ep.answer[:160]` as its detail, so four different
root causes (missing parameter, wrong route, unreached policy, unretried
timeout) all arrived in the report as `抱歉，暂时无法处理您的请求：…`. Two
consumers were misled by that: the analyst, which reads these strings to decide
what to edit, and the probe's failure histogram, which is one of the six metrics
the probe exists to produce.

Fixed: each grader now accumulates the violated *criteria* and returns them
joined (`no order lookup: the reply was written without the backend`;
`goal 2 not done: no voucher issued`). Pass/fail is unchanged, so no historical
trajectory moves; only the text written into new trials is different. The probe
now counts criteria rather than first-clauses, which turns the histogram into a
to-do list.

### F14 — the cap was per process, not per experiment

`--max-calls 40` created a fresh counter in `main()`. Stop the probe and start it
again, and the same 40 were authorised again — so a "hard limit" meant "hard
limit per crash", and a run that kept hitting a 429 could spend without bound by
being restarted. This is the one boundary of the three that was actually broken.

Fixed with `runs/cs/probe_spend.jsonl`: an append-only journal where each request
is **reserved before it is sent** and settled with the provider's usage
afterwards. Counters start from the journal, so a resume has less budget left
rather than a new allowance; `--reset-spend` is the only way to get a fresh one
and it prints what it is ignoring. A torn last line is **charged, not skipped**:
that request was very likely sent, so dropping it would be the one direction that
loosens the cap. It is costed at a stated bound (the largest request this run
could send: estimated input + full `max_tokens`), in tokens *and* in dollars, and
a `seal` record then states that cost on the record so a later reader sums a fact
instead of re-deriving a guess — and cannot charge it twice.

The three questions, answered against the code rather than the intent:

| question | answer | evidence |
|---|---|---|
| input+output, or one side? | both: `est_in + est_out`, where `est_out` is `max_tokens` per call | `the token cap counts input and output together` — a prompt that fits in `pin+100` is still refused, because the 512-token output ceiling does not |
| one budget or one per arm/ticket? | one `Ledger` for the whole experiment; both arms draw from it | `test_a_restarted_run_cannot_buy_a_second_budget` and the abort scenario: `--max-calls 3` stops the run after three calls, not three per arm |
| counted after a restart? | yes, from the journal | `the journal restores spend across processes`, plus the end-to-end run where an identical second invocation exits 3 with zero requests |

Two limits of that guarantee, stated rather than implied:

* the journal is keyed by **experiment** (tickets × model × temperature × k). A
  different experiment gets its own allowance, which is the only sane reading of
  "authorise this probe", but it means two *different* runs can each spend their
  own cap. The report prints the journal-wide total beside it so the number is
  never hidden;
* reservation is pessimistic: a call that was cut off mid-flight is charged its
  full `max_tokens` on the next run even though it may have produced nothing.

### F15 — the token cap was not a money cap

`--max-tokens` looks like a budget and reads like a budget, but it is a count.
`--price-in` / `--price-out` existed only to print `~$x` **after** the run: the
report could tell you what you had spent and had no way to refuse the next
request on that basis. Two consequences, both of which only appear when the
prices are not what the estimate assumed:

* the same 120k-token ceiling covers different bills depending on the
  input/output split, because input and output are priced at different rates;
* the whole safety of the token cap rests on `est_in` not undercounting, and the
  one real measurement available says it is 14% *conservative* — one sample, at
  one prompt shape, is not a guarantee.

Fixed with `--max-usd`, checked in `Ledger.guard` alongside the other two limits,
priced at the same worst case (input estimate + full `max_tokens` of output), and
carried across restarts. The journal writes the dollar estimate **per reserve**
rather than recomputing it on resume: the price a call was authorised under is
not necessarily the price the next process would assume, and recomputing
yesterday's tokens at today's price would silently move a cap an operator had
already agreed to. Tests: `a money cap is a cap not a readout`,
`the money cap survives a restart` (including "a changed price does not rewrite
past spend"), `a money cap without a price is refused`.

`--price-in/--price-out` without `--max-usd` still works, and now says out loud
that it prices the run rather than limiting it. A cap that cannot be evaluated
is not a cap, so `--max-usd` without a price exits 3 before anything loads.

The report then keeps **three** money claims apart, because they are computed
from different inputs and only the last one is an invoice:

| line | inputs | could be wrong because |
|---|---|---|
| `reserved_usd` | est. input + full `max_tokens`, at the configured prices | the estimator, the output ceiling, the price |
| `settled_estimated` | provider token counts × configured prices | the price, an unmodelled cache discount, reasoning billed separately |
| `provider_billed_usd` | the provider's page | nothing — it *is* the bill, or it is `unknown` |

`--billed-usd` turns the third line from `unknown` into a difference against the
second. Without it the report prints `unknown` and says so; substituting the
estimate would be the one error that looks like a fact.

### Two ways the cap could still overspend, and what is done about each

**A duplicate start.** Two probes on the same experiment both read the journal,
both see the same spent total, and both conclude the whole cap is theirs — a cap
per process reached by a different route than the restart bug. Re-reading the
journal before every request is necessary and not sufficient: it shrinks the
window from one run to one request, and an append-only counter is still not
atomic. So the window is closed by the operating system: `_ProcLock` takes an
exclusive `msvcrt.locking` / `fcntl.flock` on the journal for the whole process
lifetime, and a second probe is **refused at startup with exit 3, before it can
spend**. Unlike a lock *file*, this has no lifetime problem — the kernel releases
it when the process dies, so `kill -9` cannot wedge the next run and a stale file
is harmless, because holding it is what matters, not existing.

The residual is stated rather than hidden: this is correct for exactly one
process on one host. The lock is advisory (a program that does not use this code
will not respect it) and `msvcrt`/`flock` over an NFS/SMB share is not reliable
mutual exclusion; multi-host would need a lease in a real database.

**A torn journal line.** Every write is one complete line followed by `fsync`, so
an append cannot damage an earlier line — but a process killed mid-write leaves a
half line at the tail. Skipping it would be the one direction that *loosens* the
cap: that request was very likely sent. So a bad line at the end of the file is
costed at a **stated bound** — the largest prompt this run could send plus a full
`max_tokens`, in tokens and in dollars, not just one call's worth of quota — and
then sealed, once. If no provable bound exists the state is `unbounded` and the
run refuses to start rather than inventing one. A bad line *not* at the end
cannot come from a crash, so it is `corrupt` and also refuses: an unexplained
line means somebody edited the file.

**A cache that could beat the disk.** The ledger used to take `max(memory, disk)`
on every refresh, which handles monotonic growth and nothing else — a record
deleted or edited *downward* would have been papered over by whichever number was
larger. `refresh()` now adopts the journal wholesale and treats a **shrink** as a
fault (`LedgerCorrupt`): fewer calls, reservations or tokens than this process
already wrote means history was lost, and a budget that loses history is not a
cap. `LedgerCorrupt` lives in `policy.py` so that it survives `act()`'s exception
wrapping — recorded as "the policy raised", a corrupt ledger would look like an
endpoint problem and be retried on the next ticket.

### Which model answered is a different question from which model you asked for

The probe printed `model: deepseek-flash` because that is what was configured. A
compatible endpoint can serve an alias, pin another version, or route by load,
and every per-token price quoted for the run belongs to the model that actually
answered. `response.model` — read off the reply body, no dashboard needed — is
now recorded per episode and printed beside the requested id:

```
served model: someone-elses-model  (requested deepseek-flash)
  ! the endpoint did not serve the id that was requested. ...
```

Four fields, one row per call, because the useful reconciliation is per request
rather than per run (`policy_tokens.evidence`, carried onto the journal's settle
lines):

| field | what it can prove |
|---|---|
| `requested` | the id this call asked for |
| `served` | the endpoint's `model` field — its claim about its own id |
| `id` | the response id, to match against a provider-side request log |
| `finish` / `fp` | why it stopped; `system_fingerprint` when the provider uses one |
| `usage_raw` | the `usage` object verbatim, including fields this code does not read |

Three limits stated rather than implied:

* `served` never falls back. A reply without `model` leaves the key absent and
  the report says "an assumption, not an observation"; inheriting the previous
  call's id would be the same error as echoing the configured one.
* `usage_raw` exists because `last_usage()` maps known fields and drops the rest.
  "The provider never reported reasoning tokens" and "the provider reported them
  under a name we do not read" would otherwise look identical.
* even an exact match proves only what the interface declares about its own id.
  The deployment behind it, its price and the final bill are separate facts,
  settled by the provider's page — not by this field.

`tests/test_llm_backend.py` also asserts the meta is cleared per call, so a reply
that omits the field cannot inherit the previous call's model.

### `domains/cs/caliber.py` — an interface observation, not a conclusion

Two requests, bounded at 3 calls, that turn the remaining unknowns into
observations:

1. **Where reasoning tokens live.** `completion_tokens` and
   `completion_tokens_details.reasoning_tokens` are reported side by side and the
   API never says whether the second is inside the first. The probe asks a
   question with a long derivation and a two-token answer, so the two readings
   ("completion − visible ≈ reasoning" vs "≈ 0") are an order of magnitude apart
   and a rough tokenizer can still separate them.

   But `T_completion − T_visible ≠ T_reasoning`: visible characters are not
   tokens, hidden and format tokens sit in the gap, and a provider may bill
   reasoning on a line of its own whatever `completion_tokens` does. So
   `classify()` returns a **lean** — `leans_inside` / `leans_outside` /
   `unconfirmed` / `unreported` — and the output says "an interface observation,
   not a proof". Only the provider's page turns a lean into a fact.
2. **Whether prefix caching is reported.** The same system block twice: if
   `cached_tokens` never appears, every cache saving in the budget is a hope.
   Cached tokens are recorded beside `prompt_tokens` and **never subtracted** from
   it — the discount rate is the provider's rule, not an arithmetic fact.

It prints the raw `usage` object verbatim and prices both readings rather than
picking the flattering one; when the page matches neither, the instruction is to
call the price unresolved rather than adjust it until it fits.

### The estimate is not the invoice

`est_tokens` is a heuristic (CJK as 1 token/char, ASCII at 3.5 chars/token) and
`est_out` is a ceiling, not a forecast. The probe now reports the ratio the
provider itself implies — `input: est 2,501 -> charged 5,400` — and warns when
the estimate *undercounts*, because that is the direction in which the token cap
silently loosens. Two consequences worth knowing before a paid run:

* the pre-flight floor check is only as good as that heuristic, so a badly wrong
  estimate shows up in the run, not before it;
* the call cap is unaffected by any of this, which is why it is the one to trust.

`usage` is also where cache hits and reasoning tokens live. Both are carried
through when a provider reports them (`cached`, `reasoning`) and absent when it
does not — absent is not zero, and defaulting it to zero would claim a cache was
checked and missed. None of it is an invoice: the probe says so in the report,
and the only reconciliation that counts is the provider's own usage page.

### Reserve is not settle, and a failure is not a discount

The journal records two events per request, and the gap between them is a real
state rather than a bookkeeping detail:

* `reserve` — written and flushed **before** the request goes out. It means "this
  may have reached the provider";
* `settle` — written when `usage` comes back. It means "the provider told us what
  it cost".

A timeout, a crash, or a provider that returns no `usage` leaves a reserve with
no settle. That call is neither a confirmed bill nor free: the provider may have
executed it (a client-side timeout is not a cancellation). So it is counted
against the cap at its estimate, reported as a separate quantity
(`N reservation(s) with no usage returned`), and never averaged into a
per-ticket cost as if it were zero. `tests/test_cs_probe_budget.py` asserts all
three: the failed attempt is charged, the journal separates the two events, and
a restart counts the reservation without claiming it was billed.

The same logic is why `--max-calls` counts *requests* rather than successes. It
is the one cap that is exact: it does not depend on a tokenizer, a heuristic, or
a provider's reporting, and a 429 cannot buy a retry slot because `retries=1`.

### F16 — a reservation written before money existed was counted as free

Found by auditing the real journal rather than the code: the four pilot reserve
records have `est_in`, `est_out` and no `usd` at all, because they were written by
a version of `probe.py` that had no money field. Every later reader summed
`rec.get("usd") or 0`, so those four calls priced at **$0.00** — and a resume with
`--max-usd` would have concluded that nothing had been spent and handed the whole
cap to a second run.

This is the one direction a budget must never fail in, and no test caught it
because every test writes its journal with the current code. Fixed in two places
with one rule: `snapshot` counts reservations that carry no rate (`unpriced`,
`unpriced_in`, `unpriced_out`), and `_apply` prices them at **today's** rate into
the cap, flagging the result as repriced. The report says the number is a floor,
not history — a record with no rate cannot be honestly reconstructed, and
pretending otherwise would just be a different fabrication.

Measured on the real journal: 1,762 in + 2,048 out → $0.001354 at $0.28/$0.42,
against $0.00 before. Test: `a reservation written before money existed is not
free`, which also asserts that a record *with* a rate is never repriced.

### F17 — two safety mechanisms were asserted but only tested in-process

Two claims had the shape "the code says so, and the test agrees because the test
uses the same process":

* **The OS lock.** The test built two `_ProcLock` objects in one interpreter. That
  is not the failure being prevented; the failure is two *processes*. Nor did
  anything check the claim that `kill -9` suffers no stale-lock problem, which is
  the entire reason this is not a lock file.
* **The caliber journal key.** `caliber.py` keyed its spend records by
  `HHMMSS`, so every re-run of the same command got a fresh two-call allowance —
  the restart bug in miniature, inside the file whose job is to measure cost.

Fixed by testing what is claimed: the lock tests now spawn real interpreters (one
holds, one is refused with exit 9 and zero requests, the holder is SIGKILL'd and
the journal must be acquirable again), and both clean and exception exits are
checked the same way. `_lock_kind()` reports which platform branch ran, and the
other branch is recorded as untested rather than implied. `caliber.py` keys its
journal by `(date, model)` and refuses a same-day re-run unless `--reset-spend`
is passed; `--max-calls` defaults to the 2 calls the measurement actually needs.

### F18 — a rehearsal was indistinguishable from a measurement

Every trial records `requested` and `served`, and the report prints both. That is
enough to catch a provider quietly serving an alias. It is not enough to catch the
other thing that can happen: the same checks run against a local stub, whose
`/v1/chat/completions` answers `{"model": "deepseek-flash", "usage": {...}}`
exactly like the provider it imitates. The served id agrees, the token counts look
plausible, `provider_billed_usd` reads `unknown` either way — and the resulting
table is a plumbing test that reads as a result. It is also how this repository
would first be *tested* end to end, so the rehearsal and the measurement would
have had the same file names and the same digest shape.

Fixed: `_call_openai` records the URL that answered in `last_meta()`, the settle
carries it as `evidence[].endpoint`, `Journal.endpoints(exp)` reads it back, and
both reports print it. `_is_loopback` classifies the host, and a loopback address
prints a warning **above** the numbers — terminal and markdown alike — saying that
no provider answered and there is no bill, and that whether a real model was
involved depends on what the operator started (a stub and a local Ollama return
the same `model` field; the record cannot tell them apart). Absent is kept
absent: the pilot's settlements predate the field, so both its rows read
`unknown`, which is the truth about a run whose address was never written down.

Evidence: `test_the_report_says_which_address_answered` — a probe run against a
loopback stub, then `report.py`: the endpoint row names `127.0.0.1:<port>`, the
warning banner is above the table, and the served id is still printed (a warning
that suppressed the observation would be its own kind of lie).

### F19 — the harness prompt declared the customer's identity away

Found by reading the replies of the first paid run, not by reading the code.

`LLMPolicy.act` chose its system message with `system or self._system(tools)`.
`_system` was the only place `customer_id` and `member_id` appeared. So the
moment the harness passed its own prose — which is exactly what the `prompt`
component of the scaffold does — that text was replaced, and the model was left
with a session it could not see, next to a rule in the same prompt saying
"不确定订单号、会员号等必要参数时，先向用户询问，不要猜测". The model did as it was
told: it asked the customer for a member id it had already been issued, the
simulated customer had no answer queued, and the ticket died at `steps=0`.

The failure is invisible from the score alone, which is why it survived a full
test suite: **both arms lose the same points**, so the paired difference looks
like a small effect (+0.10) rather than a broken environment. It also made the
first ten-ticket run understate everything.

Fixed in the frozen policy, not in the evolvable file: `_facing()` always appends
the session (and the sentence "an id in it is already known, so never ask the
user for one") to whatever prose the harness sends. A fix in `harness/` would
have had to be re-evolved into two new commits, and would have changed one arm
differently from the other; the identity is environment, not policy.

Evidence: `test_system_prompt_carries_the_action_protocol` now asserts on the
request the model actually received — the session ids are present and the
never-ask instruction is present — because the bug was in what got *sent*.
Measured effect on the paid runs: the ten hand-written tickets moved from
0.20/0.30 to 0.40/0.60 (`+0.10` → `+0.20`), and the new forced split separates
the arms at all (0.67 → 1.00) where before the fix it tied at 0.33.

### F20 — with k>1, only the first trial's calls were settled

`charge()` was called once per ticket with `trial[0]`'s usage. The guard reserves
per *request*, so a `k=2` run reserves for both trials while only the first
one's usage ever reached the journal: the rest stayed as reservations with no
settlement, charged to the cap at the worst case and reported as `uncertain`
forever. The first real `k=2` run showed it exactly — 89 reservations, 44
settlements, 45 unpaired — and the report dutifully printed `uncertain : 45` next
to a cap charge of 27,000,000 estimated tokens.

Invisible at `k=1`, where `reserved == settled` by construction, which is why
every earlier run was clean. Fixed by charging every trial in the ticket's group,
and pinned by `test_every_trial_of_a_k_run_settles_its_own_calls` (four trials,
four reservations, four settlements, `uncertain : 0`).

The same run exposed a second half in the reporter: `build()` read `trial[0]`
only, so with `k>1` the paired table and the cost table described half the
measurement and the "journal settles N but trials account for M" line blamed a
phantom aborted run. `build()` now aggregates all `k` trials, prints `2/2`
instead of a bare `ok` when a ticket was measured more than once, and counts a
ticket as solved only if every trial passed.

### A probe must not delete the thing it is measuring from

`Run.checkout` reuses one fixed worktree path per candidate and calls
`worktree remove --force` + `rmtree` before re-adding it. For the search loop that
is fine -- one candidate, one round. For the probe it is not: a resume would
destroy and rebuild a live checkout, and two probes aimed at different models
would delete each other's worktrees mid-run. `probe._worktree` therefore keys the
path on (arm, commit) and reuses it in place, and it never deletes: an incomplete
directory gets a sibling name instead. The probe's only writes under `runs/` are
trial files and the spend journal.

## What this audit does not tell you

* Whether a real model makes these mistakes, and whether fixing them moves the
  score. That needs the API.
* Whether the gain generalises. This is now measured rather than assumed
  (`scenarios.py`, `generalize.py`): the harnesses on `evolve/cs` go 0.40 → 1.00
  on dev, val and test alike, and 0.67 → 0.67 on the OOD families. Two limits
  survive that result, and neither is fixed by a bigger sample: the ticket
  families were written by the same person who wrote the candidates, so `dev` and
  `test` are not independent of the hypothesis; and a scripted brain is
  deterministic, so `k` buys no variance information.
* Whether the evolved `H_4` helps a real model. That is the one number worth
  paying for, and it is a 2×2 matrix, not a ten-round run. `probe.py` measures
  exactly that cell, paired, under a hard cap. It has now run three ways: with a
  scripted brain, once as a one-ticket pilot, and once as a ten-ticket paired run
  against `deepseek-flash` (`89d4b4`, 2026-10-28, `H_0 0.20 → H_evo 0.30`). That
  last run answers the plumbing question and **not** the effect question: eight of
  ten tickets failed identically in both arms and two failed at `steps=0`, i.e.
  the model never called a tool, so the four evolvable seams were never reached.
  The honest reading is that the tickets, against this model, do not probe the
  mechanism. A next run needs tickets whose answer is only obtainable through the
  backend, or a model that reliably calls tools — not a larger `k` on these.
  The guard is still proven by test rather than by surviving a real 429 storm.
