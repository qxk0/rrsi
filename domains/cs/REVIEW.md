# Review packet — the paid probe's safety properties

An index, not a summary: every claim points at a line in the real file and at the
test that would fail if it stopped being true. Files referenced here are attached
alongside it (`rrsi/llm.py`, `domains/cs/probe.py`, `domains/cs/policy.py`,
`domains/cs/caliber.py`, `domains/cs/report.py`, `domains/cs/finish.py`,
`tests/test_cs_probe_budget.py`, `tests/test_llm_backend.py`).

Run everything offline — no network, no key, no spend:

```
python3 tests/test_cs_probe_budget.py    269 checks   (spawns subprocesses; ~40s)
python3 tests/test_llm_backend.py         14
python3 tests/test_cs_llm_policy.py       37
python3 tests/test_cs_scenarios.py        27
python3 tests/test_core.py                 8
                                        ----
                                         355
```

Line numbers are as of the commit this packet was written for; if they drift, the
function name in the same cell is the durable reference.

---

## 1. The budget is a journal, not a variable

`runs/cs/probe_spend.jsonl`, append-only, one record per event, chained.

| what | where |
|---|---|
| the chain: `H_i = sha256(H_{i-1} ‖ record_i)[:16]` | `probe.py:80` (`_chain`), `GENESIS` at `:76` |
| `append` fsyncs, and repairs a missing final newline first | `probe.py:149` |
| `snapshot()` sums *and* returns a verdict | `probe.py:173` |
| states: `ok` / `torn` / `unbounded` / `duplicate` / `dangling` / `tampered` / `corrupt` | docstring of `snapshot`, `:172` |

Every failure used to arrive as *a slightly different number* and look like normal
spending. Each one is now a named state:

| state | meaning | what happens |
|---|---|---|
| `ok` | every record parses, the chain verifies, reqs pair up | normal |
| `torn` | one unreadable line at the tail | charged at a stated bound, then sealed |
| `unbounded` | a torn tail and no finite per-request bound exists | refuse to start |
| `duplicate` | a request reserved or settled twice | refuse to start |
| `dangling` | a settlement for a request never reserved | refuse to start |
| `tampered` | the chain does not verify at some line | refuse to start |
| `corrupt` | an unreadable line that is not the tail and is not sealed | refuse to start |

"Refuse to start" is `exit 3` with nothing spent (`probe.py:1187`). A corrupt
ledger raises `LedgerCorrupt`, which lives in `policy.py` rather than `probe.py`
on purpose: `PolicyError` wrapping would have turned it into "the policy raised",
i.e. an endpoint problem to be retried on the next ticket.

Tests: `the_journal_detects_edits_duplicates_and_dangling_settlements`,
`a_torn_journal_tail_is_charged_not_skipped`.

## 2. `--max-usd`: an independent constraint, not a bill guarantee

```
C_reserve = ( T_in,est · P_in + T_out,max · P_out ) / 10^6
```

| what | where |
|---|---|
| the formula, as code | `probe.py:674` (`price()`) |
| checked before the request, after the other two caps | `probe.py:679` (`guard`), money at `:698` |
| reserve record stores the dollar figure, not the tokens | `probe.py:707` |
| restored from the journal, never recomputed from tokens | `probe.py:599` (`_apply`) |
| no price ⇒ exit 3 before anything loads | `probe.py:1041` |
| price without a cap ⇒ "prices the run, does not limit it" | `probe.py:1049` |

### 2.1 A reservation that predates the money field is not free

A journal written before `--max-usd` existed has no `usd` on its reserve records.
Summing those as $0 is the one error direction a money cap must never fail in: the
cap silently gains room for every call an earlier version made. They cannot be
repriced *honestly* either — the record has no rate — so:

* `snapshot` counts them (`unpriced`, `unpriced_in/out`, `probe.py:260`);
* `_apply` prices them at **today's** rate into `est_usd` and into the cap
  (`probe.py:605-610`);
* the report says so, in words: repriced, a floor, not history (`probe.py:1214`,
  `:1471`).

Measured on the real journal: 4 pilot reservations, no `usd`, 1,762 in + 2,048 out.
Before this fix a `--max-usd 0.01` resume saw **$0.00 spent**; now it sees
**$0.001354** at $0.28/$0.42 and the cap is charged for it.
Test: `a_reservation_written_before_money_existed_is_not_free`.

### 2.2 Money is three claims, never merged

| line | inputs | can be wrong because |
|---|---|---|
| `reserved_usd` | est. input + full `max_tokens` | estimator, ceiling, price |
| `settled_estimated` | provider counters × configured prices | price, cache discount, reasoning billed separately |
| `provider_billed_usd` | the provider's page (`--billed-usd`) | nothing — or it is `unknown` |

Printed at `probe.py:1606`. Tests: `a_money_cap_is_a_cap_not_a_readout`,
`the_money_cap_survives_a_restart` (old spend eats the new cap; a corrected price
does not rewrite past spend but prices the next call at the new rate),
`a_money_cap_without_a_price_is_refused`,
`provider_billed_is_unknown_until_supplied`.

### 2.3 "Re-read the ledger before each request" is not a lock

It is the right minimum and it is not sufficient: two processes can both read the
same total and both conclude the whole cap is theirs. So:

* **Disk is the fact, not the max.** `refresh()` (`probe.py:621`) adopts the
  journal wholesale and treats a *shrink* as a fault — fewer calls, reservations
  or tokens than this process already wrote means records were deleted or
  rewritten, and a budget that loses history is not a cap (`LedgerCorrupt`). A
  `max(memory, disk)` would have papered over exactly that case.
  Test: `refresh_treats_a_shrinking_journal_as_a_fault`.
* **One writer, enforced by the OS.** `_ProcLock` (`probe.py:426`) takes a
  non-blocking exclusive `msvcrt.locking` / `fcntl.flock` on byte 0 of the
  journal's `.lock` sidecar for the whole process lifetime; a second probe exits 3
  before it can spend (`probe.py:1022`). The two primitives are separate functions
  (`probe.py:405`, `:416`) so the branch that ran can be named.
* **The honest limit.** Correct for exactly one process on one host. The lock is
  advisory — a program that does not use this code will not respect it — and
  `msvcrt`/`flock` over an NFS/SMB share is not reliable mutual exclusion.
  Multi-host needs a lease in a real database; that is out of scope and is stated
  rather than implied.
* **Verified from outside the process.** The lock tests spawn real interpreters: a
  child holds the journal, a second child exits 9 without sending anything, the
  holder is killed with SIGKILL/TerminateProcess, and the journal must be
  acquirable again within seconds. Clean exit and exception exit are checked the
  same way. `_lock_kind()` (`probe.py:395`) makes the test report *which* branch
  it exercised, and the other branch is reported as untested-by-absence rather
  than silently implied.
  Tests: `two_processes_do_not_each_get_the_whole_budget` (in-process handles),
  `the_lock_survives_a_forced_kill_and_a_crash` (real processes).

### 2.4 A torn tail costs tokens *and* money, once

Skipping a half-written line would loosen the cap — that request was very likely
sent — so the tail is charged at a stated bound:

* bound = the largest request this run *could* send (`est_tokens` of the largest
  prompt seen in pre-flight + full `max_tokens`), which is provable;
* failing that, the largest reservation already in the experiment, labelled
  empirical;
* failing that, `unbounded` and refuse — never a guess.

Charged in tokens, in dollars, and as one call (`probe.py:294-323`). `seal_torn`
(`probe.py:325`) then writes a `seal` record stating that cost, so the next reader
sums a fact instead of re-deriving a guess. Sealing happens on the same path at
startup *and* from `refresh()` (`_seal_if_torn`, `probe.py:580`) — a tail that
appears mid-run was written by something else, and re-deriving it on every
subsequent request would let the charge drift as the run's own peak prompt grows.
Test: `a_torn_tail_that_appears_mid_run_is_sealed_once`.

### 2.5 Reserve and settle are traceable per request

Every request gets `req = token_hex(4)`, written on the reserve record *before*
the request leaves the process (`probe.py:705`), and carried into `llm.py` as a
correlation handle (`llm.py:114`). `charge()` (`probe.py:726`) writes one settle
record per call, keyed by `req`. Detectable rather than invisible: a settlement
for a request that was never reserved (`dangling`), two settlements for one
request (`duplicate`), and reservations that never settled — reported as
`N reservation(s) with no usage returned`, charged at the worst case against the
cap and explicitly **not** counted as usage (`probe.py:1534`).

### 2.6 The report names the kind of number it is printing

`est` is what the guard charged. That is the right thing to charge and the wrong
thing to call usage, so the spend block carries four named lines
(`probe.py:1458`):

```
spent by this experiment: 3 calls (2 confirmed, 1 uncertain -- 1 of them from an unreadable line), est 2,811
  confirmed : 2 call(s), in 1,800 out 40 -- usage the endpoint reported and a trial recorded
  uncertain : 1 call(s) charged at a worst-case bound, 1 of them an unreadable journal line; ...
  estimated : 2,811 est. tokens, $0.000665 reserved -- the cap's unit, not a forecast
  billed    : unknown -- nothing above is the invoice; read the provider's usage page ...
```

Test: `the_report_never_calls_an_uncertain_reservation_confirmed_spend`.

## 3. `requested` vs `served`: evidence with stated boundaries

| what | where |
|---|---|
| per-call record built from the response body | `llm.py:406` (openai), `:303` (vertex) |
| cleared before every call (no inheritance) | `llm.py:509-511` |
| accessors, incl. the request-id handle | `llm.py:114`, `:119`, `:138` |
| carried into the trial file | `policy.py` (`spent["calls_log"]`) |
| carried onto the journal's settle line | `probe.py:735` |
| read back on resume | `probe.py:348` (`Journal.models`) |
| printed with the mismatch warning | `probe.py:1583` |

The row is `{requested, served, id, endpoint, finish, fp, usage_raw}`. Four
properties are tested rather than assumed:

* a reply without `model` leaves `served` **absent**, never inherited from the
  previous call (`llm.py:509`, plus `test_llm_backend.py` asserting the previous
  call's id does not survive);
* `usage_raw` keeps what the mapper drops — a breakdown under a field name this
  code does not read stays visible;
* the report says out loud that an exact match proves only the interface's own
  claim about its id, not the deployment, the price, or the bill (`:1570`);
* the **address** that answered is recorded beside the id. See §3.1 — the id alone
  cannot separate a measurement from a rehearsal, because a stub reports one too.

### 3.1 The address is part of the evidence, not decoration

The served id catches a provider quietly serving an alias. It does not catch the
other case: the same probe run against a local stub, whose endpoint answers
`{"model": "<the id you asked for>", "usage": {...}}` exactly like the provider it
imitates. Every field in the row then agrees with a real run, `provider_billed_usd`
reads `unknown` in both, and the table is quotable — while measuring nothing. The
rehearsal is also the first thing anyone runs end to end, so the two would have
shared a file name and a digest shape.

So `_call_openai` puts the URL in `last_meta()` (`llm.py:406`), `policy.py` copies
it into the per-call row, the settle carries it as `evidence[].endpoint`
(`probe.py:735`), and `Journal.endpoints(exp)` (`probe.py:374`) reads it back. Both
reports print it, and `_is_loopback` (`probe.py:782`) decides whether to print a
warning **above** the numbers: no provider answered, no bill, and a local model
cannot be told from a stub by anything in the record. Absent stays absent: the pilot's settlements
predate the field, so its row reads `unknown` — the truth about a run whose
address was never written down.

Test: `the_report_says_which_address_answered`.

## 4. `caliber.py`: a lean, never a verdict

`T_completion − T_visible ≠ T_reasoning` — visible characters are not tokens, and
hidden/format tokens sit in the gap. So `classify()` (`caliber.py:91`) returns
`leans_inside` / `leans_outside` / `unconfirmed` / `unreported`, and the report
prints "an interface observation, not a proof" (`:269`).

| requirement | where |
|---|---|
| raw `usage` saved verbatim, unknown fields included | `llm.py:406` → `caliber.py:288` |
| reasoning relation labelled as observation / unconfirmed | `caliber.py:320` |
| cache recorded separately, never subtracted from input | `caliber.py:349` |
| both readings priced; neither declared the bill | `caliber.py:371` |
| `provider_billed_usd: unknown` stated, not filled in | `caliber.py:382` |
| two requests, hard cap, no retries | `caliber.py:123` (`max_retries=1`), `:133` |
| the two calls happen under the same journal lock | `caliber.py:193` |
| configuration checked *before* a reservation is written | `caliber.py:174` |

**Budget semantics** (changed this round): the experiment key is
`caliber-<YYYYMMDD>-<model>` (`:211`), not a per-second stamp. A clock-keyed
journal handed every re-run a fresh two-call allowance — the restart bug in
miniature, inside the one file whose purpose is measuring cost. Now a second
calibration of the same model on the same day is **refused at startup** (`:233`)
unless `--reset-spend` is passed, and `--max-calls` defaults to 2, which is the
whole measurement.

Tests: the four buckets, `the_probe_records_requested_and_served_separately_per_call`,
`the_caliber_probe_spends_two_calls_and_names_the_verdict` (exactly two requests;
a same-day re-run refused with zero requests sent),
`the_caliber_probe_refuses_without_confirm` (including `--confirm` with no
endpoint: exit 3 with a reason, not a traceback).

## 5. What this packet does **not** establish

* **Two paired runs against a real model have happened, and neither supports a
  general claim.** `89d4b4` (ten hand-written, `deepseek-flash`, `k=1`): `H_0
  0.40 → H_evo 0.60`, `+0.20`. `8cb8cb` (a nine-ticket forced split whose answers
  exist only in the backend): `0.67 → 1.00`, `+0.33`. Both are one-to-three-ticket
  moves at `n≤10`, on one model, one day. The first attempt at the ten produced
  `+0.10` and was measuring a broken environment (F19 in `AUDIT.md`): the harness
  prompt had replaced the only text carrying the customer's ids while telling the
  model to ask for them. That is the run's real lesson — the score was too small
  to be interesting and the *reason* was a defect the paired design could not see,
  because both arms lost the same points.
* **Nothing here supports a significance claim.** `n=10`, `k=1`, one model, one
  day. No confidence interval is computed because none would be meaningful at
  this sample size; a one-ticket difference moves `S` by 0.1.
* **`report.py` and `finish.py` are convenience over the same files, not a second
  implementation.** `report.py` re-derives its numbers from `runs/cs/jobs/` and the
  journal and never writes to it (sealing is `probe.py`'s job, under the lock);
  `finish.py` only sequences the four documented steps and stops on any non-zero
  exit. Neither can add information that is not already on disk — if the run did
  not record it, they print `unknown`.
* **The 355 checks are mine.** They prove the properties I thought to assert; they
  do not prove the ones I did not think of.
* **The cap is correct for one process, one host.** §2.3 states the boundary; the
  lock is advisory and a network filesystem is not covered.
* **`provider_billed_usd` is still `unknown`.** Nothing in this code can change
  that; only the provider's usage page can, and it needs a human with the account.
* **The estimator behind both the token and the dollar cap is a heuristic**
  (CJK 1 token/char, ASCII 3.5 chars/token). One measurement says it is 12–14%
  conservative at one prompt shape — a sample, not a guarantee. That is why the
  dollar cap exists as a separate check rather than as a conversion.
* **A torn tail is priced at a bound, not measured.** If the interrupted request
  was smaller than the bound, the cap is over-charged. The direction is deliberate
  (under-spend, never over-spend) and the amount is labelled uncertain rather than
  folded into "spent".
* **Repricing an unpriced reservation is arithmetic on a rate that was never
  written down.** It is a floor computed at today's price, not a reconstruction.

## 6. The reporters derive, they do not remember

| what | where |
|---|---|
| reads the journal with the ledger's own reader | `report.py:60` (`_records`) |
| picks an experiment, and refuses to invent one | `report.py:79` (`pick`) |
| recomputes the money claims standalone | `report.py:104` (`money`) |
| a ticket with no trial file is printed as `not measured` | `report.py:253` |
| the endpoint row and the loopback banner | `report.py:153` (`build`), `_short` at `:131` |
| reads the experiment digest out of the probe's output | `finish.py:75` (`_digest_from`) |
| the refusals, before any subprocess exists | `finish.py:115` |
| stops on the first non-zero exit, and says which step | `finish.py:198` |

Neither file can add information that is not on disk: `report.py` opens the
journal for reading only (sealing a torn tail stays in `probe.py`, under the lock),
and `finish.py` only sequences the four steps. If a run did not record something,
they print `unknown` — which is why the pilot's `served` and `endpoint` rows stay
`unknown` rather than being backfilled from the configured name.

Tests: `the_runner_refuses_and_names_what_is_missing` (five refusals, none of which
starts a subprocess), `the_runner_pins_the_report_to_the_experiment_it_ran`,
`the_report_says_which_address_answered`.
