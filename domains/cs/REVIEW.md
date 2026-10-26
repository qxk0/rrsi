# Review packet — the paid probe's safety properties

This is an index, not a summary: every claim below points at a line in the real
file, and at the test that would fail if the claim stopped being true. Files
referenced here are attached alongside it (`rrsi/llm.py`,
`domains/cs/probe.py`, `domains/cs/policy.py`, `domains/cs/caliber.py`,
`tests/test_cs_probe_budget.py`, `tests/test_llm_backend.py`).

Run everything offline — no network, no key:

```
python3 tests/test_cs_probe_budget.py    191 checks
python3 tests/test_llm_backend.py         14
python3 tests/test_cs_llm_policy.py       35
python3 tests/test_cs_scenarios.py        26
python3 tests/test_core.py                 8
                                        ----
                                         274
```

Line numbers are as of the commit this packet was written for; if they drift,
the function name in the same cell is the durable reference.

---

## 1. The budget is a journal, not a variable

`runs/cs/probe_spend.jsonl`, append-only, one record per event, chained.

| what | where |
|---|---|
| the chain: `H_i = sha256(H_{i-1} ‖ record_i)[:16]` | `domains/cs/probe.py:79` (`_chain`), `GENESIS` at `:75` |
| `append` fsyncs, and repairs a missing final newline before writing | `domains/cs/probe.py:148` |
| `snapshot()` sums *and* returns a verdict | `domains/cs/probe.py:172` |
| states: `ok` / `torn` / `unbounded` / `duplicate` / `dangling` / `tampered` / `corrupt` | docstring of `snapshot`, `:172` |

The point of the verdict is that every failure used to arrive as *a slightly
different number* and look like normal spending. Each one is now a named state:

| state | meaning | what happens |
|---|---|---|
| `ok` | every record parses, the chain verifies, reqs pair up | normal |
| `torn` | one unreadable line at the tail | charged at a stated bound, then sealed |
| `unbounded` | a torn tail and no finite per-request bound exists | refuse to start |
| `duplicate` | a request reserved or settled twice | refuse to start |
| `dangling` | a settlement for a request never reserved | refuse to start |
| `tampered` | the chain does not verify at some line | refuse to start |
| `corrupt` | an unreadable line that is not the tail and is not sealed | refuse to start |

"Refuse to start" is `exit 3` with nothing spent (`probe.py:1065`). A corrupt
ledger raises `LedgerCorrupt`, which lives in `domains/cs/policy.py` rather than
`probe.py` on purpose: `PolicyError` wrapping would have turned it into "the
policy raised", i.e. an endpoint problem to be retried on the next ticket.

Tests: `the_journal_detects_edits_duplicates_and_dangling_settlements`,
`a_torn_journal_tail_is_charged_not_skipped`.

## 2. `--max-usd`: an independent constraint, not a bill guarantee

```
C_reserve = ( T_in,est · P_in + T_out,max · P_out ) / 10^6
```

| what | where |
|---|---|
| the formula, as code | `domains/cs/probe.py:573` (`price()`) |
| checked before the request, after the other two caps | `domains/cs/probe.py:578` (`guard`), money at `:598` |
| reserve record stores the dollar figure, not the tokens | `domains/cs/probe.py:605` |
| restored from the journal, never recomputed from tokens | `domains/cs/probe.py:514` (`_apply`) |
| no price ⇒ exit 3 before anything loads | `domains/cs/probe.py:921` |
| price without a cap ⇒ "prices the run, does not limit it" | `domains/cs/probe.py:928` |

Money is reported as **three** claims and they are never merged
(`domains/cs/probe.py:1415`):

| line | inputs | can be wrong because |
|---|---|---|
| `reserved_usd` | est. input + full `max_tokens` | estimator, ceiling, price |
| `settled_estimated` | provider counters × configured prices | price, cache discount, reasoning billed separately |
| `provider_billed_usd` | the provider's page (`--billed-usd`) | nothing — or it is `unknown` |

Tests: `a_money_cap_is_a_cap_not_a_readout` (refusal sends nothing),
`the_money_cap_survives_a_restart` (old spend eats the new cap; a changed price
does not rewrite past spend but prices the next call at the new rate),
`a_money_cap_without_a_price_is_refused`,
`provider_billed_is_unknown_until_supplied`.

### 2.1 "Re-read the ledger before each request" is not a lock

It is the right minimum and it is not sufficient: two processes can both read
the same total and both conclude the whole cap is theirs. So:

* **Disk is the fact, not the max.** `refresh()` (`probe.py:530`) adopts the
  journal wholesale and treats a *shrink* as a fault — fewer calls, reservations
  or tokens than this process already wrote means records were deleted or
  rewritten, and a budget that loses history is not a cap (`LedgerCorrupt`).
  A `max(memory, disk)` would have papered over exactly that case, which is why
  it is gone. Test: `refresh_treats_a_shrinking_journal_as_a_fault`.
* **One writer, enforced by the OS.** `_ProcLock` (`probe.py:363`) takes an
  exclusive `msvcrt.locking` / `fcntl.flock` on the journal for the whole
  process lifetime; a second probe is refused at startup, before it can spend
  (`probe.py:901`). Unlike a lock *file*, this has no lifetime problem: the
  kernel releases it on `kill -9`, so nothing can be wedged and a stale file is
  harmless.
  Test: `two_processes_do_not_each_get_the_whole_budget`.
* **The honest limit.** Correct for exactly one process on one host. The lock is
  advisory — a program that does not use this code will not respect it — and
  `msvcrt`/`flock` over a network share (NFS/SMB) is not a reliable mutual
  exclusion. Multi-host would need a lease in a real database; that is out of
  scope and is stated rather than implied.

### 2.2 A torn tail costs tokens *and* money, once

A process killed mid-write leaves half a line. Skipping it loosens the cap —
that request was very likely sent — so the tail is charged at a stated bound:

* bound = the largest request this run *could* send (`est_tokens` of the largest
  prompt seen in pre-flight + full `max_tokens`), which is provable;
* failing that, the largest reservation already in the experiment, labelled
  empirical;
* failing that, `unbounded` and refuse — never a guess.

It is charged in tokens, in dollars, and as one call (`probe.py:288-311`). Then
`seal_torn` (`probe.py:313`) writes a `seal` record stating that cost, so the
next reader sums a fact instead of re-deriving a guess, and a second trip
through the same bytes cannot charge twice. The seal is itself a chain record,
so `torn` becomes `ok` while the uncertainty survives.

### 2.3 Reserve and settle are traceable per request

Every request gets `req = token_hex(4)`, written on the reserve record *before*
the request leaves the process (`probe.py:604`), and carried into `llm.py` as a
correlation handle (`llm.py:114`). `charge()` (`probe.py:625`) writes one settle
record per call, keyed by `req`. Consequences that are now detectable rather
than invisible: a settlement for a request that was never reserved (`dangling`),
two settlements for one request (`duplicate`), and reservations that never
settled — reported as `N reservation(s) with no usage returned`, charged at the
worst case against the cap and explicitly **not** counted as usage
(`probe.py:1335`).

### 2.4 The report says what kind of number it is printing

`est` is what the guard charged. That is the right thing to charge and the wrong
thing to call usage, so the spend line carries the split on the same line
(`probe.py:1287`):

```
spent by this experiment: 3 calls (2 confirmed, 1 uncertain -- 1 of them from
  an unreadable line), est 2,811 (in 1,275 + out 1,536)
```

and, when anything is uncertain, the confirmed totals are stated separately
alongside the warning that the real cost sits at or below `est` (`:1307`). The
startup banner says the same thing (`:1071`), but the report is what gets pasted
into notes, and a figure standing alone reads as a measurement.
Test: `the_report_never_calls_an_uncertain_reservation_confirmed_spend`.

## 3. `requested` vs `served`: evidence with stated boundaries

| what | where |
|---|---|
| per-call record built from the response body | `rrsi/llm.py:410` (openai), `:303` (vertex) |
| cleared before every call (no inheritance) | `rrsi/llm.py:504` |
| accessors, incl. the request-id handle | `rrsi/llm.py:114`, `:119`, `:138` |
| carried into the trial file | `domains/cs/policy.py` (`spent["calls_log"]`) |
| carried onto the journal's settle line | `domains/cs/probe.py:638` |
| read back on resume | `domains/cs/probe.py:336` (`models`) |
| printed with the mismatch warning | `domains/cs/probe.py:1384` |

The row is `{requested, served, id, finish, fp, usage_raw}`. Three properties are
tested rather than assumed:

* a reply without `model` leaves `served` **absent**, never inherited from the
  previous call (`llm.py:504`, and `test_llm_backend.py` asserts the previous
  call's id does not survive);
* `usage_raw` keeps what the mapper drops — a breakdown under a field name this
  code does not read stays visible (`evidence: the raw usage object is kept
  verbatim`);
* the report says out loud that an exact match proves only the interface's own
  claim about its id, not the deployment, the price, or the bill (`:1387`).

## 4. `caliber.py`: a lean, never a verdict

`T_completion − T_visible ≠ T_reasoning` — visible characters are not tokens, and
hidden/format tokens sit in the gap. So `classify()` (`domains/cs/caliber.py:91`)
returns `leans_inside` / `leans_outside` / `unconfirmed` / `unreported`, and the
report prints "an interface observation, not a proof" (`:269`).

| requirement | where |
|---|---|
| raw `usage` saved verbatim, unknown fields included | `rrsi/llm.py:410` → `domains/cs/caliber.py:200` |
| reasoning relation labelled as observation / unconfirmed | `domains/cs/caliber.py:269` |
| cache recorded separately, never subtracted from input | `domains/cs/caliber.py:243` |
| both readings priced; neither declared the bill | `domains/cs/caliber.py:262` |
| hard cap on calls before anything is sent | `domains/cs/caliber.py:162` |
| the two calls happen under the same journal lock | `domains/cs/caliber.py:164` |
| every call lands in the shared journal | `domains/cs/caliber.py:174` |

Tests: the four buckets, `the_probe_records_requested_and_served_separately_per_call`,
`the_caliber_probe_spends_two_calls_and_names_the_verdict` (exactly two requests,
no retries), `the_caliber_probe_refuses_without_confirm`.

## 5. What this packet does **not** establish

* **The 274 checks are mine.** They prove the properties I thought to assert;
  they do not prove the ones I did not think of.
* **No request has been sent since the single-ticket smoke test.** Every figure
  here comes from a local fake endpoint or from that one paid run.
* **The cap is correct for one process, one host.** §2.1 states the boundary;
  the lock is advisory and a network filesystem is not covered.
* **`provider_billed_usd` is still `unknown`.** Nothing in this code can change
  that; only the provider's usage page can, and it needs a human with the
  account. Until then the three money claims stay three, and the report says so.
* **The estimator behind both the token and the dollar cap is a heuristic**
  (CJK 1 token/char, ASCII 3.5 chars/token). One measurement says it is 12–14%
  conservative at one prompt shape — a sample, not a guarantee. That is why the
  dollar cap exists as a separate check rather than as a conversion.
* **A torn tail is priced at a bound, not measured.** If the interrupted request
  was smaller than the bound, the cap is over-charged; the direction is
  deliberate (the cap may under-spend, never over-spend) and the report labels
  the amount uncertain rather than folding it into "spent".
