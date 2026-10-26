# Review packet — the paid probe's safety properties

This is an index, not a summary: every claim below points at a line in the real
file, and at the test that would fail if the claim stopped being true. Files
referenced here are attached alongside it (`rrsi/llm.py`,
`domains/cs/probe.py`, `domains/cs/caliber.py`,
`tests/test_cs_probe_budget.py`, `tests/test_llm_backend.py`).

Run everything offline: `python3 tests/test_cs_probe_budget.py` (156 checks),
`python3 tests/test_llm_backend.py` (14). No network, no key.

---

## 1. `requested` vs `served`: evidence with stated boundaries

| what | where |
|---|---|
| per-call record built from the response body | `rrsi/llm.py:390` |
| cleared before every call (no inheritance) | `rrsi/llm.py:488` |
| accessor + field contract | `rrsi/llm.py:122` |
| carried into the trial file | `domains/cs/policy.py` (`spent["evidence"]`) |
| carried onto the journal's settle line | `domains/cs/probe.py:357` |
| read back on resume | `domains/cs/probe.py:155` |
| printed with the mismatch warning | `domains/cs/probe.py:1012` |

The row is `{requested, served, id, finish, fp, usage_raw}`. Three properties are
tested rather than assumed:

* a reply without `model` leaves `served` **absent** (`evidence: a reply that
  omits `model` leaves served absent rather than inheriting one`, plus
  `test_the_served_model_is_read_from_the_reply` at the `llm` layer, which also
  proves the previous call's id does not survive);
* `usage_raw` keeps what the mapper drops — a breakdown under a field name this
  code does not read stays visible (`evidence: the raw usage object is kept
  verbatim`);
* the report says out loud that an exact match proves only the interface's own
  claim about its id, not the deployment, the price, or the bill
  (`domains/cs/probe.py:1022`).

## 2. `--max-usd`: an independent constraint, not a bill guarantee

```
C_reserve = ( T_in,est · P_in + T_out,max · P_out ) / 10^6
```

| what | where |
|---|---|
| the formula, as code | `domains/cs/probe.py:316` (`price()`) |
| checked before the request, with the other two caps | `domains/cs/probe.py:320` |
| reserve line stores the dollar figure, not the tokens | `domains/cs/probe.py:355` |
| restored, never recomputed from tokens | `domains/cs/probe.py:256` (`_absorb`) |
| no price ⇒ exit 3 before anything loads | `domains/cs/probe.py:616` |
| price without a cap ⇒ "prices the run, does not limit it" | `domains/cs/probe.py:623` |

Money is reported as **three** claims and they are never merged
(`domains/cs/probe.py:1040`):

| line | inputs | can be wrong because |
|---|---|---|
| `reserved_usd` | est. input + full `max_tokens` | estimator, ceiling, price |
| `settled_estimated` | provider counters × configured prices | price, cache discount, reasoning billed separately |
| `provider_billed_usd` | the provider's page (`--billed-usd`) | nothing — or it is `unknown` |

Tests: `a money cap is a cap not a readout` (refusal sends nothing),
`the money cap survives a restart` (old spend eats the new cap; a changed price
does not rewrite past spend but prices the next call at the new rate),
`a money cap without a price is refused`,
`provider_billed_is_unknown_until_supplied`.

**Two ways the cap could still overspend**, both closed and both stated:

* **duplicate start** — two processes each read the journal and each conclude the
  whole cap is theirs. `guard()` re-reads the shared journal and takes
  `max(memory, disk)` (`domains/cs/probe.py:286`), shrinking the window from one
  run to one request. Not a lock: a lockfile has a lifetime problem after
  `kill -9`. Residual, stated in the docstring and the report: two processes
  reaching the guard in the same millisecond can each be authorised one request,
  so the overshoot is bounded by *one request per concurrent process*, not zero.
  Test: `two_processes_do_not_each_get_the_whole_budget`.
* **torn journal tail** — a process killed mid-write leaves half a line.
  Skipping it loosens the cap, so the tail is charged as a reservation of unknown
  size (call cap −1, tokens unrecoverable and reported as such)
  (`domains/cs/probe.py:95`, `:972`). A bad line *not* at the tail cannot come
  from a crash, so it is counted separately and not charged.
  Test: `a_torn_journal_tail_is_charged_not_skipped`.

## 3. `caliber.py`: a lean, never a verdict

`T_completion − T_visible ≠ T_reasoning` — visible characters are not tokens, and
hidden/format tokens sit in the gap. So `classify()` (`domains/cs/caliber.py:90`)
returns `leans_inside` / `leans_outside` / `unconfirmed` / `unreported`, and the
report prints "an interface observation, not a proof" (`:232`).

| requirement | where |
|---|---|
| raw `usage` saved verbatim, unknown fields included | `rrsi/llm.py:392` → `domains/cs/caliber.py:200` |
| reasoning relation labelled as observation / unconfirmed | `domains/cs/caliber.py:232` |
| cache recorded separately, never subtracted from input | `domains/cs/caliber.py:243` |
| both readings priced; neither declared the bill | `domains/cs/caliber.py:262` |
| hard cap on calls before anything is sent | `domains/cs/caliber.py:162` |
| every call lands in the shared journal | `domains/cs/caliber.py:167` |

Tests: the four buckets, `the_probe_records_requested_and_served_separately_per_call`,
`the_caliber_probe_spends_two_calls_and_names_the_verdict` (exactly two requests,
no retries), `the_caliber_probe_refuses_without_confirm`.

## 4. What this packet does **not** establish

* The 239 checks are mine. They prove the properties I thought to assert; they
  do not prove the ones I did not think of.
* No request has been sent since the single-ticket smoke test. Every figure in
  this packet comes from a local fake endpoint or from that one paid run.
* `provider_billed_usd` remains `unknown`. Nothing here can change that; only the
  provider's usage page can, and it needs a human with the account.
* The estimator behind both the token and the dollar cap is a heuristic
  (CJK 1 token/char, ASCII 3.5 chars/token). One measurement says it is 12–14%
  conservative at one prompt shape — a sample, not a guarantee. That is why the
  dollar cap exists as a separate check rather than as a conversion.
