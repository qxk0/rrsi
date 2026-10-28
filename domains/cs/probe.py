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
"""Paired H_0 / H_evo probe under a real model, with a hard spend limit.

    python3 domains/cs/probe.py --dry-run                       # free: scripted
    python3 domains/cs/probe.py --max-calls 80 --max-tokens 200000 --confirm

What this is: a handful of tickets, both harnesses, one model, one temperature,
no evolution loop. It answers "does the scaffold still help when a real model is
behind the protocol" and nothing else -- no proposer, no critic, no analyst, no
rounds. The tickets are the same for both arms, so the comparison is paired and
task difficulty cannot leak into the difference.

What it refuses to do:

* start when the projected floor exceeds the budget (a scripted projection runs
  before the first request; then every attempt is checked);
* retry -- `retries=1`, so a 429 costs one call and stops the run instead of
  silently costing six;
* continue after a spend limit or an API error. Both abort with exit code 2 and
  the partial table: a half-measured arm is evidence, a fabricated 0 is not;
* forget what an earlier process spent. Every request is reserved in
  `runs/cs/probe_spend.jsonl` *before* it is sent, so the caps bound the
  experiment rather than one attempt at it. `--reset-spend` is the only way to
  get a fresh allowance, and it says so out loud.

Three things the report keeps apart, because a `S` score hides all of them:
`not measured` (never sent), `measured and failed`, and `interrupted` (a request
was sent but no trial was written). Only the middle one is a result.

The limit is enforced by a guard installed on `rrsi.llm`, which is consulted
before the request and outside the retry loop.
`tests/test_cs_probe_budget.py` proves that by counting requests on a fake
endpoint: a refused attempt sends nothing.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import secrets
import sys
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from rrsi import llm                                          # noqa: E402
from rrsi.config import RRSIConfig                            # noqa: E402
from rrsi.domain import load_domain                           # noqa: E402
from rrsi.loop import Run                                     # noqa: E402
import policy as P                                            # noqa: E402

RUNS = ROOT / "runs"


# ---------------------------------------------------------------- spending --
GENESIS = "0" * 16
UNCERTAIN = "uncertain_reservation"


def _chain(prev: str, rec: dict) -> str:
    body = json.dumps(rec, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))
    return hashlib.sha256((prev + body).encode("utf-8")).hexdigest()[:16]


# The exception lives in `policy` so it can pass through the policy's own error
# wrapping; aliased here because this is where a reader expects it.
LedgerCorrupt = P.LedgerCorrupt


class Journal:
    """An append-only, tamper-evident log of every request, on disk.

    Why a file: a cap that lives only in a process is a cap on *one attempt*.
    Stop and restart, and the same `--max-calls 80` authorises another 80 -- so
    "hard limit" would mean "hard limit per crash". A crash-safe append-only log
    is the cheapest thing that survives a `kill -9`: each record is written and
    fsynced before the request goes out.

    Why a hash chain: a plain pile of numbers cannot tell an edited record from
    one that was always smaller. Every record here commits to the entire history
    before it, so a changed byte breaks the chain at that record and the reader
    can name the line. That is the difference between "the total is 2,400" and
    "the total is 2,400 and no one has edited the file since it was written".

    Records, one per line, `req` tying a reservation to its settlement:

      {"ev": "start",   "exp", "ids", "set", "k", "model"}
      {"ev": "reserve", "exp", "req", "calls", "est_in", "est_out", "usd", "model"}
      {"ev": "settle",  "exp", "req", "n", "in", "out", "cached", "reasoning"}
      {"ev": "seal",    "exp", "torn", "calls", "est_in", "est_out", "usd", "note"}

    A `seal` is how an interrupted write stops being ambiguous: it states the
    conservative cost of the unreadable line it follows, once, on the record.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._tail: str | None = None

    # -- raw access ------------------------------------------------------
    def _records(self) -> list[tuple[dict | None, bool]]:
        """[(record | None, unreadable)] in file order, blank lines dropped."""
        out: list[tuple[dict | None, bool]] = []
        if not self.path.exists():
            return out
        for line in self.path.read_text(encoding="utf-8",
                                         errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append((json.loads(line), False))
            except json.JSONDecodeError:
                out.append((None, True))
        return out

    def tail(self) -> str:
        """Chain head of the last readable record (GENESIS when there is none)."""
        if self._tail is None:
            last = GENESIS
            for rec, _bad in self._records():
                if rec and rec.get("chain"):
                    last = rec["chain"]
            self._tail = last
        return self._tail

    def append(self, rec: dict) -> dict:
        """Write one record, chained to its predecessor, and fsync it."""
        rec = {k: v for k, v in rec.items() if k != "chain"}
        rec["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        rec["chain"] = _chain(self.tail(), rec)
        # A torn tail has no terminating newline. Appending straight onto it
        # would fuse the two records into one unreadable line and destroy the new
        # one as well, so the newline goes first -- which also leaves the
        # fragment as a line of its own, exactly as `snapshot` assumes.
        needs_nl = False
        if self.path.exists() and self.path.stat().st_size:
            with self.path.open("rb") as f:
                f.seek(-1, os.SEEK_END)
                needs_nl = f.read(1) != b"\n"
        with self.path.open("a", encoding="utf-8") as f:
            if needs_nl:
                f.write("\n")
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._tail = rec["chain"]
        return rec

    # -- reading ---------------------------------------------------------
    def snapshot(self, exp: str | None = None, ceiling: dict | None = None) -> dict:
        """Totals plus a verdict on whether they can be trusted.

        The verdict is the point. `totals()` used to return a sum and nothing
        else, which meant every failure mode -- an edited line, a settled-twice
        request, a half-written record -- arrived as a slightly different number
        and looked like normal spending. Here each failure gets a state:

          ok          every record parses, the chain verifies, reqs pair up
          torn        one unreadable line at the tail, costed conservatively
          unbounded   a torn tail with no finite per-request bound available
          duplicate   a req reserved or settled twice
          dangling    a settlement for a request that was never reserved
          tampered    the chain does not verify at some line
          corrupt     an unreadable line that is not the tail and not sealed

        `ceiling` is the provable worst case for one request ({"est_in",
        "est_out", "usd"}). It is only consulted for a torn tail; when it is
        missing the snapshot tries the largest reservation already in this
        experiment, labels that bound empirical, and refuses if there is none.
        """
        total = {"calls": 0, "est_in": 0.0, "est_out": 0.0, "usd": 0.0,
                 "in": 0, "out": 0, "cached": 0, "reasoning": 0,
                 "reserved_calls": 0, "settled_calls": 0, "uncertain": 0,
                 "unpriced": 0, "unpriced_in": 0.0, "unpriced_out": 0.0,
                 "bad": 0, "torn": 0, "legacy": 0}
        snap = {"totals": total, "state": "ok", "problems": [],
                "tampered_at": None}
        recs = self._records()
        prev = GENESIS
        reserved: dict[str, int] = {}
        settled: set[str] = set()
        biggest = {"est_in": 0.0, "est_out": 0.0, "usd": 0.0}
        unsealed = 0

        def fail(state, msg):
            if snap["state"] == "ok":
                snap["state"] = state
            snap["problems"].append(msg)

        for i, (rec, bad) in enumerate(recs):
            if bad:
                total["bad"] += 1
                nxt = recs[i + 1][0] if i + 1 < len(recs) else None
                if nxt is not None and nxt.get("ev") == "seal":
                    # Already costed by the seal that follows it; the seal's own
                    # numbers are summed when the loop reaches it. This is the
                    # difference between "an interrupted write we have priced"
                    # and "a line nobody understands".
                    total["torn"] += 1
                    continue
                if i == len(recs) - 1:
                    total["torn"] += 1
                    unsealed += 1
                    continue
                fail("corrupt", f"line {i + 1}: unreadable, not at the tail, and "
                                f"no seal explains it")
                continue

            chain = rec.get("chain")
            if chain:
                want = _chain(prev, {k: v for k, v in rec.items()
                                     if k != "chain"})
                if chain != want:
                    fail("tampered", f"line {i + 1}: the record does not match "
                                     f"the history it chains to -- the file was "
                                     f"edited after it was written")
                    snap["tampered_at"] = i + 1
                prev = chain
            else:
                total["legacy"] += 1     # written before the chain existed

            if exp is not None and rec.get("exp") != exp:
                continue
            for k in ("calls", "est_in", "est_out", "usd", "in", "out",
                      "cached", "reasoning"):
                total[k] += rec.get(k) or 0
            ev = rec.get("ev")
            if ev in ("reserve", "seal", UNCERTAIN):
                total["reserved_calls"] += int(rec.get("calls") or 1)
                if "usd" not in rec:
                    # A reservation authorised before this journal had a money
                    # field at all. Summing it as $0 would be the one direction a
                    # money cap must never fail in: silently gaining room. The
                    # tokens are still recorded, so the caller can price them --
                    # and must say that it did, because that figure is today's
                    # rate applied to yesterday's request, not history.
                    total["unpriced"] += 1
                    total["unpriced_in"] += float(rec.get("est_in") or 0)
                    total["unpriced_out"] += float(rec.get("est_out") or 0)
                if ev != "seal":
                    biggest["est_in"] = max(biggest["est_in"],
                                            float(rec.get("est_in") or 0))
                    biggest["est_out"] = max(biggest["est_out"],
                                             float(rec.get("est_out") or 0))
                    biggest["usd"] = max(biggest["usd"],
                                         float(rec.get("usd") or 0))
                if ev == "reserve" and rec.get("req"):
                    if rec["req"] in reserved:
                        fail("duplicate", f"request {rec['req']} was reserved "
                                          f"twice; one of them may be billed")
                    reserved[rec["req"]] = 1
                if ev == UNCERTAIN:
                    total["uncertain"] += 1
                elif ev == "seal":
                    # The seal stands in for the request it prices, so it is an
                    # uncertain reservation of known cost -- not a measured one.
                    total["uncertain"] += 1
            elif ev == "settle":
                total["settled_calls"] += int(rec.get("n") or 1)
                req = rec.get("req")
                if req:
                    if req in settled:
                        fail("duplicate", f"request {req} was settled twice; the "
                                          f"second settlement would be charged "
                                          f"to a request that already reported")
                    elif req not in reserved:
                        fail("dangling", f"request {req} was settled but never "
                                         f"reserved")
                    settled.add(req)

        # An *unsealed* tail has to be costed here, because the run cannot
        # proceed with a reservation of unknown size. The bound is either given
        # (provable: the largest prompt this run can send, plus a full
        # `max_tokens`) or taken from the largest reservation already in this
        # experiment (empirical, and labelled as such). A torn line that already
        # has a seal is *not* charged again -- that is what the seal is for.
        if unsealed and snap["state"] == "ok":
            bound = ceiling if ceiling else (biggest if biggest["est_out"] else None)
            if not bound:
                fail("unbounded", "the journal ends with an unreadable line and "
                                  "no request has ever been reserved in this "
                                  "experiment, so the cut-off request has no "
                                  "finite upper bound. Repair the journal by hand "
                                  "or start a new one with --spend-ledger")
            else:
                if not ceiling:
                    fail("torn", "the unreadable tail is costed from the largest "
                                 "reservation seen in this experiment, which is "
                                 "an empirical bound, not a provable one")
                else:
                    snap["state"] = "torn"
                total["est_in"] += float(bound.get("est_in") or 0)
                total["est_out"] += float(bound.get("est_out") or 0)
                total["usd"] += float(bound.get("usd") or 0)
                total["calls"] += 1
                total["reserved_calls"] += 1
                total["uncertain"] += 1
                snap["charged"] = {k: float(bound.get(k) or 0)
                                   for k in ("est_in", "est_out", "usd")}
        return snap

    def seal_torn(self, exp: str, charge: dict, note: str) -> dict:
        """Put the cost of an interrupted write on the record, exactly once.

        After this, the unreadable line is no longer ambiguous: it is followed by
        a record that states what it is being charged. A later reader sums the
        seal instead of guessing, and a *second* trip through the same bytes
        cannot charge twice, because the seal is a record like any other.
        """
        return self.append({"ev": "seal", "exp": exp, "torn": 1, "calls": 1,
                            "est_in": charge.get("est_in", 0),
                            "est_out": charge.get("est_out", 0),
                            "usd": charge.get("usd", 0), "note": note})

    # -- convenience readers ---------------------------------------------
    def totals(self, exp: str | None = None) -> dict:
        """Just the sums. Kept for reports; never use it to authorise a request."""
        return self.snapshot(exp)["totals"]

    def starts(self, model: str) -> list[dict]:
        """Every experiment header, newest last. Used to spot pilot samples."""
        return [rec for rec, bad in self._records()
                if not bad and rec and rec.get("ev") == "start"]

    def models(self, exp: str | None = None) -> tuple[list[str], list[str]]:
        """(requested, served) model ids seen in this experiment's settlements.

        Two separate lists: the id we asked for is an input to the measurement,
        the id that answered is an observation, and collapsing them into one
        "model" field is how a report ends up confirming the name it was
        configured with.
        """
        asked: list[str] = []
        served: list[str] = []
        for rec, bad in self._records():
            if bad or not rec:
                continue
            if exp is not None and rec.get("exp") != exp:
                continue
            for row in rec.get("evidence") or []:
                a, s = row.get("requested"), row.get("served")
                if a and a not in asked:
                    asked.append(a)
                if s and s not in served:
                    served.append(s)
            for mid in rec.get("served") or []:
                if mid not in served:
                    served.append(mid)
        return asked, served

    def endpoints(self, exp: str | None = None) -> list[str]:
        """The addresses that answered, from the same settlements.

        Kept because "which model" is only half of provenance: a rehearsal
        against a local stub serves a model id too, and the one fact that
        separates it from a billed run is where the request went. Without this
        the two are the same row in a report.
        """
        out: list[str] = []
        for rec, bad in self._records():
            if bad or not rec:
                continue
            if exp is not None and rec.get("exp") != exp:
                continue
            for row in rec.get("evidence") or []:
                u = row.get("endpoint")
                if u and u not in out:
                    out.append(u)
        return out


def _lock_kind() -> str:
    """Which exclusive-lock primitive this interpreter will use.

    Named rather than inlined because a test that says "the lock works" on one
    platform is a test that has covered half the code paths, and the half it did
    not run should be reported as untested instead of implied.
    """
    return "msvcrt" if os.name == "nt" else "flock"


def _lock_acquire(fd: int) -> None:
    """Take a non-blocking exclusive lock on byte 0. Raises OSError if held."""
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _lock_release(fd: int) -> None:
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)


class _ProcLock:
    """One probe process per journal, enforced by the operating system.

    The failure this prevents: two probes read the same journal, both see the
    same spent total, and both conclude the whole cap is theirs. Re-reading the
    journal before each request shrinks that window; it does not close it, and
    no amount of re-reading makes an append-only counter atomic.

    An OS lock closes it, and -- unlike a lock *file* whose mere existence is the
    signal -- it has no lifetime problem: the kernel releases the lock when the
    process dies, so a `kill -9` cannot wedge the next run, and a stale file is
    harmless because holding it is what matters, not being there.

    This is the honest limit of the design: budget control here is correct for
    exactly one probe process at a time, and a second one is refused rather than
    silently sharing a budget it cannot coordinate.
    """

    def __init__(self, path: Path):
        self.path = Path(path).with_suffix(Path(path).suffix + ".lock")
        self.fd: int | None = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_CREAT | os.O_RDWR)
        try:
            _lock_acquire(fd)
        except OSError:
            os.close(fd)
            return False
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, (str(os.getpid()) + " ").encode())
        self.fd = fd
        return True

    def holder(self) -> str:
        """The pid the holder wrote, or "" if it cannot be read.

        Cosmetic only -- the decision is the lock, never this string. On Windows
        an `msvcrt` lock is enforced against other handles even inside the same
        process, so reading the locked byte can fail; that is why an empty
        answer is ordinary rather than an error.
        """
        try:
            return self.path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def release(self) -> None:
        if self.fd is None:
            return
        try:
            _lock_release(self.fd)
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                os.close(self.fd)
            self.fd = None


class Ledger:
    """Counts before it spends, and treats the journal as the source of truth.

    `calls` is exact. Tokens are a deliberately pessimistic estimate -- every
    call is charged its full `max_tokens` of output -- so the token cap can only
    stop early, never late. `est_in` and `est_out` are kept apart so the report
    can show how the *input* estimator compares with what the provider actually
    charged; a single combined number could hide a systematic undercount in one
    half behind slack in the other.

    `max_usd` is a third, independent cap, and not a conversion of the token one:
    the same token total is priced two ways at two rates, and the token cap's
    safety rests on the input estimate, which is a heuristic.

    The three caps are all enforced against the journal, not against memory. The
    numbers in this object are a cache of what the journal says, refreshed before
    every request; if the journal ever reports *less* than this process wrote,
    that is a fault and the run stops (`LedgerCorrupt`), because the one thing a
    budget must never do is quietly gain room.
    """

    def __init__(self, max_calls: int, max_tokens: int,
                 journal: Journal | None = None, exp: str = "",
                 reset: bool = False, max_usd: float = 0.0,
                 price_in: float = 0.0, price_out: float = 0.0,
                 call_ceiling: dict | None = None):
        self.max_calls, self.max_tokens = max_calls, max_tokens
        self.max_usd = float(max_usd or 0.0)
        self.price_in, self.price_out = float(price_in or 0.0), float(
            price_out or 0.0)
        self.journal, self.exp = journal, exp
        # A provable worst case for one request, supplied by the caller that
        # knows the largest prompt it will send. Used only to cost a torn tail.
        self.ceiling = call_ceiling
        self.calls = 0
        self.est_in = 0.0
        self.est_out = 0.0
        self.est_usd = 0.0
        self.actual_in = 0
        self.actual_out = 0
        self.cached = 0
        self.reasoning = 0
        self.reserved_calls = 0
        self.settled_calls = 0
        self.uncertain = 0
        self.torn = 0
        # Reservations recorded before this journal stored a `usd` field. They
        # are not free, so they are priced at *today's* rate into `est_usd` and
        # reported as repriced -- the alternative, treating them as $0, is the
        # one error direction a money cap must never fail in.
        self.unpriced = 0
        self.repriced_usd = 0.0
        self.asked: list[str] = []
        self.served: list[str] = []
        self.endpoints: list[str] = []
        self.stopped: str | None = None
        self.blocked: str | None = None
        self.state = "ok"
        # The journal's own complaints, kept so the *report* can repeat them.
        # The startup banner says them once, but the report is the artefact that
        # gets pasted into notes, and a spend figure standing alone invites the
        # reader to take a floor for a fit.
        self.problems: list[str] = []
        self.restored = {"calls": 0, "est": 0.0, "usd": 0.0, "in": 0, "out": 0,
                         "torn": 0}

        snap = (journal.snapshot(exp, ceiling=call_ceiling)
                if (journal and exp) else None)
        if snap:
            self.state = snap["state"]
            self.problems = list(snap["problems"])
            if snap["state"] in ("corrupt", "tampered", "duplicate", "dangling",
                                 "unbounded"):
                self.blocked = ("the spend journal cannot be trusted: "
                                + "; ".join(snap["problems"][:3]))
            else:
                t = snap["totals"]
                self.restored = {"calls": int(t["calls"]),
                                 "est": float(t["est_in"]) + float(t["est_out"]),
                                 "usd": float(t["usd"]), "in": int(t["in"]),
                                 "out": int(t["out"]), "torn": int(t["torn"])}
                self.torn = int(t["torn"])
                self.uncertain = int(t["uncertain"])
                if not reset:
                    self._apply(t)
                if journal and exp:
                    self.asked, self.served = journal.models(exp)
                    self.endpoints = journal.endpoints(exp)
                # Seal a torn tail once, so the next reader sums a record
                # instead of re-deriving a guess -- and cannot charge it twice.
                self._seal_if_torn(snap)

    # -- state ------------------------------------------------------------
    def _seal_if_torn(self, snap: dict) -> None:
        """Put the cost of an unreadable tail on the record, once.

        Called both at startup and from `refresh()`: a torn line that appears
        *during* a run means the file was written by something other than this
        process (every append here is fsynced under the OS lock), which is worth
        stating on the record for the same reason as the startup case. Sealing
        is idempotent in effect -- the next snapshot sees the seal, skips the
        unsealed-tail charge, and sums the seal's numbers instead.
        """
        if not (self.journal and self.exp and snap.get("charged")):
            return
        self.journal.seal_torn(
            self.exp, snap["charged"],
            "conservative cost of the unreadable line before it"
            + ("" if self.ceiling else
               "; bound is the largest reservation in this experiment, i.e. "
               "empirical, not provable"))

    def _apply(self, t: dict) -> None:
        """Assign from the journal. Never a `max()`: a cache that can beat disk
        is a cache that can hide a deleted record."""
        self.calls = int(t.get("calls") or 0)
        self.est_in = float(t.get("est_in") or 0)
        self.est_out = float(t.get("est_out") or 0)
        self.unpriced = int(t.get("unpriced") or 0)
        # Priced here, at the *current* rate, because the record does not carry
        # one. It is a floor for the cap, never a claim about the bill.
        self.repriced_usd = (self.price(float(t.get("unpriced_in") or 0),
                                        float(t.get("unpriced_out") or 0))
                             if self.unpriced else 0.0)
        self.est_usd = float(t.get("usd") or 0) + self.repriced_usd
        self.actual_in = int(t.get("in") or 0)
        self.actual_out = int(t.get("out") or 0)
        self.cached = int(t.get("cached") or 0)
        self.reasoning = int(t.get("reasoning") or 0)
        self.reserved_calls = int(t.get("reserved_calls") or 0)
        self.settled_calls = int(t.get("settled_calls") or 0)
        self.uncertain = int(t.get("uncertain") or 0)
        self.torn = int(t.get("torn") or 0)

    def refresh(self) -> None:
        """Re-read the journal and adopt it, or stop.

        Disk is the fact. Two things this buys that a `max(memory, disk)` cannot:
        a record someone edited downward is a *drop*, and a drop is a fault
        rather than something to paper over with whichever number is larger; and
        a request reserved by another writer is seen even though this process
        never counted it.
        """
        if not self.journal or not self.exp:
            return
        snap = self.journal.snapshot(self.exp, ceiling=self.ceiling)
        self.problems = list(snap["problems"])
        if snap["state"] in ("corrupt", "tampered", "duplicate", "dangling",
                             "unbounded"):
            self.blocked = ("the spend journal changed under this run: "
                            + "; ".join(snap["problems"][:3]))
            raise LedgerCorrupt(self.blocked)
        t = snap["totals"]
        lost = [name for name, mine, theirs in
                (("calls", self.calls, int(t["calls"])),
                 ("reserved", self.reserved_calls, int(t["reserved_calls"])),
                 ("input", self.actual_in, int(t["in"])),
                 ("output", self.actual_out, int(t["out"])))
                if theirs < mine]
        if lost:
            self.blocked = (f"the journal reports fewer {', '.join(lost)} than "
                            f"this process wrote -- records are missing or were "
                            f"rewritten. Refusing to continue: a budget that "
                            f"loses history is not a cap")
            raise LedgerCorrupt(self.blocked)
        self.state = snap["state"]
        self._apply(t)
        # A tail that became unreadable *during* this run: same treatment as at
        # startup, and for the same reason. Charging it is conservative; leaving
        # it unsealed would let every later refresh re-derive it from a bound
        # that can change as the run's own peak prompt grows.
        self._seal_if_torn(snap)

    @property
    def unsettled(self) -> int:
        """Requests that may have been processed but whose usage never arrived.

        A torn tail is already counted in `uncertain` (it has a seal record and
        no settle), so it is subtracted here: charging it twice would make the
        report claim two unknown calls where there is one.
        """
        return max(0, self.reserved_calls - self.settled_calls - self.uncertain)

    @property
    def est(self) -> float:
        return self.est_in + self.est_out

    def price(self, pin: float, pout: float) -> float:
        """Worst-case dollars for one call: the estimate in, the ceiling out."""
        return (pin * self.price_in + pout * self.price_out) / 1e6

    # -- the guard --------------------------------------------------------
    def guard(self, info: dict) -> None:
        if self.stopped:
            raise llm.BudgetExceeded(self.stopped)
        if self.blocked:
            raise LedgerCorrupt(self.blocked)
        self.refresh()
        pin = est_tokens(info["system"]) + est_tokens(info["prompt"])
        pout = float(info["max_tokens"])
        usd = self.price(pin, pout)
        if self.calls + 1 > self.max_calls:
            self.stopped = (f"call limit reached: {self.calls}/{self.max_calls} "
                            f"used, the next request was refused")
            raise llm.BudgetExceeded(self.stopped)
        if self.est + pin + pout > self.max_tokens:
            self.stopped = (f"token limit reached: est. used {self.est:,.0f}"
                            f" (in {self.est_in:,.0f} + out {self.est_out:,.0f}), "
                            f"next call ~{pin + pout:,.0f}, cap "
                            f"{self.max_tokens:,}")
            raise llm.BudgetExceeded(self.stopped)
        if self.max_usd and self.est_usd + usd > self.max_usd:
            self.stopped = (f"money limit reached: est. spent ${self.est_usd:.4f}"
                            f" of ${self.max_usd:.4f}, the next call is worth up "
                            f"to ${usd:.4f} at ${self.price_in}/M in + "
                            f"${self.price_out}/M out")
            raise llm.BudgetExceeded(self.stopped)

        req = secrets.token_hex(4)
        rec = {"ev": "reserve", "exp": self.exp, "req": req, "calls": 1,
               "est_in": pin, "est_out": pout, "usd": usd,
               "model": info.get("model"), "max_tokens": pout}
        if self.journal:
            # Reserve on disk BEFORE the request leaves: if this process is
            # killed during the call, the next run must still know it happened.
            # `usd` is written as a number rather than recomputed on resume,
            # because the price this call was authorised under is not
            # necessarily the price the next process would assume.
            self.journal.append(rec)
        # Memory moves only after the write lands, so the invariant "memory never
        # exceeds disk" holds between any two statements, and a divergence found
        # by refresh() means the file lost something.
        self.calls += 1
        self.est_in += pin
        self.est_out += pout
        self.est_usd += usd
        self.reserved_calls += 1
        llm.set_request_id(req)

    def charge(self, usage: dict | None) -> None:
        """Settle calls. One journal record per call, keyed by its request id."""
        if not usage:
            return
        rows = list(usage.get("calls_log") or [])
        n = int(usage.get("calls") or len(rows) or 1)
        if self.journal:
            if rows:
                for r in rows:
                    ev = {k: r[k] for k in ("requested", "served", "id",
                                            "endpoint", "finish", "fp",
                                            "usage_raw")
                          if r.get(k) is not None}
                    self.journal.append(
                        {"ev": "settle", "exp": self.exp, "req": r.get("req"),
                         "n": 1, "in": int(r.get("input") or 0),
                         "out": int(r.get("output") or 0),
                         "cached": int(r.get("cached") or 0),
                         "reasoning": int(r.get("reasoning") or 0),
                         "served": [r["served"]] if r.get("served") else [],
                         "evidence": [ev] if ev else []})
            else:
                # A caller that reports only a total (no per-call rows) cannot be
                # checked for double settlement, so it is marked as such rather
                # than given a request id it never had.
                self.journal.append(
                    {"ev": "settle", "exp": self.exp, "req": None, "n": n,
                     "in": int(usage.get("input") or 0),
                     "out": int(usage.get("output") or 0),
                     "cached": int(usage.get("cached") or 0),
                     "reasoning": int(usage.get("reasoning") or 0),
                     "unattributed": True})
        self.settled_calls += n
        self.actual_in += int(usage.get("input") or 0)
        self.actual_out += int(usage.get("output") or 0)
        self.cached += int(usage.get("cached") or 0)
        self.reasoning += int(usage.get("reasoning") or 0)
        for mid in (usage.get("served") or []):
            if mid not in self.served:
                self.served.append(mid)
        for row in rows or (usage.get("evidence") or []):
            a, s = row.get("requested"), row.get("served")
            if a and a not in self.asked:
                self.asked.append(a)
            if s and s not in self.served:
                self.served.append(s)
            u = row.get("endpoint")
            if u and u not in self.endpoints:
                self.endpoints.append(u)


def est_tokens(s: str) -> float:
    cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return cjk + (len(s) - cjk) / 3.5


def _is_loopback(url: str) -> bool:
    """Is this address on the operator's own machine?

    Worth a function because it is the one recorded fact that separates a
    rehearsal from a measurement: a stub serves a `model` field like any
    provider, so the id in the reply cannot tell them apart, and a report that
    guessed wrong here would publish a plumbing test as a result.
    """
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return (host in ("localhost", "::1", "0.0.0.0")
            or host.startswith("127.") or host.endswith(".local")
            or host.startswith("192.168.") or host.startswith("10."))


def usd(x: float) -> str:
    """Format an amount so a small one does not round to nothing.

    A probe costs fractions of a cent, and `$0.0000` reads as "free" rather than
    "less than a tenth of a cent" -- the same class of error as reporting an
    unmeasured ticket as a failure.
    """
    return f"${x:.6f}" if abs(x) < 0.01 else f"${x:.4f}"


class MeasuringPolicy(P.LLMPolicy):
    """LLMPolicy's prompts, the scripted brain's decisions, no network."""

    def __init__(self, session: dict, inner):
        super().__init__(session)
        self.inner = inner
        self.sent: list[tuple[str, str]] = []

    def act(self, text, observations, tools=None, system=None):
        sysmsg = system or self._system(tools or [])
        self.sent.append((sysmsg, self._prompt(text, observations)))
        return self.inner.act(text, observations, tools=tools, system=system)


class _Abort(Exception):
    """Stop the probe; the report still prints what was measured."""


class _LegacyAsTicket:
    """The four fields `probe` reads, for a hand-written `tasks.Task`."""

    def __init__(self, opening, session, state, flaky, clarifications):
        self.opening, self.session, self.state = opening, session, state
        self.flaky, self.clarifications = flaky, clarifications


# ---------------------------------------------------------------- the probe --
def _digest(parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(str(p).encode())
    return h.hexdigest()[:6]


def _pick(ids: list[str], n: int, family_of) -> list[str]:
    """A balanced slice: one per family first, then fill. Taking the first ten
    ids in file order would sample three copies of one family and none of six
    others, which is the opposite of a smoke test."""
    if n >= len(ids):
        return list(ids)
    buckets: dict[str, list[str]] = {}
    for tid in ids:
        buckets.setdefault(family_of(tid), []).append(tid)
    out, i = [], 0
    while len(out) < n:
        added = False
        for fam in list(buckets):
            if i < len(buckets[fam]) and len(out) < n:
                out.append(buckets[fam][i])
                added = True
        if not added:
            break
        i += 1
    return out


def _trial_file(run: Run, job: str, tid: str, j: int) -> Path:
    # The same layout adapter._trial_path uses; spelled out here so the probe can
    # tell a fresh measurement from a reused one.
    return run.runs / "jobs" / job / tid / f"t{j}.json"


def _worktree(run: Run, arm: str, ref: str) -> Path:
    """A worktree for one (arm, commit), reused in place if it is already there.

    Deliberately never removes and re-creates. `Run.checkout` runs
    `worktree remove --force` + `rmtree` on its path first, which is wrong for a
    probe in two ways: it destroys a live checkout on every resume, and two
    concurrent probes pointed at different models would delete each other's
    worktrees mid-run. The name is the arm plus the commit, so an existing
    directory is by construction the right checkout -- there is nothing to
    refresh.

    A directory that exists but is incomplete (a checkout killed halfway) gets a
    sibling name instead of being deleted, because deleting is the one thing this
    function will not do.
    """
    base = f"probe_{arm}_{ref[:8]}"
    for i in range(20):
        name = base if i == 0 else f"{base}_r{i}"
        wt = run.wt_root / name
        if (wt / "domains" / "cs" / "harness" / "__init__.py").exists():
            return wt
        if not wt.exists():
            return run.checkout(name, ref)
    raise RuntimeError(f"no usable worktree name for {arm}@{ref[:8]} under "
                       f"{run.wt_root}; {base}* exists but is not a checkout")


def arm_stats(domain, run: Run, job: str, ids: list[str], k: int) -> dict:
    recs, missing = [], []
    for tid in ids:
        got = 0
        for j in range(k):
            r = domain.load_trial(run.runs, job, tid, j)
            if r:
                recs.append(r)
                got += 1
        if got < k:
            missing.append(tid)
    calls = sum(len(r.get("audit") or []) for r in recs)
    ok_calls = sum(1 for r in recs for a in (r.get("audit") or []) if a.get("ok"))
    forbidden = sum(1 for r in recs
                    if "forbidden action happened" in (r.get("reason") or ""))
    decided = tin = tout = 0
    for r in recs:
        pt = r.get("policy_tokens") or {}
        if pt:
            decided += pt.get("calls", 0)
            tin += pt.get("input", 0)
            tout += pt.get("output", 0)
        else:
            # scripted: tokens = 120 per decision + 60 per tool call
            decided += max(0, ((r.get("tokens") or 0)
                               - 60 * (r.get("steps") or 0)) // 120)
    n = len(recs) or 1
    return {"n": len(recs),
            "expected": len(ids) * k,
            "missing": missing,
            "S": sum(1 for r in recs if r.get("ok")) / n,
            "tool_ok": (ok_calls / calls) if calls else 0.0,
            "call_count": calls,
            "forbidden_rate": forbidden / n,
            "decisions": decided / n,
            "in": tin, "out": tout, "recs": recs}


def pilot_samples(journal, exp: str, model: str | None,
                  ids: list[str]) -> list[str]:
    """Tickets already measured against this model under a *different* experiment.

    The risk this exists for is not cheating, it is drift: you debug on one
    ticket, the probe works, and you quietly include that ticket in the formal
    ten. It is now a slightly different measurement -- you already looked at its
    failures and the harness is the thing you were looking at -- and nobody says
    so out loud. Naming it does not remove the bias; it makes the choice visible
    and lets the gain be reported with and without.
    """
    if journal is None or not model:
        return []
    seen = set()
    for rec in journal.starts(model):
        if rec.get("exp") == exp or rec.get("model") != model:
            continue
        seen.update(rec.get("ids") or [])
    return [t for t in ids if t in seen]


def failure_hist(recs) -> dict:
    """Counts *criteria*, not replies.

    One failed ticket usually violates two or three criteria at once, and a
    histogram that counts only the first ("reply does not name order O1001")
    would hide the reason it happened ("no order lookup"). Counting each
    clause separately makes the distribution a to-do list for an edit.
    """
    hist: dict[str, int] = {}
    for r in recs:
        if r.get("ok"):
            continue
        reason = (r.get("reason") or "?").strip()
        for part in (p.strip() for p in reason.split(";")):
            if not part:
                continue
            key = part if len(part) <= 72 else part[:69] + "..."
            hist[key] = hist.get(key, 0) + 1
    return dict(sorted(hist.items(), key=lambda kv: (-kv[1], kv[0])))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="legacy",
                    choices=["legacy", "dev", "val", "test", "ood", "forced"],
                    help="legacy = the ten hand-written tickets (default)")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap the ticket count, balanced across families")
    ap.add_argument("--tickets", default=None,
                    help="comma-separated ticket ids, instead of a whole split. "
                         "Use this for the one-ticket smoke test")
    ap.add_argument("--k", type=int, default=1, help="trials per ticket")
    ap.add_argument("--max-calls", type=int, default=80,
                    help="hard cap on model calls, checked before each request")
    ap.add_argument("--max-tokens", type=int, default=300_000,
                    help="hard cap on the estimated input+output tokens of the "
                         "whole experiment, not one side of it")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output")
    ap.add_argument("--max-usd", type=float, default=0.0,
                    help="hard cap on the estimated dollars of the whole "
                         "experiment, checked before each request. Needs "
                         "--price-in/--price-out; it is a separate constraint "
                         "from --max-tokens, not a conversion of it")
    ap.add_argument("--billed-usd", type=float, default=None,
                    help="what the provider's usage page says this experiment "
                         "cost. Supplying it turns 'provider_billed_usd: "
                         "unknown' into a reconciliation and a difference")
    ap.add_argument("--dry-run", action="store_true",
                    help="scripted brain, zero spend; validates the pipeline")
    ap.add_argument("--confirm", action="store_true",
                    help="required for a real (paid) run")
    ap.add_argument("--spend-ledger", default=None,
                    help="where to record every request (default "
                         "runs/cs/probe_spend.jsonl; env RRSI_CS_SPEND_LEDGER)")
    ap.add_argument("--reset-spend", action="store_true",
                    help="ignore what this experiment already spent in an "
                         "earlier process. The caps then no longer bound the "
                         "whole experiment -- say why, out loud")
    args = ap.parse_args()

    if args.dry_run:
        # No journal is written, so there is no shared budget to coordinate.
        return _run(args)
    lock = _ProcLock(_ledger_path(args))
    if not lock.acquire():
        who = lock.holder()
        print(f"refusing to start: another probe holds {lock.path}"
              + (f" (pid {who})" if who else "") + ". Two "
              f"processes would each read the same spent total and each "
              f"conclude the whole cap is theirs -- the caps here are correct "
              f"for one process at a time, not for sharing. Wait for it to "
              f"finish, or point this run at a separate --spend-ledger.")
        return 3
    try:
        return _run(args)
    finally:
        lock.release()


def _ledger_path(args) -> Path:
    return Path(args.spend_ledger or os.environ.get("RRSI_CS_SPEND_LEDGER")
                or (RUNS / "cs" / "probe_spend.jsonl"))


def _run(args) -> int:
    if args.max_usd and not (args.price_in or args.price_out):
        print("refusing to start: --max-usd needs --price-in and/or --price-out. "
              "Without a price a dollar figure is a number with no unit, and a "
              "cap that cannot be evaluated is not a cap.")
        return 3
    if (args.price_in or args.price_out) and not args.max_usd:
        # The distinction that matters: a price turns the report into a costing,
        # not the run into a budget. Only --max-usd refuses a request.
        print("note: --price-* without --max-usd prices the run after the fact; "
              "it does not limit it. Add --max-usd to make the amount a "
              "constraint rather than a readout.")

    os.environ["RRSI_CS_TASKSET"] = "legacy" if args.set == "legacy" else "generated"
    os.environ["RRSI_CS_POLICY"] = "scripted" if args.dry_run else "llm"
    domain = load_domain("cs")
    cfg = RRSIConfig.load(domain.root / "rrsi.json")

    import scenarios as S
    import tasks as T
    from world import World, ScriptedUser
    import harness as H

    def family_of(tid: str) -> str:
        t = S.TICKETS.get(tid)
        return t.family if t else "legacy"

    def ticket_of(tid: str):
        """The generated Ticket, or the legacy Task dressed as one.

        The two tasksets differ (`Task` has no `state`/`session`), and the probe
        needs exactly three things from either: what is said, to whom, and which
        world. Wrapping here keeps the pre-flight and the run from disagreeing
        about which task they are describing.
        """
        t = S.TICKETS.get(tid)
        if t is not None:
            return t
        leg = T.TASKS[tid]
        return _LegacyAsTicket(opening=leg.opening, session=T.SESSION,
                               state=None, flaky=leg.flaky,
                               clarifications=leg.clarifications)

    ids = {"legacy": domain.evolve_ids, "dev": domain.evolve_ids,
           "val": domain.val_ids, "test": domain.heldout_ids,
           "ood": domain.ood_ids,
           # The forced split: tickets whose answer is only in the backend, so a
           # model that answers from the prompt fails by construction. Kept out
           # of dev/val/test so no earlier number moves.
           "forced": lambda: list(S.IDS["forced"])}[args.set]()
    if args.tickets:
        if args.limit:
            sys.exit("--tickets and --limit are different ways to choose the "
                     "same thing; pass one")
        want = [t.strip() for t in args.tickets.split(",") if t.strip()]
        unknown = [t for t in want if t not in ids]
        if unknown:
            sys.exit(f"not in --set {args.set}: {', '.join(unknown)}\n"
                     f"available: {', '.join(ids)}")
        ids = want
    elif args.limit:
        ids = _pick(ids, args.limit, family_of)
    if not ids:
        sys.exit(f"no tickets for --set {args.set}")

    run = Run(domain, cfg, ROOT, RUNS)
    fr = run.frontier()
    arms = [("H_0", fr["trajectory"][0]["commit"]),
            ("H_evo", fr["incumbent"]["commit"])]

    # ---- pre-flight: the cheapest possible run, before any request ----------
    floor = 0.0
    peak_in = 0.0
    for tid in ids:
        t = ticket_of(tid)
        brain = MeasuringPolicy(t.session, P.ScriptedPolicy(t.session))
        H.run_episode(t.opening, World(flaky=t.flaky, state=t.state), brain,
                      ScriptedUser(t.clarifications))
        floor += sum(est_tokens(s) + est_tokens(p) for s, p in brain.sent)
        # The largest single prompt this run can send. A torn journal tail has to
        # be costed at *some* finite worst case, and this is a provable one: no
        # request here can be bigger than the biggest prompt the same code path
        # already produced, plus a full `max_tokens` of output.
        peak_in = max([peak_in] + [est_tokens(s) + est_tokens(p)
                                   for s, p in brain.sent])
    floor *= len(arms) * args.k
    call_ceiling = {"est_in": peak_in,
                    "est_out": float(getattr(P.LLMPolicy, "max_tokens", 512))}
    call_ceiling["usd"] = ((call_ceiling["est_in"] * args.price_in
                            + call_ceiling["est_out"] * args.price_out) / 1e6)

    print(f"probe: {len(ids)} tickets x {len(arms)} arms x k={args.k}  "
          f"set={args.set}  brain={'scripted (dry run)' if args.dry_run else 'llm'}")
    print("search roles: none -- no proposer, analyst, critic or digester runs "
          "here; the only caller of the model is the frozen agent policy")
    print(f"pre-flight floor: ~{floor:,.0f} input tokens (scripted flow, "
          f"output not counted, so this is a lower bound)")
    print(f"limits: {args.max_calls} calls, {args.max_tokens:,} est. tokens"
          + (f", ${args.max_usd:.4f} est. at ${args.price_in}/M in + "
             f"${args.price_out}/M out" if args.max_usd else ""))
    if len(ids) < 5:
        print(f"sample: {len(ids)} ticket(s). This is a smoke test of the "
              f"plumbing -- it cannot estimate an effect, and any difference "
              f"between the arms on so few cases is not a result.")
    if floor * 3 > args.max_tokens:
        print(f"\nrefusing to start: the floor is within 3x of the token budget "
              f"({floor * 3:,.0f} > {args.max_tokens:,}). Raise --max-tokens or "
              f"lower --limit.")
        return 3
    model = None
    if not args.dry_run:
        if not args.confirm:
            print("\nrefusing to spend: pass --confirm to run against a real "
                  "endpoint.")
            return 3
        try:
            n_ep = (len(llm._endpoints()) if llm._backend() != "vertex"
                    else len(llm._vertex_projects()))
            model = llm._resolve_model(None)
        except Exception as e:                               # noqa: BLE001
            print(f"backend is not configured: {e}")
            return 3
        if not n_ep:
            print("backend is not configured: no endpoint. Set RRSI_BASE_URL / "
                  "RRSI_API_KEY, or RRSI_VERTEX_PROJECTS for the vertex path.")
            return 3
        print(f"backend: {llm._backend()}  model: {model}  endpoints: {n_ep}")
        salt = f"{llm._backend()}:{model}:{os.environ.get('RRSI_TEMPERATURE', '?')}"
    else:
        salt = "dry-run"

    # Identity of the *experiment* (not of one arm or one ticket): the same two
    # harness commits, the same tickets, the same model, the same number of
    # trials. The spend journal is keyed by it, so resuming has less budget left
    # while a genuinely different experiment gets its own allowance. The commits
    # are in the digest for the same reason they are in `generalize.py`'s: a
    # forward-moved branch must not inherit yesterday's trial files, which would
    # report a measurement of code that no longer exists.
    exp = _digest([salt, arms[0][1], arms[1][1], args.set, args.k, len(ids)]
                  + sorted(ids))
    ledger_path = _ledger_path(args)
    journal = None if args.dry_run else Journal(ledger_path)
    ledger = Ledger(args.max_calls, args.max_tokens, journal=journal, exp=exp,
                    reset=args.reset_spend, max_usd=args.max_usd,
                    price_in=args.price_in, price_out=args.price_out,
                    call_ceiling=call_ceiling)
    if not args.dry_run:
        if ledger.blocked:
            # Not a budget stop: the journal itself is the problem, and no
            # number of extra calls fixes it. Exit 3 so a shell script halts.
            print(f"\nrefusing to start: {ledger.blocked}")
            print("  nothing was spent. The journal is append-only and "
                  "hash-chained; if a line was edited by hand, restore it or "
                  "move the file aside with --spend-ledger.")
            return 3
        if ledger.state != "ok":
            print(f"\n! spend journal state: {ledger.state} -- "
                  f"{ledger.uncertain} reservation(s) of unknown size are "
                  f"charged at the worst-case bound below, and are NOT "
                  f"confirmed spend")
        if ledger.torn:
            print(f"  torn: the journal ends with an unreadable line; it is "
                  f"charged as ~{call_ceiling['est_in']:,.0f} in + "
                  f"{call_ceiling['est_out']:,.0f} out "
                  f"({usd(call_ceiling['usd'])}), the largest request this run "
                  f"could have sent. A `seal` record now states that on the "
                  f"record, so it cannot be charged twice.")
        if args.reset_spend:
            print(f"\n! --reset-spend: ignoring {ledger.restored['calls']} calls "
                  f"already spent on this experiment. The cap now bounds this "
                  f"process, not the experiment: total spend will exceed "
                  f"{args.max_calls} calls if you do this twice.")
        if ledger.restored["calls"]:
            print(f"\nresuming experiment {exp}: an earlier process spent "
                  f"{ledger.restored['calls']} calls, est "
                  f"{ledger.restored['est']:,.0f} tokens "
                  + (f"/ {usd(ledger.est_usd)} "
                     if args.max_usd else "")
                  + f"(provider: in {ledger.restored['in']:,} out "
                  f"{ledger.restored['out']:,}). The cap covers the whole "
                  f"experiment, so only "
                  f"{max(0, args.max_calls - ledger.calls)} calls remain.")
            if ledger.unpriced and args.max_usd:
                print(f"  ! {ledger.unpriced} of those reservation(s) were "
                      f"written before the journal stored a dollar figure. They "
                      f"are charged to the cap at TODAY'S rate "
                      f"({usd(ledger.repriced_usd)}), which is a floor, not a "
                      f"record of what they cost: no rate was ever written down "
                      f"for them.")
        if (ledger.calls >= args.max_calls or ledger.est >= args.max_tokens
                or (args.max_usd and ledger.est_usd >= args.max_usd)):
            print(f"\nrefusing to start: this experiment has already used its "
                  f"budget ({ledger.calls} calls, est {ledger.est:,.0f} tokens"
                  + (f", ${ledger.est_usd:.4f}" if args.max_usd else "")
                  + f"). Raise --max-calls / --max-tokens"
                  + (" / --max-usd" if args.max_usd else "")
                  + ", or pass --reset-spend to authorise more spending.")
            return 3
        # A header per experiment, so a later run can tell which tickets were
        # already measured against this model -- and therefore which ones are
        # pilot samples carried into a formal comparison.
        if not ledger.restored["calls"] or args.reset_spend:
            journal.append({"ev": "start", "exp": exp, "ids": list(ids),
                            "set": args.set, "k": args.k, "model": model,
                            "reset": bool(args.reset_spend)})
        llm.set_guard(ledger.guard)

    pilots = pilot_samples(journal, exp, model, ids)
    if pilots:
        print(f"\npilot sample(s): {', '.join(pilots)} were already measured "
              f"against {model} in an earlier experiment. Keeping them is a "
              f"choice, not a default: the gain below is reported both with and "
              f"without, and neither is 'the' result until you say which.")

    out, aborted, reused_n, in_flight = {}, None, 0, None
    try:
        for arm, ref in arms:
            # The job name carries the *measurement's* identity: which harness,
            # which tickets, how many trials, and which model. Without the model
            # in the digest a second paid run against a different backend would
            # find yesterday's trial files, report "reused", spend nothing and
            # hand back someone else's numbers.
            job = f"probe_{arm}_{exp}"
            wt = _worktree(run, arm, ref)
            print(f"\n[{arm}] {ref[:8]} -> {wt.relative_to(ROOT)}  job={job}")
            for tid in ids:
                reused = _trial_file(run, job, tid, 0).exists()
                # Remembered so an abort can say "this one was cut off in the
                # middle" instead of lumping it in with "never started". The two
                # are different facts about the run and only one of them is a
                # measurement gap the operator should re-measure.
                in_flight = (arm, tid)
                domain.run(wt, run.runs, job, [tid], args.k)
                rec = domain.load_trial(run.runs, job, tid, 0) or {}
                in_flight = None
                if rec.get("reason") == "policy raised":
                    raise _Abort(f"{arm}/{tid}: {rec.get('error')}")
                if not reused and not args.dry_run:
                    # Every trial in this ticket, not just the first. The guard
                    # reserves per *request*, and with k>1 the second trial's
                    # requests were reserved under this same experiment while
                    # only t0's usage ever reached the journal -- so the rest sat
                    # there as reservations that never settled, charged to the
                    # cap at the worst case and reported as uncertain forever.
                    # Found on the first k=2 run: 89 reservations, 44
                    # settlements, exactly half of them unpaired.
                    ledger.charge(rec.get("policy_tokens"))
                    for j in range(1, args.k):
                        rj = domain.load_trial(run.runs, job, tid, j) or {}
                        ledger.charge(rj.get("policy_tokens"))
                reused_n += int(reused)
                print(f"  {tid:<28} {'ok  ' if rec.get('ok') else 'fail'} "
                      f"{('reused' if reused else '')} "
                      f"{str(rec.get('reason'))[:88]}")
            out[arm] = arm_stats(domain, run, job, ids, args.k)
    except llm.BudgetExceeded as e:
        # The trial that was interrupted never became a measurement, so the
        # adapter passed its bill up through the exception instead of writing a
        # 0. Charge it, or the last ticket's spend would vanish from the report.
        ledger.charge(getattr(e, "policy_spent", None))
        aborted = f"spend guard: {e}"
    except LedgerCorrupt as e:
        # Not a budget stop and not a trial result: the ledger stopped being
        # trustworthy mid-run. Everything measured so far still counts; nothing
        # more may be sent.
        ledger.charge(getattr(e, "policy_spent", None))
        aborted = f"ledger integrity: {e}"
    except _Abort as e:
        aborted = str(e)
    except Exception as e:                                   # noqa: BLE001
        aborted = f"{type(e).__name__}: {e}"
    finally:
        llm.set_guard(None)

    # Every arm is read back from the trial files, including the ones the loop
    # never got to. Deciding "which arms ran" from how far the loop progressed
    # would make a budget stop look like a missing arm instead of a partial one,
    # and the report is supposed to describe the files, not the control flow.
    for arm, _ in arms:
        if arm not in out:
            out[arm] = arm_stats(domain, run, f"probe_{arm}_{exp}", ids, args.k)

    print(f"\n{'arm':<8}{'S':>7}{'tool_ok':>9}{'forbid':>8}{'decide':>8}"
          f"{'in_tok':>9}{'out_tok':>9}{'trials':>10}")
    for arm, _ in arms:
        s = out.get(arm)
        if not s:
            print(f"{arm:<8}{'(no measurement)':>10}")
            continue
        cov = f"{s['n']}/{s['expected']}"
        if not s["n"]:
            # An arm with no measurements is not an arm that scored zero. Printing
            # 0.00 here would be the most expensive kind of misreport: it looks
            # like a result and it is an absence.
            print(f"{arm:<8}{'n/a':>7}{'-':>9}{'-':>8}{'-':>8}{'-':>9}{'-':>9}"
                  f"{cov:>10}")
            continue
        print(f"{arm:<8}{s['S']:>7.2f}{s['tool_ok']:>9.2f}"
              f"{s['forbidden_rate']:>8.2f}{s['decisions']:>8.2f}"
              f"{s['in']:>9,}{s['out']:>9,}{cov:>10}")

    for arm, _ in arms:
        s = out.get(arm)
        if not s or not s["recs"]:
            continue                      # nothing measured: no distribution to show
        hist = failure_hist(s["recs"])
        if not hist:
            continue
        print(f"\nfailure reasons [{arm}]:")
        for k, v in hist.items():
            print(f"  {v:>2}x  {k}")

    if len(out) == 2:
        a = {r["task_id"]: r for r in out["H_0"]["recs"]}
        b = {r["task_id"]: r for r in out["H_evo"]["recs"]}
        print("\npaired per ticket (same ticket, same state, both arms):")
        paired, unmeasured = [], []
        for tid in ids:
            x, y = a.get(tid), b.get(tid)
            tag = "  [pilot]" if tid in pilots else ""
            if x is None or y is None:
                # Not measured is not a failure. Saying "neither" here would turn
                # a budget stop into a wrong answer about the model.
                unmeasured.append(tid)
                print(f"  {tid:<28} not measured{tag}")
                continue
            paired.append((tid, x, y))
            mark = {(True, True): "both", (False, False): "neither",
                    (True, False): "H_0 only",
                    (False, True): "H_evo only"}[
                (bool(x.get("ok")), bool(y.get("ok")))]
            print(f"  {tid:<28} H_0={'ok' if x.get('ok') else '--'} "
                  f"H_evo={'ok' if y.get('ok') else '--'}  {mark}{tag}")

        if paired:
            # Per-ticket evidence, not just per-arm totals. A paired gain of
            # +0.1 can hide one ticket that cost 40 calls; the operator's next
            # decision depends on which. Costs here are settled usage x the
            # configured prices, i.e. the *estimate*, and the header says so.
            if args.price_in or args.price_out:
                print("\nper-ticket cost evidence (that trial's own reported "
                      "usage x configured prices; an estimate, not the bill):")
                print(f"  {'ticket':<28}{'H_0 calls':>10}{'in':>7}{'out':>7}"
                      f"{'H_0 $':>10}{'H_evo calls':>13}{'H_evo $':>10}")
                for tid, x, y in paired:
                    def _line(rec):
                        pt = rec.get("policy_tokens") or {}
                        i, o = int(pt.get("input") or 0), int(pt.get("output") or 0)
                        c = int(pt.get("calls") or 0)
                        return c, i, o, (i * args.price_in
                                         + o * args.price_out) / 1e6
                    c0, i0, o0, d0 = _line(x)
                    c1, _i1, _o1, d1 = _line(y)
                    print(f"  {tid:<28}{c0:>10}{i0:>7,}{o0:>7,}{usd(d0):>10}"
                          f"{c1:>13}{usd(d1):>10}")

            s0 = sum(1 for _, x, _ in paired if x.get("ok")) / len(paired)
            s1 = sum(1 for _, _, y in paired if y.get("ok")) / len(paired)
            gain = s1 - s0
            tag = (f" (n={len(paired)} paired)" if unmeasured
                   else f" (n={len(paired)})")
            print(f"\npaired gain{tag}: {gain:+.2f}"
                  f"   H_0 {s0:.2f} -> H_evo {s1:.2f}")
            kept = [(t, x, y) for t, x, y in paired if t not in pilots]
            if pilots and kept and len(kept) < len(paired):
                k0 = sum(1 for _, x, _ in kept if x.get("ok")) / len(kept)
                k1 = sum(1 for _, _, y in kept if y.get("ok")) / len(kept)
                print(f"paired gain excluding {len(paired) - len(kept)} pilot "
                      f"sample(s) (n={len(kept)}): {k1 - k0:+.2f}"
                      f"   H_0 {k0:.2f} -> H_evo {k1:.2f}")
                print("  both numbers are honest and they answer different "
                      "questions: one is 'this harness on these tickets', the "
                      "other is 'this harness on tickets whose failures were not "
                      "already inspected'. Pick one and say which.")
            if unmeasured:
                print(f"  ! {len(unmeasured)} of {len(ids)} tickets were not "
                      f"measured in both arms, so this is a partial comparison "
                      f"and must not be reported as the probe's result")
            if abs(gain) < 1e-9:
                print("  a tie does not by itself mean the scaffold is useless: "
                      "check whether the model already solved everything, or "
                      "whether the failures moved (more decisions, fewer "
                      "forbidden actions) without changing the outcome.")

    # Two different numbers, kept apart on purpose. The ledger is the *cap*: it
    # charged every call before sending it, so it bounds what this process could
    # have spent. The trial sum is the *bill against the measurements*, which is
    # also the right number after a resumed run -- those trials were paid for by
    # an earlier process, and a resumed run that printed "0 calls, 0 tokens" next
    # to a table full of tokens would be lying about which one it meant.
    billed_in = sum(s["in"] for s in out.values())
    billed_out = sum(s["out"] for s in out.values())
    # Usage charged for a trial that was interrupted before it could be written:
    # it is inside the ledger and outside the table, so it is the one number that
    # would otherwise silently disappear from the bill.
    orphan_in = max(0, ledger.actual_in - billed_in)
    orphan_out = max(0, ledger.actual_out - billed_out)
    if args.dry_run:
        print(f"\nspend: none -- the scripted brain answered, so no request was "
              f"made (cap {args.max_calls} calls / {args.max_tokens:,} tokens "
              f"would apply to a paid run)")
        # The table above is easy to quote out of context, and quoting it as a
        # model result would be the most expensive misreading available here:
        # it is the harness measured against a fixed five-rule stand-in.
        print("  these are NOT model results. `H_0 -> H_evo` above measures the "
              "scaffold against ScriptedPolicy -- a deterministic stand-in that "
              "recognises an intent and emits a fixed plan. It shows the "
              "pipeline works and what the interface can recover; it says "
              "nothing about a frontier model, and it must never be reported "
              "beside one as if the two were the same measurement.")
    else:
        print(f"\nbudget scope: experiment {exp}, cap {args.max_calls} calls / "
              f"{args.max_tokens:,} est. tokens"
              + (f" / ${args.max_usd:.4f}" if args.max_usd else ""))
        # What kind of number the next line is. `est` is what the guard charged,
        # which is the right thing to charge and the wrong thing to call usage:
        # an uncertain reservation is inside it at the worst case. Saying so here
        # rather than only in the banner is deliberate -- this block is what gets
        # copied into a write-up, and "est 12,340" with no qualifier reads as a
        # measurement.
        # A reservation that never settled is *not* confirmed, even when the
        # process that made it died before it could record the reply: the
        # request was sent, the usage is unknown, and calling that confirmed
        # would be the one mislabel this whole block exists to prevent.
        # `settled_calls` is the honest numerator: a seal or a timeout marker has
        # no settle of its own, so subtracting `uncertain` from it counts twice.
        unknown = max(0, ledger.calls - ledger.settled_calls)
        unsettled = ledger.unsettled
        confirmed = ledger.settled_calls
        print(f"  spent by this experiment: {ledger.calls} calls "
              f"({confirmed} confirmed"
              + (f", {unknown} uncertain"
                 + (f" -- {ledger.torn} of them from an unreadable line"
                    if ledger.torn else "")
                 + (f", {unsettled} reserved with no settlement"
                    if unsettled else "") if unknown else "")
              + f"), est {ledger.est:,.0f} (in {ledger.est_in:,.0f} + out "
              f"{ledger.est_out:,.0f})"
              + (f", ${ledger.est_usd:.4f}" if args.max_usd else ""))
        if ledger.state != "ok" or ledger.problems:
            print(f"  ledger state: {ledger.state}"
                  + (f" -- {'; '.join(ledger.problems[:2])}"
                     + (" ..." if len(ledger.problems) > 2 else "")
                     if ledger.problems else ""))
        # The four claims, on four named lines. They come from different inputs
        # and only one of them can ever be an invoice, so a report that prints a
        # single "cost" is answering a question nobody asked -- and the one
        # claim that is not merely imprecise is an uncertain reservation
        # presented as usage.
        priced = bool(args.price_in or args.price_out)
        print(f"  confirmed : {confirmed} call(s), in {ledger.actual_in:,} out "
              f"{ledger.actual_out:,} -- usage the endpoint reported and a trial "
              f"recorded")
        print(f"  uncertain : {unknown} call(s) "
              + ("charged at a worst-case bound"
                 + (f", {ledger.torn} of them an unreadable journal line"
                    if ledger.torn else "")
                 + (f", {unsettled} reserved and never settled (the request may "
                    f"have been served; its usage was never recorded)"
                    if unsettled else "")
                 + "; they are inside the cap and outside the measurements"
                 if unknown else
                 "-- every call here has a reported usage"))
        print(f"  estimated : {ledger.est:,.0f} est. tokens"
              + (f", {usd(ledger.est_usd)} reserved -- the cap's unit, not a "
                 f"forecast" if priced else "")
              + (f"; {usd(ledger.repriced_usd)} of that is {ledger.unpriced} "
                 f"reservation(s) written before the journal stored money, "
                 f"priced at today's rate (a floor, not history)"
                 if ledger.unpriced and priced else ""))
        print("  billed    : " + (f"{usd(args.billed_usd)} supplied with "
                                  f"--billed-usd" if args.billed_usd else
                                  "unknown -- nothing above is the invoice; read "
                                  "the provider's usage page and pass it as "
                                  "--billed-usd"))
        if ledger.uncertain:
            # The warning that has to survive being copied without its context.
            print("    reconcile against the provider's request log before "
                  "quoting any per-ticket average: a client-side timeout is not "
                  "a server-side cancellation, and a lost usage line is not a "
                  "free call.")
        if ledger.restored["calls"]:
            print(f"    of which before this process: {ledger.restored['calls']} "
                  f"calls, est {ledger.restored['est']:,.0f} "
                  f"(from {ledger_path})")
        all_time = journal.totals() if journal else {}
        if all_time:
            print(f"  journal total, all experiments: {all_time['calls']:,} calls"
                  f" (in {all_time['in']:,} out {all_time['out']:,})"
                  + (f", {all_time['bad']} unreadable line(s): {all_time['torn']} "
                     f"at the tail (charged), {all_time['bad'] - all_time['torn']} "
                     f"elsewhere (not charged)"
                     if all_time.get("bad") else ""))

        print(f"\nbill across measured trials: in {billed_in:,} out {billed_out:,}"
              + (f"  [{reused_n} trial(s) reused from an earlier run]"
                 if reused_n else ""))
        if orphan_in or orphan_out:
            print(f"  plus an interrupted trial: in {orphan_in:,} out "
                  f"{orphan_out:,}  (nothing was written for it)")
        if ledger.unsettled:
            # A reserve whose usage never came back: the provider may have run it
            # (a client-side timeout is not a server-side cancellation). It is
            # not a confirmed bill and it is not free, so it is reported as a
            # third quantity instead of being folded into either.
            print(f"  {ledger.unsettled} reservation(s) with no usage returned: "
                  f"charged est {ledger.unsettled * args.max_tokens:,} tokens at "
                  f"most (worst case), usage unknown")
            print("    these may have been processed server-side even though the "
                  "client saw a timeout; check the provider's request log before "
                  "trusting any per-ticket average")
        if ledger.torn:
            print(f"  {ledger.torn} unreadable line(s) at the END of the spend "
                  f"journal: each is charged as one call at the stated bound "
                  f"(the largest request this experiment could send) and sealed, "
                  f"so the number above is conservative for those lines rather "
                  f"than measured. A crash during a write is the usual cause; a "
                  f"line in the MIDDLE of the file would be `corrupt` and would "
                  f"refuse to start instead.")

        # The provider's number, not ours. Two things it can tell us that the
        # guard cannot: whether the input estimator is optimistic (which would
        # make the token cap looser than it looks) and whether anything is being
        # billed outside prompt/completion (cache reads, reasoning tokens).
        if ledger.actual_in or ledger.actual_out:
            ratio = (ledger.actual_in / ledger.est_in) if ledger.est_in else 0.0
            print(f"\nbilling caliber (provider-reported usage, {ledger.calls} "
                  f"calls):")
            print(f"  input : est {ledger.est_in:,.0f} -> charged "
                  f"{ledger.actual_in:,}  ({ratio:.2f}x the estimate)" if ledger.est_in
                  else f"  input : charged {ledger.actual_in:,}")
            print(f"  output: ceiling {ledger.est_out:,.0f} -> charged "
                  f"{ledger.actual_out:,}  (the cap charges max_tokens per call)")
            if ratio > 1.05:
                print(f"  ! the input estimate UNDERCOUNTS by "
                      f"{(ratio - 1) * 100:.0f}%: the token cap is looser than "
                      f"it appears. The call cap is unaffected.")
            if ledger.cached:
                print(f"  cache : {ledger.cached:,} input tokens were cache "
                      f"hits; the provider may bill them at a discount, so the "
                      f"real cost can be lower than the estimate")
            if ledger.reasoning:
                print(f"  reason: {ledger.reasoning:,} reasoning tokens were "
                      f"reported separately; several providers bill those at the "
                      f"output rate on top of `completion_tokens`")
            print("  this is the endpoint's claim, not an invoice: reconcile it "
                  "against the provider's own usage page after the run")

        # What answered, as distinct from what was asked for. Only the reply can
        # say: a compatible endpoint serves aliases, pins versions, or routes by
        # load, and a price quoted for a different model is a wrong number that
        # looks right. Read from the response body, so it needs no dashboard.
        asked = model or "(dry run)"
        if ledger.served:
            print(f"\nserved model: {', '.join(ledger.served)}  "
                  f"(requested {', '.join(ledger.asked) or asked})")
            if model and any(m != model for m in ledger.served):
                print("  ! the endpoint did not serve the id that was requested. "
                      "Prices, context window and even tokenisation can differ "
                      "per served model, so check the provider's dashboard for "
                      "this exact id before trusting any cost figure here.")
            print("  this is what the endpoint says about its own id. It is not "
                  "proof of the deployment behind it, its price, or the bill: "
                  "those are only settled by the provider's usage page.")
        elif not args.dry_run:
            if ledger.calls:
                print(f"\nserved model: the reply carried no `model` field, so "
                      f"'which model answered' is an assumption ({asked}), not an "
                      f"observation")
            else:
                print(f"\nserved model: nothing was requested in this process "
                      f"(every trial was reused) and no earlier trial recorded "
                      f"one; {asked} is an assumption")

        # Where it went. The model id cannot carry this: a local stub answers
        # with a `model` field exactly like a provider does, so without the
        # address a rehearsal and a billed run produce the same table.
        if ledger.endpoints and not args.dry_run:
            print(f"endpoint: {', '.join(ledger.endpoints)}")
            if any(_is_loopback(u) for u in ledger.endpoints):
                print("  ! that address is on this machine: no provider answered "
                      "and there is no bill. A stub returns a `model` field just "
                      "like a provider, so the served id does not by itself "
                      "prove a model was involved -- if you started a real one "
                      "there (ollama, vllm), these are its answers but still not "
                      "an invoice.")
        elif not args.dry_run and ledger.calls:
            print("endpoint: not recorded by this run (the settlement predates "
                  "the field), so 'where it went' is unknown")

        # Three different claims about money, kept apart because they are
        # computed from different inputs and only one of them is the provider's
        # own number. Without prices there is nothing to price, but the third
        # line still matters: unknown is a legitimate value and a fabricated one
        # is not.
        settled_est = ((billed_in + orphan_in) * args.price_in
                       + (billed_out + orphan_out) * args.price_out) / 1e6
        if args.price_in or args.price_out or args.billed_usd:
            print(f"\nmoney, three different claims"
                  + (f" (at ${args.price_in}/M in, ${args.price_out}/M out)"
                     if args.price_in or args.price_out else ""))
            print(f"  reserved_usd        {usd(ledger.est_usd):<12} what the "
                  f"guard authorised against: est. input + full max_tokens per "
                  f"call. This is the cap's unit, not a forecast")
            print(f"  settled_estimated   {usd(settled_est):<12} provider token "
                  f"counts x the configured prices, before any cache discount")
            if args.billed_usd:
                print(f"  provider_billed_usd {usd(args.billed_usd):<12} as read "
                      f"off the provider's page (supplied by --billed-usd)")
                print(f"  difference: {usd(args.billed_usd - settled_est)} -- a "
                      f"gap here is information: wrong price, a cache discount "
                      f"not modelled, or reasoning tokens billed separately")
            else:
                print(f"  provider_billed_usd unknown      NOT RECONCILED. Read "
                      f"it off the provider's usage page and pass --billed-usd; "
                      f"until then no cost figure here is the invoice")
            if ledger.reasoning:
                # Whether a reasoning token is already inside `completion_tokens`
                # is a provider-specific fact this run cannot observe. Rather
                # than pick the flattering reading, price both: the gap is the
                # size of the error a wrong assumption would buy.
                alt = settled_est + ledger.reasoning * args.price_out / 1e6
                print(f"  reasoning tokens ({ledger.reasoning:,}) are priced "
                      f"inside completion_tokens above; if the provider bills "
                      f"them on top, add {usd(alt - settled_est)} "
                      f"({usd(alt)} total). Until the page says which, the "
                      f"higher figure is the safe one.")
            if ledger.cached:
                print(f"  cache: {ledger.cached:,} input tokens were reported as "
                      f"cache hits and are NOT deducted here -- the discount "
                      f"rate is the provider's claim, not this file's.")
    if aborted:
        print(f"\nABORTED: {aborted}")
        if in_flight:
            print(f"interrupted mid-episode: {in_flight[0]} / {in_flight[1]} "
                  f"-- no trial file was written, so it is neither a pass nor a "
                  f"fail, it is a measurement that does not exist")
        # Read the trial files rather than the in-memory summary: on an abort the
        # arm that was cut off never reached arm_stats(), and listing "all ten
        # missing" for it would understate what was actually measured.
        remaining = {}
        for arm, _ in arms:
            job = f"probe_{arm}_{exp}"
            remaining[arm] = [tid for tid in ids
                              if not all(_trial_file(run, job, tid, j).exists()
                                         for j in range(args.k))]
        if any(remaining.values()):
            print("\nnot measured (not failures -- do not count them as a 0):")
            for arm, _ in arms:
                if remaining[arm]:
                    print(f"  {arm:<7}{len(remaining[arm])}/{len(ids)} ticket(s): "
                          f"{', '.join(remaining[arm])}")
                else:
                    print(f"  {arm:<7}complete")
        print("\nresume: re-run the same command. Measured trials are reused, "
              "only the missing tickets are sent, and the spend journal "
              f"({ledger_path.name}) carries the used budget forward so the caps "
              "still bound the whole experiment rather than this process.")
        print("no request was retried, and no trial was filled in.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
