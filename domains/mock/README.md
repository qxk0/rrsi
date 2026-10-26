# Mock instance — run the whole loop offline

A self-contained domain that drives `rrsi/loop.py` end to end with **no API key,
no container and no benchmark download**. It exists to answer one question that
the three official instances cannot answer cheaply: *does the machinery actually
turn?*

```bash
python3 domains/mock/run_demo.py            # first run
python3 domains/mock/run_demo.py --reset    # start over (archives the old run)
```

Takes about ten seconds. `--reset` never deletes: the previous state is renamed
to `runs/mock.archived-<HHMMSS>`.

## What is being evolved

`harness/agent.py`, one file, exposing `solve(task) -> str` and a `TOKENS`
constant. The eight tasks in `tasks.py` use three operations; the starting
harness implements one of them, so the base score is 4/8. Everything outside
`harness/` is frozen: the task set, the expected answers, the runner.

## What one run demonstrates

Two rounds, two candidates each, four instructive outcomes:

| candidate | edit | outcome | decided by |
|---|---|---|---|
| `r0A` | adds a `mul` branch | **ACCEPTED**, S 0.50 → 0.875 | genuine gain above `delta`, cost rule satisfied |
| `r0B` | breaks `answer()` | **REJECTED**, S = 0.0 | noise-adjusted floor `S' ≥ S* − delta` |
| `r1A` | adds a `concat` branch | **ACCEPTED**, S 0.875 → 1.0 | second genuine gain |
| `r1B` | embeds a task table | **`critic_reject`**, never evaluated | deterministic leakage precheck |

You also see the regularizers fire on their own: `b_t` anneals 4 → 3 across the
two rounds, and round 1's prune set correctly names `output_plumbing` — the
component whose only measured edit was `r0B`, which lost 0.5. That came out of
`History.prune_set`, not from anything the demo told it.

## The seven steps, and the artifact each one leaves

`Run.round(t)` in `rrsi/loop.py`:

| step | call | artifact under `runs/mock/` |
|---|---|---|
| 1 `F_t ← Analyze(H_t, D)` | `analyst.analyze` → `digester.digest_task` | `r<t>/analysis/report.json`, `analysis/digests/*.json` |
| 2 `b_t` | `schedule.edit_budget` | logged; `r<t>/directives.json` |
| 3 `σ_t, T_t, U_t, E_t, B_t` | `history.stall_flag / exploration / prune_set` | `directives.json` |
| 4 draft `m` candidates | `propose.propose` + `critic.review` + `domain.smoke` | `r<t>/<V>/proposal.json`, `diff.patch`, `critic.json`, `smoke.json`, `prep.json` |
| 5 `Evaluate(H', D, k)` | `evaluate.evaluate` → `domain.run/score` | `jobs/<job>/<task>/t<j>.json` |
| 6 admissibility + argmax | `selection.select_round` | `r<t>/decisions.json` |
| 7 `H_{t+1}` | `gitops.fast_forward` | `frontier.json`, `history.jsonl`, branch `evolve/mock` |

## Inspecting a finished run

```bash
python3 rrsi.py --domain mock status          # frontier, b_t schedule, history
git log --oneline evolve/mock                 # each incumbent is a commit
git diff <H_0>..evolve/mock -- domains/mock/harness
cat runs/mock/r0/decisions.json               # the acceptance reasons, verbatim
```

## How the model roles are faked

`fake_llm.py` rebinds `generate` in the four modules that imported it
(`rrsi.propose`, `rrsi.analyst`, `rrsi.digester`, `rrsi.critic`). Nothing under
`rrsi/` is modified to make this work, and the scripts are stateless: the turn is
recovered by counting the `[you]` markers the caller already appended to the
prompt transcript, so a retried call replays the same step instead of drifting.

Each script is asserted against the live harness source before it is used, so a
script that no longer matches fails loudly instead of spinning the 40-turn action
loop.

## What this does and does not prove

It proves the plumbing: worktree isolation, the critic gate running before any
evaluation, resume-safe trial files, the floor / cost rule / argmax, history
attribution, fast-forwarding the branch, and the frontier bookkeeping.

It proves nothing about RRSI as a method — there is no policy model, no real
trajectory, and the four candidates are authored, not proposed. For the actual
claim you need `domains/coding`, `domains/workspace` or `domains/eng` and their
benchmarks.

## A Windows detail worth knowing

The demo is what surfaced this: `git rev-parse <ref>:<path>` (the harness tree
hash) only accepts forward slashes, but `Run.harness_rel` was built with
`os.path.normpath`, which on Windows yields `domains\mock\harness`. Git failed,
`rev-parse` echoed its argument, `tree_hash` truncated the echo to twelve
characters, and the frontier recorded that as a hash — surfacing much later as an
incomprehensible "harness tree != frontier" mismatch at the next round.

Fixed in two places: `run.harness_rel` now uses `posixpath.normpath` (still
collapsing the `..` in domains whose `harness_path` points outside their own
directory), and `gitops.tree_hash` raises with git's stderr instead of returning
whatever ended up on stdout.
