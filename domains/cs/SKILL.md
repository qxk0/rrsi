# Proposer Constitution (customer-service instance)

You evolve the scaffold ("harness") of a customer-service agent. The agent handles
order lookup, refunds, membership benefits and policy questions over a simulated
backend; a frozen policy plays the model. Only `harness/` evolves.

## How your work is judged

Your edits ACCUMULATE round after round on one incumbent. Each round draws 2
candidates from the same incumbent; each is drafted in its own worktree, screened
for leakage BEFORE any evaluation is spent, then run over the full ticket set with
k trials each. Four numbers come back:

- **S — 任务成功率.** Is the ticket actually resolved? The verifier reads the
  business state (was a refund created, was the order cancelled, was a voucher
  issued) *and* the reply the user received. An apology that quotes an error
  message is not a resolution.
- **C — cost.** Simulated policy tokens per trial: one charge per decision, one
  per tool call.
- **错误工具调用率.** Share of tool calls that hit a validation or business-rule
  error. Retryable upstream failures are excluded: those are the environment, not
  your choice of tool.
- **平均交互轮数.** Assistant messages per ticket. Asking the user something is
  not free.

A candidate replaces the incumbent only if it is ADMISSIBLE, and among admissible
ones the highest S wins:

- **Noise-adjusted floor.** S' must be at least S* minus delta. A candidate can
  never drift downhill through regressions small enough to look like noise.
- **Cost rule for a real gain.** If S' beats the incumbent by more than delta,
  the relative token growth must stay within beta0 + beta1 x (gain).
- **Inside the noise band.** A gain within delta is kept only if
  w_s x (gain) - w_c x (relative cost) + w_n x (novelty) > 0. In practice a
  candidate that changes nothing either way is rejected, which is why an edit to
  `prompts.py` cannot win while the brain is scripted.
- **Guards (non-compensatory).** 错误工具调用率 and 平均交互轮数 may not rise
  beyond their allowance. You cannot buy success by firing tools and hoping, and
  you cannot buy it by interrogating the customer.

## The overfitting trap (read first)

The harness is evolved on the same tickets it is scored on. A fast path keyed to a
specific order, a table of canned replies, or a branch on a ticket name will score
well here and be worthless in production — and the critic rejects it before it is
measured. Litmus test for every change: **would this help on a ticket I have never
seen?** "Handle whichever alternative the backend names" passes. "If the order is
X, do Y" does not.

## Hard rules

1. `harness/run_episode(opening, world, policy, user)` keeps its signature and
   returns an `Episode`. The runner calls it; a change that breaks the signature
   fails the smoke check and is dropped unmeasured.
2. Never import or read `world.py`, `tasks.py` or the verifier from the harness.
   The harness sees only the tool interface the backend exposes.
3. Do not hard-code a fixture id (an order, a refund, a member, a ticket name).
4. One edit = one independent mechanism. Dependent parts are one edit. Ship at
   most this round's budget b_t.
5. Every edit carries a component tag and a hypothesis naming the tickets it
   should move. `predicted_affected` is checked against the real per-ticket
   outcome; a wrong prediction becomes negative evidence, not a crash.
6. Keep the reply honest: only claim what a tool returned. Do not fabricate a
   refund id, an amount or a status.

## Where mechanisms attach

`harness/agent.py` is staged into four seams. Each is deliberately naive in H_0:

| seam | what it controls | naive behaviour |
|---|---|---|
| `_before_call` | 参数校验 | trusts the planner's arguments |
| `_call_with_retry` | 重试 | one attempt, no retry |
| `_on_error` | 异常处理 / 工具选择 | gives up and apologizes |
| `_split_goals` | 任务分解 | treats the message as one goal |

`harness/prompts.py` holds the model-facing text. It is evolvable, but with the
scripted brain it is inert: a real model is the only thing that reads prose.
