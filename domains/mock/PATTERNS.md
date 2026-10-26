# Pattern Library — mock instance (reference, not an allowlist)

Mechanism families for a one-function answer harness, with the generic trap that
each one carries. Adopt, adapt, ignore, or invent formats not listed here.

## 1. Operation dispatch

The harness branches on `task["op"]`. Every operation it does not branch on
falls through to the same fixed fallback, which is exactly why whole groups of
tasks fail together.

Mechanisms: one branch per operation the suite exercises; a dispatch table
`{op: fn}` so adding an operation is one entry; normalising operands before the
branch (`int()` for arithmetic, `str()` for text) instead of inside each branch.

Generic trap: a dispatch that swallows unknown operations silently. Prefer an
explicit fallback so a missing branch shows up as a wrong answer, not a crash.

## 2. Output plumbing

`answer()` is the single choke point between a computed value and the string the
verifier compares.

Mechanisms: `str()` coercion in exactly one place; stripping whitespace; rejecting
`None` before it reaches the verifier; type-aware formatting so arithmetic
results never render as `12.0`.

Generic trap: broadening `answer()` until it changes answers that already pass.
A formatter that "improves" a correct value into a wrong one loses trials quietly
— the floor catches it, but only after the evaluation is paid for.

## 3. Cost

`TOKENS` is a module constant the runner reads. It is the harness's declared cost
per trial.

Mechanisms: lowering it when a change genuinely does less work; keeping it
accurate rather than aspirational.

Generic trap: declaring a lower cost than the work implies. The cost rule exists
to make "cheaper at equal score" a legitimate winning edit, not a free one.

## 4. Structural mechanisms (skill / memory / client_tool / subagent)

The toy harness has none of these. Adding a general, useful one is the only way
to earn the novelty term inside the noise band: e.g. a small registry of operation
handlers, or a memo table keyed by the operation *shape* rather than by task id.

Generic trap: a memo that persists task-specific values. Keyed by task identity it
is memorisation, and the critic rejects it; keyed by (op, operand types) it is a
legitimate cache.
