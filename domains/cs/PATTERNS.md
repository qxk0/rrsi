# Pattern Library — customer-service instance (reference, not an allowlist)

Known mechanism families for a multi-tool service agent, with the generic trap
each one carries. Adopt, adapt, ignore, or invent formats not listed here.

## 1. Argument validation before dispatch

The planner guesses arguments from free text. A missing id is not an error the
user should see; it is a question to ask.

Mechanisms: validate against the tool's declared `required` fields before calling;
ask for the first missing one with the backend's own label; fold the answer into
the request and re-plan.

Generic trap: asking one question per missing field, one round trip each. Ask for
everything you can in one turn, and never ask for something the session already
knows.

## 2. Routing a blocked call to the alternative

A business rule refusal is not a dead end. The backend's `hint` names the action
that would work — cancel instead of refund, look up the existing refund instead of
creating another, consult the policy instead of retrying.

Mechanisms: read `hint.alternative` and dispatch it yourself; carry over any id the
hint supplies (`refund_id`); when there is no alternative, explain the rule from
the policy article rather than echoing the error code.

Generic trap: treating every error the same. `TRANSIENT` wants a retry,
`VALIDATION` wants a question, `INVALID_STATE` wants a different action, and
`NOT_FOUND` usually wants the user to re-check what they typed.

## 3. Bounded retry

Upstream flakiness is recoverable; a business refusal is not. Retry the first,
never the second.

Mechanisms: retry only on a retryable code, with a small fixed bound; keep the
retry inside the call seam so the policy never sees it and the user never pays for
it.

Generic trap: unbounded retry. Every loop needs an exit, and a retry that hides a
permanent failure turns one error into a timeout.

## 4. Decomposition of a multi-goal message

One message can ask for two things. A single-goal pipeline silently does the
first and stops.

Mechanisms: split on explicit connectives; run one sub-goal per clause; merge the
replies in order.

Generic trap: splitting on anything that looks like a conjunction, including
within a single request ("退款并且不要退到原卡" is one goal, not two). Prefer
explicit connectives over bare punctuation.

## 5. Context and honesty

The reply is the only thing the user sees. Anything the harness adds to it must
trace back to a tool result.

Generic trap: filling a gap with plausible text — a refund id that was never
issued, a delivery date that was never returned. On this suite that fails the
verifier; in production it is the expensive kind of wrong.
