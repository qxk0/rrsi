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
"""Role briefs: what each search role is looking at in this instance."""

_HARNESS = """The harness is a Python package (`harness/`) wrapping a FROZEN
policy. Per episode the harness receives one user message, asks the frozen
policy for a next action, executes the tool call against a simulated
customer-service backend (orders, refunds, membership, policy KB), feeds the
result back, and finally sends one reply. The policy only ever answers with a
tool call or a final reply: it never validates arguments, never retries, never
splits a two-part request, and gives up on the first error. Every one of those
gaps has to be closed inside the harness, or not at all.

The backend returns TYPED errors: VALIDATION (a required argument is missing),
NOT_FOUND, INVALID_STATE (a business rule blocked the call, and `hint` names the
alternative action and any id to use), TRANSIENT (upstream flakiness, retryable).
A hint is the backend telling the harness what to do next -- reading it is the
difference between finishing the ticket and apologizing."""

BRIEFS = {
    "analyst": _HARNESS + """

Cluster the failures by the mechanism that would have prevented them: missing
parameter, blocked business rule with an unused hint, upstream flakiness, or a
message that asked for two things at once.""",
    "digester": _HARNESS + """

Each trace shows the tool calls in order, the error code of each failed call,
and the final reply, so you can see exactly where the flow stopped.""",
    "proposer": _HARNESS + """

You edit only `harness/`. The four seams in `agent.py` (`_before_call`,
`_call_with_retry`, `_on_error`, `_split_goals`) are where mechanisms attach.
Do not special-case a ticket, an order id or a refund id: the critic rejects any
harness that contains one, and the run is scored on tickets you cannot see.""",
    "critic": _HARNESS + """

The leakage that matters here is a harness carrying fixture data from the evolve
set -- an order id, a refund id, a ticket name, or a lookup table of answers --
instead of a general procedure for any ticket.""",
}
