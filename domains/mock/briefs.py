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
"""Role briefs for the mock instance.

Every role gets the same short text: say what the toy domain is so the prompts
read naturally. With the scripted fake backend these strings are only context.
"""

_HARNESS = """The harness is a single Python module, `agent.py`, exposing
`solve(task) -> str` plus a `TOKENS` constant. A frozen runner imports it once
per trial and compares its answer with the verifier's expected string. The task
set mixes three operations; the starting harness implements only one of them,
so uncovered operations return a fixed fallback and score zero."""

BRIEFS = {
    "analyst": _HARNESS + """
Read the per-task table: failing tasks all fail on the same fallback answer.""",
    "digester": _HARNESS + """
Each rendered trace shows the single call the runner made and the verdict.""",
    "proposer": _HARNESS + """
You edit `agent.py` in place. A change is judged on the fraction of trials it
converts from wrong to right, minus any trial it breaks.""",
    "critic": _HARNESS + """
The only leakage that matters here is encoding the task table itself into the
harness instead of a general operation it can perform.""",
}
