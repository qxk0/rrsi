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
"""The mock evolve set: eight toy tasks over three operations.

Deterministic, instant, and free. Three of the eight tasks use an operation the
starting harness does not implement, so the score has somewhere to go.
"""

TASKS = {
    "t01": {"op": "add", "a": 3, "b": 4},
    "t02": {"op": "add", "a": 10, "b": 5},
    "t03": {"op": "add", "a": -2, "b": 7},
    "t04": {"op": "add", "a": 0, "b": 0},
    "t05": {"op": "mul", "a": 3, "b": 4},
    "t06": {"op": "mul", "a": 6, "b": 7},
    "t07": {"op": "mul", "a": 2, "b": 9},
    "t08": {"op": "concat", "a": "ab", "b": "cd"},
}

# The starting harness answers add / not-add, so the base score is 4/8 = 0.50.
BASE_SCORE = 0.5


def expected(task: dict) -> str:
    """The reference answer, i.e. the frozen verifier of this toy domain."""
    op = task["op"]
    if op == "add":
        return str(int(task["a"]) + int(task["b"]))
    if op == "mul":
        return str(int(task["a"]) * int(task["b"]))
    if op == "concat":
        return str(task["a"]) + str(task["b"])
    raise ValueError(f"unknown op {op!r}")
