"""A deliberately weak toy agent harness.

This file is the evolvable object. Everything else in the mock domain (the
tasks, the verifier, the runner) is frozen; only this directory is edited by
the proposer and committed per candidate.

`solve` is the whole policy: it adds, and answers a fixed fallback for every
other operation. Evolve it and the score moves, which is all the loop needs.
"""

TOKENS = 400


def answer(value):
    return str(value)


def solve(task):
    op = task["op"]
    if op == "add":
        return answer(int(task["a"]) + int(task["b"]))
    return "unsupported"
