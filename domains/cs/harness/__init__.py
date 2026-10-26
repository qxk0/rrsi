"""The evolvable customer-service harness.

Everything in this package is fair game for the proposer: control flow, tool
dispatch, validation, failure handling, decomposition, prompting. Nothing outside
it may be edited -- `world.py` is the business backend, `policy.py` is the frozen
brain, `tasks.py` is the benchmark.

    run_episode(opening, world, policy, user) -> Episode
"""

from .agent import Episode, run_episode          # noqa: F401
