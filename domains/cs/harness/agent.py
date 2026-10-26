"""The customer-service control loop. This is the file that evolves.

The loop is deliberately staged: four named seams where a mechanism can attach.
As shipped (`H_0`) every seam is naive, which is what gives the run somewhere to
go:

    _before_call     parameter validation      -- trusts the planner's arguments
    _call_with_retry tool invocation            -- one attempt, no retry
    _on_error        failure handling           -- gives up on the first error
    _split_goals     task decomposition         -- treats the message as one goal

The policy is frozen and only ever answers with a tool call or a final reply, so
every improvement has to come from what this file does with those answers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import prompts

TOKENS_PER_STEP = 120          # one policy decision
TOKENS_PER_CALL = 60           # one tool round trip
MAX_STEPS = 12                 # hard stop, so a bad loop cannot hang a trial


@dataclass
class Episode:
    answer: str = ""
    turns: int = 0             # assistant messages sent to the user
    tokens: int = 0            # simulated policy cost of the episode
    steps: int = 0             # tool calls actually issued
    notes: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.answer) and self.tokens > 0


# --------------------------------------------------------------------- seams --
def _before_call(world, step: dict, ctx: dict):
    """Parameter validation. H_0 trusts whatever the planner produced."""
    return None


def _call_with_retry(world, step: dict, ctx: dict) -> dict:
    """Tool invocation. H_0 issues exactly one call."""
    return world.call(step["tool"], step.get("args") or {})


def _on_error(result: dict, ctx: dict) -> dict:
    """Failure handling. H_0 gives up and apologizes."""
    return {"action": "give_up"}


def _split_goals(text: str) -> list[str]:
    """Task decomposition. H_0 treats the whole message as one goal."""
    return [text]


# ---------------------------------------------------------------------- loop --
class _Run:
    def __init__(self, world, policy, user):
        self.world, self.policy, self.user = world, policy, user
        self.answers: list[str] = []
        self.turns = 0
        self.tokens = 0
        self.notes: list[str] = []

    def goal(self, text: str) -> None:
        observations: list[dict] = []
        for _ in range(MAX_STEPS):
            step = self.policy.act(text, observations, tools=self.world.schema(),
                                   system=self._system())
            self.tokens += TOKENS_PER_STEP
            if "final" in step:
                self.answers.append(str(step["final"]))
                return

            pre = _before_call(self.world, step, {"text": text, "run": self})
            if pre and pre.get("action") == "ask":
                reply = self.user.answer_clarification(pre.get("prompt", ""))
                self.turns += 1
                self.notes.append(f"asked: {pre.get('prompt')!r} -> {reply!r}")
                if reply is None:
                    self.answers.append(pre.get("prompt", ""))
                    return
                # The clarification is folded into the request and the planner is
                # re-run from the top: the frozen brain cannot revise its own plan.
                text = f"{text} {reply}".strip()
                observations = []
                continue

            result = _call_with_retry(self.world, step, {"text": text, "run": self})
            self.tokens += TOKENS_PER_CALL
            if not result.get("ok"):
                outcome = _on_error(result, {"text": text, "step": step, "run": self})
                if outcome.get("action") == "call":
                    extra = self.world.call(outcome["tool"], outcome.get("args") or {})
                    self.tokens += TOKENS_PER_CALL
                    observations.append(extra)
                    self.answers.append(self.policy.compose(observations))
                    return
                observations.append(result)
                self.answers.append(self.policy.compose(observations))
                return
            observations.append(result)

        self.notes.append(f"hit MAX_STEPS on {text!r}")
        self.answers.append(self.policy.compose(observations))

    def _system(self) -> str:
        tools = "\n".join(f"- {t['name']}({', '.join(t['required'])}): {t['desc']}"
                          for t in self.world.schema())
        return prompts.SYSTEM.replace("{tools}", tools)


def run_episode(opening: str, world, policy, user) -> Episode:
    run = _Run(world, policy, user)
    goals = _split_goals(opening)
    for g in goals:
        run.goal(g)
    return Episode(answer="\n".join(a for a in run.answers if a),
                   turns=run.turns, tokens=run.tokens, steps=world.calls,
                   notes=run.notes + [f"goals={len(goals)}"])


def dump_episode(ep: Episode) -> str:
    return json.dumps({"answer": ep.answer, "turns": ep.turns,
                       "tokens": ep.tokens, "steps": ep.steps,
                       "notes": ep.notes}, ensure_ascii=False)
