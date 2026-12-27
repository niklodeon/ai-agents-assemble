"""Level 2+: the agent loop. The model decides the next step each turn.

Goal -> Decide -> Act -> Observe -> Decide again -> Done
"""
from __future__ import annotations

import json

from .llm import LLM
from .tools import TOOLS


def run_agent(llm: LLM, goal: str, max_steps: int = 5, verbose: bool = True) -> str:
    messages = [{"role": "user", "content": goal}]  # state
    for step in range(1, max_steps + 1):  # termination condition #1: step budget
        decision = llm(messages)  # Decide
        if "final" in decision:  # termination condition #2: model says done
            if verbose:
                print(f"[{step}] DONE: {decision['final']}")
            return decision["final"]

        name, args = decision.get("action"), decision.get("args", {})
        tool = TOOLS.get(name)
        if tool is None:  # guard against hallucinated tools
            observation = f"error: unknown tool {name!r}"
        else:
            try:
                observation = json.dumps(tool(**args))  # Act
            except TypeError as exc:  # bad arguments
                observation = f"error: {exc}"
        if verbose:
            print(f"[{step}] ACT {name}({args}) -> OBSERVE {observation}")

        messages.append({"role": "assistant", "content": json.dumps(decision)})
        messages.append({"role": "user", "content": f"Observation: {observation}"})

    return "Stopped: step budget exhausted before the goal was met."
