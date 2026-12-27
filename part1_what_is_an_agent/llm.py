"""A tiny LLM interface so every example runs offline or against a real model.

An LLM here is any callable: list[message] -> decision dict, where a decision is
either {"action": "<tool>", "args": {...}} or {"final": "<answer>"}.
"""
from __future__ import annotations

import json
import os
from typing import Callable

Message = dict
Decision = dict
LLM = Callable[[list[Message]], Decision]


class ScriptedLLM:
    """Replays canned decisions. Lets readers run the loop with no API key."""

    def __init__(self, decisions: list[Decision]):
        self._decisions = list(decisions)

    def __call__(self, messages: list[Message]) -> Decision:
        if not self._decisions:
            return {"final": "(script exhausted)"}
        return self._decisions.pop(0)


def anthropic_llm(tools_description: str, model: str = "claude-sonnet-4-5") -> LLM:
    """Real model that answers with one JSON decision per turn."""
    import anthropic  # pip install anthropic

    client = anthropic.Anthropic()
    system = (
        "You are an agent. Each turn reply with ONLY one JSON object: "
        '{"action": "<tool name>", "args": {...}} to use a tool, or '
        '{"final": "<answer>"} when the goal is done.\n'
        f"Tools:\n{tools_description}"
    )

    def call(messages: list[Message]) -> Decision:
        resp = client.messages.create(
            model=model, max_tokens=500, system=system, messages=messages
        )
        text = resp.content[0].text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"final": text}

    return call


def default_llm(script: list[Decision], tools_description: str) -> LLM:
    """Real model if LLM_API_KEY is set, else the scripted one."""
    if os.getenv("LLM_API_KEY"):
        return anthropic_llm(tools_description)
    return ScriptedLLM(script)
