"""Google ADK: describe the agent, and a Runner drives it and keeps the session."""
from __future__ import annotations

import asyncio

from google.adk.agents import Agent, RunConfig
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.runners import InMemoryRunner
from google.genai import types

from .common import MAX_MODEL_CALLS, MODEL, STOPPED, SYSTEM_PROMPT, RunResult, web_search


def build_agent(model=None) -> Agent:
    return Agent(
        name="trip_planner",
        model=model or MODEL,
        instruction=SYSTEM_PROMPT,
        tools=[web_search],
    )


async def run_async(request: str, model=None) -> RunResult:
    runner = InMemoryRunner(agent=build_agent(model), app_name="trip_planner")
    session = await runner.session_service.create_session(
        app_name="trip_planner", user_id="reader"
    )
    result = RunResult(answer=STOPPED, model_calls=0, tokens=0)
    try:
        async for event in runner.run_async(
            user_id="reader",
            session_id=session.id,
            new_message=types.Content(role="user", parts=[types.Part(text=request)]),
            run_config=RunConfig(max_llm_calls=MAX_MODEL_CALLS),
        ):
            if event.usage_metadata:  # one per model reply
                result.model_calls += 1
                result.tokens += event.usage_metadata.total_token_count or 0
            if event.is_final_response() and event.content:
                result.answer = "".join(
                    p.text for p in event.content.parts if p.text and not p.thought
                )
    except LlmCallsLimitExceededError:
        pass  # result.answer is still STOPPED
    finally:
        await runner.close()
    return result


def run(request: str, model=None) -> RunResult:
    return asyncio.run(run_async(request, model))
