"""LangChain: hand over a model, tools and a prompt. The loop is built for you."""
from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_google_genai import ChatGoogleGenerativeAI

from .common import MAX_MODEL_CALLS, MODEL, STOPPED, SYSTEM_PROMPT, RunResult, web_search


def build_agent(model=None):
    return create_agent(
        model or ChatGoogleGenerativeAI(model=MODEL),
        tools=[web_search],
        system_prompt=SYSTEM_PROMPT,
        middleware=[ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS)],
    )


def run(request: str, model=None) -> RunResult:
    state = build_agent(model).invoke({"messages": [{"role": "user", "content": request}]})
    # usage_metadata is only set on replies that came from the model
    replies = [m for m in state["messages"] if getattr(m, "usage_metadata", None)]
    last = state["messages"][-1]
    finished = last.type == "ai" and not last.tool_calls and last in replies
    return RunResult(
        answer=last.text if finished else STOPPED,
        model_calls=len(replies),
        tokens=sum(m.usage_metadata["total_tokens"] for m in replies),
    )
