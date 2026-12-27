"""LangGraph: you draw the loop yourself as nodes and edges."""
from __future__ import annotations

from langchain_core.messages import AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from .common import MAX_MODEL_CALLS, MODEL, STOPPED, SYSTEM_PROMPT, RunResult, web_search


class State(MessagesState):
    model_calls: int


def build_agent(model=None):
    llm = (model or ChatGoogleGenerativeAI(model=MODEL)).bind_tools([web_search])

    def call_model(state: State):  # Decide
        reply = llm.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [reply], "model_calls": state.get("model_calls", 0) + 1}

    def give_up(state: State):
        return {"messages": [AIMessage(STOPPED)]}

    def after_model(state: State):  # did it ask for a tool, or is it done?
        return "tools" if state["messages"][-1].tool_calls else END

    def after_tools(state: State):  # is there budget for another turn?
        return "model" if state["model_calls"] < MAX_MODEL_CALLS else "give_up"

    graph = StateGraph(State)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode([web_search]))  # Act, then Observe
    graph.add_node("give_up", give_up)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", after_model, ["tools", END])
    graph.add_conditional_edges("tools", after_tools, ["model", "give_up"])
    graph.add_edge("give_up", END)
    return graph.compile()


def run(request: str, model=None) -> RunResult:
    state = build_agent(model).invoke({"messages": [("user", request)]})
    replies = [m for m in state["messages"] if getattr(m, "usage_metadata", None)]
    return RunResult(
        answer=state["messages"][-1].text,
        model_calls=state["model_calls"],
        tokens=sum(m.usage_metadata["total_tokens"] for m in replies),
    )
