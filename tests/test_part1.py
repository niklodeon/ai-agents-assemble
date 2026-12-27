from part1_what_is_an_agent.agent import run_agent
from part1_what_is_an_agent.llm import ScriptedLLM
from part1_what_is_an_agent.workflow import laptop_workflow


def test_agent_uses_tool_then_finishes():
    llm = ScriptedLLM([
        {"action": "search_laptops", "args": {"max_price_eur": 1500}},
        {"final": "done"},
    ])
    assert run_agent(llm, "goal", verbose=False) == "done"


def test_agent_survives_hallucinated_tool():
    llm = ScriptedLLM([{"action": "teleport", "args": {}}, {"final": "ok"}])
    assert run_agent(llm, "goal", verbose=False) == "ok"


def test_step_budget_stops_infinite_loop():
    llm = lambda m: {"action": "search_laptops", "args": {"max_price_eur": 1}}
    assert "budget exhausted" in run_agent(llm, "goal", max_steps=3, verbose=False)


def test_workflow_is_deterministic():
    assert laptop_workflow(1500) == laptop_workflow(1500) == "Best pick: ThinkBook Dev 14 at EUR 1299"
