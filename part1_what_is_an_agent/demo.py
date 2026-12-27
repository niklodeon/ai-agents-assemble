"""Run: python -m part1_what_is_an_agent.demo"""
from .agent import run_agent
from .chatbot import chatbot
from .llm import ScriptedLLM, default_llm
from .tools import TOOLS_DESCRIPTION
from .workflow import laptop_workflow

GOAL = "Find the best laptop for software development under EUR 1,500."

# What a sensible model would decide, used when no API key is set.
SCRIPT = [
    {"action": "search_laptops", "args": {"max_price_eur": 1500, "min_ram_gb": 32}},
    {"final": "CodeStation 15 (EUR 1449, 32GB RAM) is the best match under EUR 1,500."},
]


def main() -> None:
    print("== Level 0: chatbot (answers, cannot act) ==")
    print(chatbot(ScriptedLLM([{"final": "Probably a ThinkPad or similar... (from memory)"}]), GOAL))

    print("\n== Level 1: workflow (fixed steps) ==")
    print(laptop_workflow(1500))

    print("\n== Level 2: agent (model chooses the next step) ==")
    run_agent(default_llm(SCRIPT, TOOLS_DESCRIPTION), GOAL)


if __name__ == "__main__":
    main()
