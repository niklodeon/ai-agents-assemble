"""Level 0: prompt -> response. One call, no actions, no loop."""
from .llm import LLM


def chatbot(llm: LLM, question: str) -> str:
    decision = llm([{"role": "user", "content": question}])
    return decision.get("final", str(decision))
