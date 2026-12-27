"""Offline tests: a fake model drives each framework, and search is stubbed out."""
import pytest

pytest.importorskip("langchain")
pytest.importorskip("google.adk")

from google.adk.models import BaseLlm, LlmResponse
from google.genai import types
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from part2_first_agent import adk_agent, common, langchain_agent, langgraph_agent

USAGE = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}


@pytest.fixture(autouse=True)
def fake_search(monkeypatch):
    queries = []

    class FakeDDGS:
        def text(self, query, max_results):
            queries.append(query)
            return [
                {"title": "Ad", "href": "https://bing.com/aclick?x", "body": "buy"},
                {"title": "Dead", "href": "/go/v1/abc", "body": "x"},
                {"title": "Fort", "href": "https://example.com/fort", "body": "open"},
            ]

    monkeypatch.setattr(common, "DDGS", FakeDDGS)
    return queries


class FakeChat(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def chat_model(forever: bool):
    def replies():
        n = 0
        while True:
            n += 1
            if forever or n == 1:
                call = {"name": "web_search", "args": {"query": "forts"}, "id": f"c{n}"}
                yield AIMessage("", tool_calls=[call], usage_metadata=USAGE)
            else:
                yield AIMessage("THE PLAN", usage_metadata=USAGE)

    return FakeChat(messages=replies())


class FakeGemini(BaseLlm):
    model: str = "fake"
    forever: bool = False
    calls: int = 0

    async def generate_content_async(self, llm_request, stream=False):
        self.calls += 1
        if self.forever or self.calls == 1:
            part = types.Part.from_function_call(name="web_search", args={"query": "forts"})
        else:
            part = types.Part(text="THE PLAN")
        yield LlmResponse(
            content=types.Content(role="model", parts=[part]),
            usage_metadata=types.GenerateContentResponseUsageMetadata(total_token_count=15),
        )


AGENTS = {
    "langchain": (langchain_agent, chat_model),
    "langgraph": (langgraph_agent, chat_model),
    "adk": (adk_agent, lambda forever: FakeGemini(forever=forever)),
}


@pytest.mark.parametrize("name", AGENTS)
def test_searches_then_answers(name, fake_search):
    agent, fake = AGENTS[name]
    result = agent.run("trip", model=fake(False))
    assert result.answer == "THE PLAN"
    assert (result.model_calls, result.tokens) == (2, 30)
    assert fake_search == ["forts"]


@pytest.mark.parametrize("name", AGENTS)
def test_step_limit_stops_a_looping_model(name, fake_search):
    agent, fake = AGENTS[name]
    result = agent.run("trip", model=fake(True))
    assert result.answer == common.STOPPED
    assert result.model_calls == common.MAX_MODEL_CALLS


def test_search_drops_ads_and_dead_links():
    assert [r["url"] for r in common.web_search("forts")] == ["https://example.com/fort"]
