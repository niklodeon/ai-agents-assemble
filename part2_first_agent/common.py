"""Everything the three agents share, so that only the framework differs."""
from __future__ import annotations

import os
from dataclasses import dataclass

from ddgs import DDGS

MODEL = os.getenv("TRIP_MODEL", "gemini-helium")
MAX_MODEL_CALLS = 8  # the stop rule: no run gets more model calls than this
STOPPED = "Stopped: step limit reached before the plan was written."

SYSTEM_PROMPT = """You are a weekend trip planner.

Before you write the plan, use web_search to check sights, food, transport,
places to stay and current prices. Use at most 5 searches.

Reply in Markdown with:
1. A day-by-day plan (morning, afternoon, evening).
2. A budget table in the traveller's currency, with a total.
3. Sources: only URLs that web_search returned.

Stay within the budget. Mark any price you could not verify as an estimate."""

DEFAULT_REQUEST = "Plan 3 days in Lisbon for one person, budget €600 excluding flights. I like food and history."


def web_search(query: str) -> list[dict]:
    """Search the web for travel information.

    Args:
        query: What to search for, e.g. "Belem Tower ticket price".

    Returns:
        A list of results, each with a title, url and snippet.
    """
    print(f"  search: {query}")
    try:
        hits = DDGS().text(query, max_results=8)
    except Exception as exc:  # give the model the error so it can try again
        return [{"error": f"search failed: {exc}"}]
    results = [
        {"title": h["title"], "url": h["href"], "snippet": h["body"]}
        for h in hits
        if h["href"].startswith("http") and "/aclick" not in h["href"]  # no ads or dead links
    ]
    return results[:5] or [{"error": "no results, try a different query"}]


@dataclass
class RunResult:
    answer: str
    model_calls: int
    tokens: int
