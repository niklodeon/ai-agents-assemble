"""Run: python -m part2_first_agent.run [langchain|langgraph|adk|all] ["your trip request"]"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from pathlib import Path

from .common import DEFAULT_REQUEST, MODEL

FRAMEWORKS = ["langchain", "langgraph", "adk"]
OUTPUT_DIR = Path("outputs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=[*FRAMEWORKS, "all"])
    parser.add_argument("request", nargs="?", default=DEFAULT_REQUEST)
    args = parser.parse_args()
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        sys.exit("Set GOOGLE_API_KEY first (free key: https://aistudio.google.com/apikey).")

    OUTPUT_DIR.mkdir(exist_ok=True)
    for name in FRAMEWORKS if args.framework == "all" else [args.framework]:
        print(f"\n== {name} ({MODEL}) ==")
        agent = importlib.import_module(f"{__package__}.{name}_agent")
        start = time.perf_counter()
        result = agent.run(args.request)
        seconds = time.perf_counter() - start
        path = OUTPUT_DIR / f"itinerary_{name}.md"
        path.write_text(result.answer, encoding="utf-8")
        print(
            f"  model calls: {result.model_calls} | tokens: {result.tokens:,} "
            f"| {seconds:.0f}s | saved {path}"
        )


if __name__ == "__main__":
    main()
