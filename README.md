# AI Agents Assemble: companion code

Code for the blog series. Each part adds a folder; Part 1 needs no API key.

```bash
python -m part1_what_is_an_agent.demo     # offline, scripted model
pip install -e ".[live]" && ANTHROPIC_API_KEY=... python -m part1_what_is_an_agent.demo  # real model
pip install -e ".[dev]" && pytest
```

| Part | Folder | Status |
|------|--------|--------|
| 1. What is an agent? | `part1_what_is_an_agent/` | draft |
| 2. Build your first agent | `part2_first_agent/` | draft |
| 3. Tools and approval (Google ADK from here on) | | planned |
| 4. Memory | | planned |
| 5. Planning and reflection | | planned |
| 6. Evals and tracing | | planned |
| 7. Multi-agent | | planned |

## Part 2: one trip planner, three frameworks

Needs Python 3.10+ and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
pip install -e ".[part2,dev]"
export GOOGLE_API_KEY="your-key"
python -m part2_first_agent.run all
```

Run one with `langchain`, `langgraph` or `adk` in place of `all`, and add your own
request in quotes. Plans are saved to `outputs/`. Set `TRIP_MODEL` to change the model.
`pytest` runs without a key or network.
