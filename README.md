# Hermes Lite

`hermes-lite` is a small, embeddable agent library. It keeps Hermes-style tool
calling, persistent memory, skills, optional MCP servers, context compression,
and periodic self-review without requiring the Hermes CLI or gateway.

```bash
pip install hermes-lite
```

```python
from hermes_lite import Agent

with Agent(
    model="gpt-4o-mini",
    base_url="https://api.openai.com/v1",  # any OpenAI chat-completions endpoint
    api_key="your-api-key",                # or set OPENAI_API_KEY
) as agent:
    answer = agent.chat("Help me plan a small Python project")
    print(answer)
```

The home directory defaults to `~/.hermes-lite` and stores `memories/`,
`skills/`, SQLite conversation history, and todo state. Pass `home=...` to isolate
an agent's data. Memory and skill snapshots are included in the system prompt when
a conversation starts; call `reset()` to begin a fresh prompt snapshot after changing them.

The default toolsets are `memory`, `skills`, `todo`, read-only `session_search`,
and `delegation`. `session_search` supports discovery, reading a selected transcript,
scrolling around a message, and browsing recent sessions; discovery excludes the active
session. `reset()` closes the prior session and creates a new one. Set `session_db=False`
to disable SQLite persistence, `delegation=False` to disable child agents, or
`max_subagents=...` to cap parallel tasks. Child agents have their own session and cannot
delegate recursively. File access and shell execution remain opt-in:

```python
agent = Agent(model="local-model", base_url="http://localhost:8000/v1",
              toolsets=["memory", "skills", "todo", "file"])
```

Custom tools can be functions with type hints:

```python
from hermes_lite import Agent, tool

@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

agent = Agent(model="gpt-4o-mini", tools=[add])
```

Install `hermes-lite[mcp]` and pass `MCPServer` configurations to connect MCP
tools. MCP support is optional and its dependency is only imported when used.
See the package API for `run()` (which returns an `AgentResult`), `achat()`,
`reset()`, `close()`, and the `self_evolve` / `compression` options. Set `self_evolve=True`
to run periodic end-of-session memory and skill reviews. The curator tracks skill views and
edits in `.usage.json`, skips pinned skills, marks inactive skills stale, and archives older
ones under `skills/.archive/` without deleting them; it can be disabled with `curator=False`.
Optional LLM-assisted consolidation is enabled with `curator_consolidate=True`.