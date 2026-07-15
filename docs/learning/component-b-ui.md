# Component B: Interact with the agents (and watch the mechanics)

Component A gave you two *traced* agents you run from the command line. This
component adds a way to **talk to each one interactively** and watch what it
does — using each framework's *natural* interaction surface rather than a
single custom UI:

- **ADK** → `adk web`, ADK's own built-in developer web UI.
- **LangChain** → a small **Rich terminal chat** (`src/langchain_agent/tui.py`).

Both are pure-Python and fully local — no extra accounts, no cloud UI. The
tracing lesson from Component A still holds: every turn is logged to the same
per-framework MLflow experiment, so a chat turn here and a span in MLflow are
the *same run* seen two ways.

> Why not one unified UI (e.g. Chainlit)? For a learning artifact, the fastest,
> most honest path is each framework's own dev tooling. `adk web` already gives
> a chat + a step/trace panel for free; LangChain has no identical turnkey UI,
> so we build the smallest possible terminal chat for it. See
> "[Design note](#design-note-why-two-uis)" below.

## Prerequisites

Start the two backing servers (each blocks; use separate terminals or `&`):

```bash
bash scripts/run_mlflow.sh      # MLflow UI  -> http://127.0.0.1:5001
bash scripts/run_toolbox.sh     # DB tools   -> http://127.0.0.1:5000
```

Both UIs below call the same Northwind tools through the Toolbox, and (for the
TUI) log traces to MLflow, so both servers should be up first.

## LangChain: terminal chat with visible tool steps

```bash
bash scripts/run_langchain_tui.sh
```

You get an interactive prompt. Ask a question; you'll see, in order:

1. a **🔧 tool call** step — the tool name and arguments the agent chose
   (e.g. `list-customers-by-country` with `{'country': 'Germany'}`);
2. a **📊 tool result** step — the raw rows the database returned;
3. a **🤖 answer** — the model's reply, rendered as Markdown.

Try a follow-up that only makes sense *with memory*:

```
You: How many customers are in Germany?
🤖 There are 11 customers in Germany: ...
You: What about France?
🤖 There are also 11 customers in France: ...
```

The second question has no verb and never says "customers" — it works because
the agent has **short-term memory**. That comes from a LangGraph
*checkpointer*:

```python
# src/langchain_agent/agent.py  (checkpointer is optional; the CLI runner omits it)
from langgraph.checkpoint.memory import InMemorySaver

def build_agent(checkpointer=None):
    ...
    return create_agent(llm, tools, system_prompt=SYSTEM, checkpointer=checkpointer)
```

```python
# src/langchain_agent/tui.py  (turn on memory + give the conversation a thread id)
graph = build_agent(checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": thread_id}}   # same id every turn => one conversation
graph.stream({"messages": [{"role": "user", "content": question}]}, config=cfg, ...)
```

A checkpointer persists the graph's state (the running message list) keyed by
`thread_id`, and it's read back at the start of the next turn — so the model
sees the whole conversation. `InMemorySaver` keeps that in RAM (gone when you
quit); a real app would use a database-backed checkpointer. Note this is a
**LangGraph statefulness feature, not tracing** — it lives in `agent.py`,
while MLflow tracing stays in the runner (`tui.py` calls `trace_langchain()`).

The tool steps you watch in the terminal are the *same* tool spans you'll find
in the MLflow trace (root `LangGraph`) under the `data-query-langchain`
experiment.

## ADK: the built-in developer web UI

```bash
bash scripts/run_adk_web.sh          # -> http://127.0.0.1:8000
```

`adk web src` scans the `src/` directory for agent packages (each folder with
an `agent.py`/`__init__.py`). The dropdown lists both `adk_agent` and
`langchain_agent` — pick **`adk_agent`**. (`langchain_agent` shows up because
it also has an `agent.py`, but it exposes a LangChain graph, not an ADK
`root_agent`, so it won't run under `adk web` — ignore it.) Then chat. Ask:

> **Why the script, not bare `adk web src`?** `adk web` puts `src/` on the
> import path and loads `adk_agent` as a *top-level* package — but
> `adk_agent/agent.py` imports shared code as `from src.shared import config`,
> which needs the **repo root** on the path too. Run plain `adk web src` and
> you'll get `ModuleNotFoundError: No module named 'src'`. `run_adk_web.sh`
> fixes this by exporting `PYTHONPATH=<repo root>` before launching — the
> standard way to run an ADK agent that lives inside a `src/`-layout project.

> Which country has the most customers?

Open the **Events / Trace** panel and you'll see the workflow unfold as nested
steps: the `orchestrator` sequential agent delegating to
`plan → fetch_data → analyze → format`, with `fetch_data`'s
`list-customers-by-country` tool calls inside it. This is the sub-agent
delegation structure from Component A, shown live in a UI.

> **Tracing note:** `adk web` has its *own* in-UI trace panel; it does **not**
> log to our MLflow `workflow-adk` experiment (our OpenInference/OTLP tracing
> lives in `src/adk_agent/run_traced.py`, which `adk web` doesn't use). To see
> the ADK run as an MLflow trace instead, use the Component A runner:
> `uv run python -m src.adk_agent.run_traced "Which country has the most customers?"`.
> Two windows onto the same workflow: `adk web` for interactive step-watching,
> MLflow for the persisted trace.

## step in chat ⇄ span in trace

The whole point: what you *watch* interactively maps one-to-one to what you
*inspect* in a trace afterward.

| You see in the UI | Shows up in the MLflow trace as |
| --- | --- |
| LangChain 🔧 tool call + 📊 result | a `TOOL` span `list-customers-by-country` under the `LangGraph` root |
| ADK `plan/fetch_data/analyze/format` steps | nested `AGENT` spans under `invocation [workflow]` |
| ADK tool call inside `fetch_data` | a `TOOL` span under that sub-agent's `call_llm` |

## Design note: why two UIs

- **ADK ships a UI; LangChain doesn't.** `adk web` gives a chat + step/trace
  panel with zero code. LangChain's nearest turnkey equivalent, LangGraph
  Studio, is a LangChain-hosted web app that requires a **LangSmith login** and
  points at a local server — an external account dependency that breaks the
  "clone and run locally" promise of this repo. So we skip it and build a
  ~90-line terminal chat instead.
- **A single custom UI (e.g. Chainlit) would mean re-implementing** session
  handling and per-step rendering by hand — plumbing we'd own, re-creating what
  `adk web` already provides for free. Not worth it for a teaching artifact
  meant to stay small.
- The result is asymmetric on purpose: **each framework in its natural
  interaction surface**, both local, both tracing to MLflow (LangChain
  directly; ADK via the Component A runner).

## The `destructiveHint` annotation

The Toolbox marks its `sqlite-sql` tools with `destructiveHint: true` by
default (a generic annotation for the SQL tool kind). Our statements are
`SELECT`-only, so they are read-only in practice. Neither UI blocks on this,
but if you inspect the raw MCP tool metadata you'll see the flag — don't be
alarmed; it's the tool *kind*'s default, not a property of these queries.
