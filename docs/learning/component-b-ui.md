# Component B: Interact with the agents (and watch the mechanics)

Component A gave you two *traced* agents you run from the command line. This
component adds a way to **talk to each one interactively** and watch what it
does. Each framework gets a small **Rich terminal chat** (a "TUI"):

- **LangChain** → `src/langchain_agent/tui.py`
- **ADK** → `src/adk_agent/tui.py`

Both are pure-Python and fully local — no extra accounts, no cloud UI — and both
call the framework's tracing setup first, so **every turn is logged to that
framework's MLflow experiment**. A chat turn here and a span in MLflow are the
*same run* seen two ways.

ADK also ships its own web UI, `adk web`. It's a nice richer interface, but it
runs `agent.py` through its *own* runner and logs to its *own* in-UI trace panel
— it does **not** feed our MLflow experiments. So we treat it as an **optional
extra** for ADK (see below), and use the ADK TUI as the traced counterpart to
the LangChain TUI.

> Why a TUI and not one unified web UI (e.g. Chainlit)? For a learning artifact,
> a ~90-line terminal chat per framework is the smallest thing that shows the
> mechanics *and* wires up our MLflow tracing, with no session/UI plumbing to
> maintain and no external accounts. See "[Design note](#design-note-why-tuis)".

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

## ADK: terminal chat with visible pipeline steps

```bash
bash scripts/run_adk_tui.sh
```

Ask `Which country has the most customers?` and you'll watch the fixed
`plan → fetch_data → analyze → format` pipeline unfold as steps:

1. **▶ plan** — the `plan` sub-agent restates the task as a fetch plan.
2. **🔧 tool call · list-customers-by-country** (one per country the model
   probes) and **📊 tool result** — only the `fetch_data` stage touches the DB.
3. **▶ fetch_data / ▶ analyze / ▶ format** — each sub-agent's output as it hands
   off to the next.
4. **🤖 answer** — the `format` stage's final reply.

You can read the whole delegation pipeline right off the steps — this is the
sub-agent structure from Component A, live. Like the LangChain TUI it keeps one
ADK session across turns (short-term memory), and it calls `setup_adk_tracing()`
first, so **every turn is traced to the `workflow-adk` experiment** with the
OpenInference span shape (root `invocation [workflow]`, populated
Request/Response).

Tracing lives in the runner, exactly as in Component A — `src/adk_agent/tui.py`
calls `setup_adk_tracing()` (from `src/shared/otel_setup.py`) before importing
any `google.adk` component; `agent.py` stays tracing-free.

### Optional: ADK's built-in web UI (`adk web`)

For a richer, mouse-driven interface you can also use ADK's own dev UI:

```bash
bash scripts/run_adk_web.sh          # -> http://127.0.0.1:8000, pick "adk_agent"
```

It has a built-in **Events / Trace** panel that shows the same
`plan → fetch_data → analyze → format` delegation. Two caveats:

- **It does not log to our MLflow.** `adk web` runs `agent.py` through its own
  runner and never calls `setup_adk_tracing()`, so nothing lands in
  `workflow-adk`. Its trace panel is self-contained. **Use `run_adk_tui.sh`
  when you want the MLflow trace** (or the Component A runner
  `uv run python -m src.adk_agent.run_traced "..."`).
- **Run it via the script, not bare `adk web src`.** `adk web` puts `src/` on
  the import path and loads `adk_agent` as a *top-level* package, but
  `adk_agent/agent.py` imports shared code as `from src.shared import config`,
  which needs the **repo root** on the path too — plain `adk web src` fails with
  `ModuleNotFoundError: No module named 'src'`. `run_adk_web.sh` exports
  `PYTHONPATH=<repo root>` to fix it. (The dropdown also lists `langchain_agent`
  because it has an `agent.py`; it isn't an ADK agent — ignore it.)

## step in chat ⇄ span in trace

The whole point: what you *watch* interactively maps one-to-one to what you
*inspect* in a trace afterward.

| You see in the UI | Shows up in the MLflow trace as |
| --- | --- |
| LangChain 🔧 tool call + 📊 result | a `TOOL` span `list-customers-by-country` under the `LangGraph` root |
| ADK `plan/fetch_data/analyze/format` steps | nested `AGENT` spans under `invocation [workflow]` |
| ADK tool call inside `fetch_data` | a `TOOL` span under that sub-agent's `call_llm` |

## Design note: why TUIs

- **A matched pair beats a mismatched pair.** A tiny Rich terminal chat per
  framework (`~90` lines each) shows the mechanics *and* wires up our MLflow
  tracing, symmetrically. `adk web` is lovely but ADK-only and doesn't feed our
  MLflow; LangChain's nearest web equivalent, LangGraph Studio, is a
  LangChain-hosted UI that needs a **LangSmith login** — an external account
  that breaks the "clone and run locally" promise. TUIs sidestep both.
- **A single custom web UI (e.g. Chainlit) would mean re-implementing** session
  handling and per-step rendering by hand, plus solving cross-framework tracing
  coexistence in one process — plumbing we'd own. Not worth it for a teaching
  artifact meant to stay small.
- The result: **each framework in a matching terminal chat**, both local, both
  tracing to MLflow — with `adk web` available as an optional richer view for
  the ADK side.

## The `destructiveHint` annotation

The Toolbox marks its `sqlite-sql` tools with `destructiveHint: true` by
default (a generic annotation for the SQL tool kind). Our statements are
`SELECT`-only, so they are read-only in practice. Neither UI blocks on this,
but if you inspect the raw MCP tool metadata you'll see the flag — don't be
alarmed; it's the tool *kind*'s default, not a property of these queries.
