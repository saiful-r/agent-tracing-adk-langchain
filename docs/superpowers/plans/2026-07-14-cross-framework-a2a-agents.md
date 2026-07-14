# MLflow Tracing Patterns for ADK & LangChain — Implementation Plan (learning-first, layered)

> **⚠️ Historical planning doc — Component B was re-scoped (2026-07-15).** This
> plan describes Component B as a single **Chainlit** UI. We did **not** build
> that: Chainlit was dropped in favor of ADK's built-in `adk web` plus a small
> LangChain Rich terminal chat (`src/langchain_agent/tui.py`) — each framework
> in its own natural, fully-local interface. See
> [`docs/learning/component-b-ui.md`](../../learning/component-b-ui.md) for what
> actually shipped and why. Component A and the foundation match this plan;
> Component C (A2A) remains unbuilt/optional.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship a learning artifact that teaches a code-literate colleague (who uses neither framework) how to add MLflow tracing to a Google ADK agent and a LangChain agent, lets them try each in conversation, and lets them watch tool calling and sub-agent delegation happen — live and in the trace. Built as three stackable components (A→B→C), each independently runnable and each shipping its own README.

**Architecture:** Shared foundation (config, DB, `mlflow_setup.py` helpers, MCP Toolbox tools over Northwind SQLite) already built. **Component A:** two standalone traced agents (LangChain = tool calling; ADK `SequentialAgent` = sub-agent calling), each tracing to its own MLflow experiment, plus a side-by-side learning README. **Component B:** one Chainlit UI with 2 profiles that surfaces each tool call / sub-agent step as a `cl.Step`. **Component C (optional top layer):** LangChain wrapped as an A2A server, ADK combined mode via `RemoteA2aAgent`, a third Chainlit profile, two traces per turn. Tracing lives only in runner/caller layers — `agent.py` files stay framework-pure.

**Tech Stack:** Python 3.13, uv, Google ADK, LangChain + LangGraph, `toolbox-core`/`toolbox-langchain`, `toolbox` server binary v1.6.0, `a2a` SDK, MLflow, Chainlit, Gemini (`gemini-3.5-flash`, `gemini-3.1-flash-lite`), SQLite (Northwind).

## Global Constraints

- Python `>=3.13`; dependency management via `uv` (`uv add`, `uv run`).
- **Learning is a shipped deliverable.** Audience uses neither framework but is fluent in code: READMEs explain what an agent / tool call / sub-agent is and how *that framework* expresses it, with real copyable code. No framework knowledge assumed.
- MLflow tracking URI: `http://127.0.0.1:5001`.
- **Agent definition files (`*/agent.py`) MUST contain NO MLflow code.** Tracing is enabled only in runner/caller modules. This separation is the lesson — keep it visible.
- **Do NOT use `mlflow.google_adk.autolog()`** — it does not exist.
- ADK tracing: set `MLFLOW_USE_DEFAULT_TRACER_PROVIDER=false` **before** `import mlflow`, then `mlflow.tracing.set_destination(MlflowExperimentLocation(exp_id))`.
- LangChain tracing: `mlflow.langchain.autolog()`.
- Per-agent experiments: `data-query-langchain`, `workflow-adk`.
- **Observability of mechanics:** tool-call and sub-agent spans must be visible in traces; in the Chainlit UI (Component B/C) each tool call and sub-agent step is rendered as a `cl.Step`.
- DB tools are **read-only**, parameterized SQL only. (Toolbox default MCP annotations mark `sqlite-sql` tools `destructiveHint:true`; statements are SELECT-only so read-only in practice — leave as-is and note in README unless it harms the demo.)
- Models: `gemini-3.5-flash` (reasoning), `gemini-3.1-flash-lite` (plan/format). Validate exact IDs via live API before first agent run.
- No LiteLLM gateway / cost-span-processor — call Gemini directly (`GOOGLE_API_KEY`/`GEMINI_API_KEY`).
- **Build subagent model:** implement with Sonnet (efficient); the orchestrator (Opus) reviews between tasks.
- **Doc-verify steps are mandatory** — for `[DOC-VERIFY]` tasks, fetch the cited URL and implement to the current API before writing code.

---

## File Structure

```
pyproject.toml                 # deps                                        [DONE]
.env.example                   # keys, ports                                 [DONE]
data/northwind.sqlite          # generated, gitignored                       [DONE]
bin/toolbox                    # v1.6.0, gitignored, self-bootstrapped       [DONE]
src/
  shared/{config,db,mlflow_setup}.py   # foundation                          [DONE]
  toolbox/tools.yaml                   # MCP Toolbox tools (Northwind)        [DONE]
  langchain_agent/
    __init__.py
    agent.py                   # build_agent() -> compiled graph; NO mlflow  [Comp A]
    run_traced.py              # standalone runner + autolog                 [Comp A]
    a2a_server.py              # expose agent as A2A server                  [Comp C]
  adk_agent/
    __init__.py
    agent.py                   # root_agent SequentialAgent; NO mlflow       [Comp A]
    run_traced.py              # standalone runner + set_destination         [Comp A]
    remote.py                  # build_remote_data_agent() -> RemoteA2aAgent [Comp C]
  chainlit_app/
    app.py                     # 2 profiles (Comp B) + Combined (Comp C)
    chainlit.md
scripts/
  run_mlflow.sh                                                              [DONE]
  run_toolbox.sh                                                             [DONE]
  run_chainlit.sh                                                           [Comp B]
  run_local.sh                 # mlflow + toolbox + chainlit                [Comp B]
  run_a2a_server.sh                                                         [Comp C]
  run_all.sh                   # + a2a server                              [Comp C]
tests/
  test_{db,config}.py                                                        [DONE]
  test_toolbox_tools.py                                                      [Comp A]
  test_langchain_agent.py                                                    [Comp A]
  test_adk_agent.py                                                          [Comp A]
  test_a2a_roundtrip.py                                                      [Comp C]
README.md                      # top-level "start here"                     [Comp A+]
docs/superpowers/{specs,plans}/
```

---

## Foundation — Tasks 1–5 (DONE, do not re-dispatch)

These are complete and committed on branch `feat/cross-framework-a2a-agents`. Full original TDD detail is in git history and `.superpowers/sdd/progress.md`.

- **Task 1** (`3baaa5a`): dependencies + `.env.example` + `.gitignore`.
- **Task 2** (`ac6eef6`): `src/shared/config.py` (model ids, uris, ports, experiment names, `DB_PATH`).
- **Task 3** (`f846020`): `src/shared/db.py` — `ensure_db()` / `list_tables()` over Northwind SQLite.
- **Task 4** (`74992b3`): `src/shared/mlflow_setup.py` — `trace_langchain()` / `trace_adk()`. **The core lesson in code.**
- **Task 5** (`f7718df`): `src/toolbox/tools.yaml` (3 read-only tools) + `scripts/run_toolbox.sh` (self-bootstraps `toolbox` v1.6.0 into gitignored `bin/`) + `scripts/run_mlflow.sh`. Live-verified.

Interfaces later tasks consume: `config.{MODEL_REASONING,MODEL_LITE,TRACKING_URI,EXPERIMENT_LANGCHAIN,EXPERIMENT_ADK,TOOLBOX_URL,A2A_SERVER_URL,DB_PATH}`; `mlflow_setup.trace_langchain() -> None`, `mlflow_setup.trace_adk() -> str`; a running Toolbox at `TOOLBOX_URL` exposing toolset `northwind` with `search-products` / `list-customers-by-country` / `get-order-details` over `/mcp` JSON-RPC. Health: root `/` returns 200 when ready; start via `bash scripts/run_toolbox.sh`.

---

# COMPONENT A — Traced standalone agents (the lesson core)

**Deliverable:** `uv run python -m src.langchain_agent.run_traced "question"` and `uv run python -m src.adk_agent.run_traced "question"` each answer a Northwind question and emit a trace to their own experiment; a README shows the two tracing patterns side by side.

## Sprint A.1 — Toolbox contract + LangChain agent

### Task 6: Toolbox tool contract test

**Files:**
- Test: `tests/test_toolbox_tools.py`

**Interfaces:**
- Consumes: running Toolbox at `TOOLBOX_URL`; `toolbox-core` `ToolboxClient`/`ToolboxSyncClient`.

- [ ] **Step 1: [DOC-VERIFY] Confirm `toolbox-core` client API**

Fetch `https://docs.langchain.com/oss/python/integrations/tools/mcp_toolbox` and the `toolbox-core` README to confirm how to load a toolset (`ToolboxSyncClient(url).load_toolset("northwind")`) and invoke a tool. Start the server first: `bash scripts/run_toolbox.sh` (backgrounded).

- [ ] **Step 2: Write the test (skips if Toolbox not running)**

```python
# tests/test_toolbox_tools.py
import pytest
from src.shared import config

def _toolbox_up() -> bool:
    import urllib.request
    try:
        urllib.request.urlopen(config.TOOLBOX_URL, timeout=1)
        return True
    except Exception:
        return False

@pytest.mark.skipif(not _toolbox_up(), reason="Toolbox server not running")
def test_load_toolset_and_call():
    from toolbox_core import ToolboxSyncClient  # adjust to verified import
    client = ToolboxSyncClient(config.TOOLBOX_URL)
    tools = client.load_toolset("northwind")
    names = {t.__name__ for t in tools}
    assert "search-products" in names or "search_products" in names
```

- [ ] **Step 3: Run test** — `uv run pytest tests/test_toolbox_tools.py -v` with Toolbox running. Expected: PASS (SKIP if server down — start it and re-run once to confirm PASS).

- [ ] **Step 4: Commit**

```bash
git add tests/test_toolbox_tools.py
git commit -m "test: Toolbox toolset contract"
```

### Task 7: LangChain data-query agent

**Files:**
- Create: `src/langchain_agent/__init__.py`, `src/langchain_agent/agent.py`
- Test: `tests/test_langchain_agent.py`

**Interfaces:**
- Produces: `agent.build_agent() -> <compiled LangGraph>` — a `create_react_agent` over Toolbox tools loaded via `toolbox-langchain`, model `config.MODEL_REASONING`, invoked with `{"messages": [{"role":"user","content": ...}]}`. **No MLflow.**

- [ ] **Step 1: [DOC-VERIFY] Confirm `toolbox-langchain` + `create_react_agent`**

Fetch `https://docs.langchain.com/oss/python/integrations/tools/mcp_toolbox` for `toolbox-langchain` (`ToolboxClient(...).load_toolset(...)` returning LangChain tools) and the current `create_react_agent` import path (`langgraph.prebuilt`). Also confirm the two Gemini model IDs against the live API: `uv run python -c "from google import genai; c=genai.Client(); [print(m.name) for m in c.models.list()]"`.

- [ ] **Step 2: Write the failing test**

```python
# tests/test_langchain_agent.py
def test_build_agent_returns_invocable():
    from src.langchain_agent import agent
    graph = agent.build_agent()
    assert hasattr(graph, "invoke")
```

- [ ] **Step 3: Run test to verify it fails** — `uv run pytest tests/test_langchain_agent.py -v`. Expected: FAIL.

- [ ] **Step 4: Write implementation** (to verified API)

```python
# src/langchain_agent/agent.py
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from toolbox_langchain import ToolboxClient  # adjust to verified import
from src.shared import config

SYSTEM = (
    "You are a data-query specialist for the Northwind database. "
    "Use the provided tools to answer questions with real data. "
    "Never invent numbers; if a tool returns nothing, say so."
)

def build_agent():
    client = ToolboxClient(config.TOOLBOX_URL)
    tools = client.load_toolset("northwind")
    llm = ChatGoogleGenerativeAI(model=config.MODEL_REASONING)
    return create_react_agent(llm, tools, prompt=SYSTEM)
```

- [ ] **Step 5: Run test to verify it passes** (requires Toolbox running) — `uv run pytest tests/test_langchain_agent.py -v`. Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/langchain_agent/__init__.py src/langchain_agent/agent.py tests/test_langchain_agent.py
git commit -m "feat: LangChain data-query agent"
```

### Task 8: Traced standalone LangChain runner

**Files:**
- Create: `src/langchain_agent/run_traced.py`

**Interfaces:**
- Consumes: `agent.build_agent()`, `mlflow_setup.trace_langchain()`.
- Produces: CLI `python -m src.langchain_agent.run_traced "question"` → prints answer, logs trace to `data-query-langchain`.

- [ ] **Step 1: Write implementation**

```python
# src/langchain_agent/run_traced.py
import sys
from src.shared.mlflow_setup import trace_langchain
from src.langchain_agent.agent import build_agent

def main() -> None:
    trace_langchain()
    q = " ".join(sys.argv[1:]) or "How many customers are in Germany?"
    graph = build_agent()
    out = graph.invoke({"messages": [{"role": "user", "content": q}]})
    content = out["messages"][-1].content
    text = content if isinstance(content, str) else " ".join(
        b.get("text", "") for b in content if isinstance(b, dict)
    )
    print(text)

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Manual end-to-end verification** — with MLflow + Toolbox running: `uv run python -m src.langchain_agent.run_traced "How many customers are in Germany?"`. Expected: a numeric answer; a new trace at `:5001` under `data-query-langchain` showing the **tool-call span(s)**. Record the trace's tool-call structure for the Task 11 README.

- [ ] **Step 3: Commit**

```bash
git add src/langchain_agent/run_traced.py
git commit -m "feat: traced standalone LangChain runner"
```

## Sprint A.2 — ADK workflow + traced runner

### Task 9: ADK Sequential workflow with local Toolbox sub-agent

**Files:**
- Create: `src/adk_agent/__init__.py`, `src/adk_agent/agent.py`
- Test: `tests/test_adk_agent.py`

**Interfaces:**
- Produces: `agent.root_agent: SequentialAgent` with sub-agents `plan` (`LlmAgent`, `MODEL_LITE`), `fetch_data` (`LlmAgent` with `ToolboxToolset` northwind tools, `MODEL_REASONING`), `analyze` (`LlmAgent`, `MODEL_REASONING`), `format` (`LlmAgent`, `MODEL_LITE`). Also `agent.build_root(data_agent=None) -> SequentialAgent` so combined mode (Component C) can inject a remote `fetch_data`. **No MLflow.**

- [ ] **Step 1: [DOC-VERIFY] Confirm `ToolboxToolset` + `SequentialAgent`**

Fetch `https://adk.dev/integrations/mcp-toolbox-for-databases/index.md` (ADK `ToolboxToolset` usage) and `https://adk.dev/agents/workflow-agents/sequential-agents/index.md` (`SequentialAgent(sub_agents=[...])`, state passing via output keys).

- [ ] **Step 2: Write the failing test**

```python
# tests/test_adk_agent.py
def test_root_agent_is_sequential_with_four_steps():
    from src.adk_agent import agent
    root = agent.root_agent
    assert root.__class__.__name__ == "SequentialAgent"
    assert len(root.sub_agents) == 4

def test_build_root_accepts_injected_data_agent():
    from src.adk_agent import agent
    sentinel = object()
    root = agent.build_root(data_agent=sentinel)
    assert sentinel in root.sub_agents
```

- [ ] **Step 3: Run test to verify it fails** — `uv run pytest tests/test_adk_agent.py -v`. Expected: FAIL.

- [ ] **Step 4: Write implementation** (to verified API)

```python
# src/adk_agent/agent.py
from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.tools.toolbox_toolset import ToolboxToolset  # adjust to verified import
from src.shared import config

def _local_data_agent() -> LlmAgent:
    toolset = ToolboxToolset(config.TOOLBOX_URL, toolset_name="northwind")
    return LlmAgent(
        name="fetch_data", model=config.MODEL_REASONING,
        instruction="Fetch the data needed to answer, using the Northwind tools.",
        tools=[toolset], output_key="data",
    )

def build_root(data_agent=None) -> SequentialAgent:
    plan = LlmAgent(name="plan", model=config.MODEL_LITE,
                    instruction="Restate the user's question as a concise data-fetch plan.",
                    output_key="plan")
    fetch = data_agent or _local_data_agent()
    analyze = LlmAgent(name="analyze", model=config.MODEL_REASONING,
                       instruction="Analyze {data} to answer the question. Be precise.",
                       output_key="analysis")
    fmt = LlmAgent(name="format", model=config.MODEL_LITE,
                   instruction="Format {analysis} as a short, clear answer.")
    return SequentialAgent(name="orchestrator", sub_agents=[plan, fetch, analyze, fmt])

root_agent = build_root()
```

- [ ] **Step 5: Run test to verify it passes** — `uv run pytest tests/test_adk_agent.py -v`. Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/adk_agent/__init__.py src/adk_agent/agent.py tests/test_adk_agent.py
git commit -m "feat: ADK sequential workflow with local Toolbox sub-agent"
```

### Task 10: ADK traced standalone runner

**Files:**
- Create: `src/adk_agent/run_traced.py`

**Interfaces:**
- Consumes: `agent.root_agent`, `mlflow_setup.trace_adk()`, ADK `Runner`+`InMemorySessionService`.
- Produces: CLI `python -m src.adk_agent.run_traced "question"`.

- [ ] **Step 1: Write implementation** (mirror the user's ADK `run_traced` example)

```python
# src/adk_agent/run_traced.py
import os
os.environ.setdefault("MLFLOW_USE_DEFAULT_TRACER_PROVIDER", "false")

import asyncio
import sys
from src.shared.mlflow_setup import trace_adk

def _run(question: str) -> None:
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types
    from src.adk_agent.agent import root_agent

    async def go():
        svc = InMemorySessionService()
        runner = Runner(agent=root_agent, app_name="workflow", session_service=svc)
        sess = await svc.create_session(app_name="workflow", user_id="u")
        async for ev in runner.run_async(
            user_id="u", session_id=sess.id,
            new_message=types.Content(role="user", parts=[types.Part.from_text(text=question)]),
        ):
            if ev.is_final_response() and ev.content and ev.content.parts:
                print((ev.content.parts[0].text or "").strip())
                break
    asyncio.run(go())

def main() -> None:
    trace_adk()
    q = " ".join(sys.argv[1:]) or "Which country has the most customers?"
    _run(q)

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Manual end-to-end verification** — with MLflow + Toolbox running: `uv run python -m src.adk_agent.run_traced "Which country has the most customers?"`. Expected: an answer; a trace under `workflow-adk` with **plan→fetch→analyze→format sub-agent spans**. Record the span structure for the Task 11 README.

- [ ] **Step 3: Commit**

```bash
git add src/adk_agent/run_traced.py
git commit -m "feat: traced standalone ADK runner"
```

## Sprint A.3 — Learning artifact

### Task 11: Component A learning README (side-by-side tracing patterns)

**Files:**
- Create: `README.md` (top-level "start here") and `docs/learning/component-a-tracing.md`

**Interfaces:**
- Consumes: the two `run_traced.py` entrypoints and the observed trace structures from Tasks 8 & 10.

- [ ] **Step 1: Write `README.md` (top-level "start here")**

Plain language for a code-literate reader who knows neither framework. Include: what this project teaches (MLflow tracing per framework); prerequisites (`GOOGLE_API_KEY` in `.env`, `uv`); the fastest path to a first trace:
```
bash scripts/run_mlflow.sh      # MLflow UI at http://127.0.0.1:5001
bash scripts/run_toolbox.sh     # DB tools at http://127.0.0.1:5000 (self-installs binary)
uv run python -m src.langchain_agent.run_traced "How many customers are in Germany?"
uv run python -m src.adk_agent.run_traced   "Which country has the most customers?"
# open http://127.0.0.1:5001 -> experiments data-query-langchain / workflow-adk
```
Then a short "what is an agent / tool call / sub-agent" primer (a few sentences each, framework-neutral), and a pointer to `docs/learning/component-a-tracing.md`.

- [ ] **Step 2: Write `docs/learning/component-a-tracing.md` — the side-by-side lesson**

Show the SAME concept in both frameworks, side by side:
- The tracing pattern per framework, copied verbatim from `src/shared/mlflow_setup.py`:
  - LangChain: `mlflow.langchain.autolog()` (one line).
  - ADK: `MLFLOW_USE_DEFAULT_TRACER_PROVIDER=false` before `import mlflow`, then `set_destination(MlflowExperimentLocation(exp_id))`.
- **Why `agent.py` has no MLflow** and the runner does (remove tracing → clean baseline).
- **Tool calling (LangChain)** vs **sub-agent calling (ADK)**: describe how each appears in its trace, using the structures recorded in Tasks 8 & 10 (name the spans: the LangChain tool-call span(s); the ADK plan→fetch→analyze→format spans).
- Per-agent experiments and why (isolation).
- No invented output — use the actual span names/answers observed during Tasks 8 & 10.

- [ ] **Step 3: Verification** — a reader following only `README.md` from a clean checkout (with `.env` set) can produce both traces. Re-run the two commands to confirm they still work and the doc matches reality.

- [ ] **Step 4: Commit**

```bash
git add README.md docs/learning/component-a-tracing.md
git commit -m "docs: Component A learning README (side-by-side tracing patterns)"
```

**COMPONENT A REVIEW GATE:** Both agents run standalone with visible, correctly-separated traces; the README lets a non-framework user reproduce both and understand each tracing pattern.

---

# COMPONENT B — Conversational UI (try-it + watch the mechanics)

**Deliverable:** one Chainlit app, 2 profiles (`LangChain Data-Query`, `ADK Workflow`); each turn routes to the chosen backend, applies that backend's tracing, and renders each tool call / sub-agent step as a visible `cl.Step`.

## Sprint B.1 — Chainlit app with step visibility

### Task 12: Chainlit app, 2 profiles, tool/sub-agent steps surfaced

**Files:**
- Create: `src/chainlit_app/app.py`, `src/chainlit_app/chainlit.md`, `scripts/run_chainlit.sh`

**Interfaces:**
- Consumes: `langchain_agent.agent.build_agent`, `adk_agent.agent.build_root`, `mlflow_setup.trace_langchain`/`trace_adk`.
- Produces: Chainlit app with `ChatProfile`s `LangChain Data-Query` and `ADK Workflow`; each turn routes to the selected backend, applies that backend's tracing once per session, and surfaces tool calls (LangChain) and sub-agent steps (ADK) as `cl.Step`. **A third `Combined (A2A)` profile is added later in Component C — leave a clear extension point.**

- [ ] **Step 1: [DOC-VERIFY] Confirm Chainlit chat profiles, steps, and ADK Runner streaming**

Fetch Chainlit docs for `@cl.set_chat_profiles`, `cl.user_session`, and `cl.Step` (nested steps for tool/sub-agent activity). Confirm how to run an async ADK `Runner` inside `@cl.on_message` and how to read intermediate events (ADK yields per-sub-agent events; LangGraph `astream_events` / tool-call messages expose tool calls). Note: call `trace_langchain()` / `trace_adk()` once per session in `@cl.on_chat_start` based on the chosen profile.

- [ ] **Step 2: Implement `app.py`** (to verified Chainlit API)

```python
# src/chainlit_app/app.py  (shape — align to verified Chainlit + ADK/LangGraph APIs)
import chainlit as cl
from src.shared.mlflow_setup import trace_langchain, trace_adk

@cl.set_chat_profiles
async def profiles():
    return [
        cl.ChatProfile(name="LangChain Data-Query",
                       markdown_description="Direct data-query agent (tool calling)."),
        cl.ChatProfile(name="ADK Workflow",
                       markdown_description="Sequential workflow (sub-agent calling)."),
        # Combined (A2A) profile added in Component C.
    ]

@cl.on_chat_start
async def start():
    profile = cl.user_session.get("chat_profile")
    if profile == "LangChain Data-Query":
        trace_langchain()
        from src.langchain_agent.agent import build_agent
        cl.user_session.set("mode", "lc")
        cl.user_session.set("graph", build_agent())
    else:  # "ADK Workflow"
        trace_adk()
        from src.adk_agent.agent import build_root
        # build ADK Runner + InMemorySessionService session here per verified API
        cl.user_session.set("mode", "adk")

@cl.on_message
async def on_message(msg: cl.Message):
    mode = cl.user_session.get("mode")
    if mode == "lc":
        # stream LangGraph events; for each tool call, open a cl.Step(name=tool, type="tool")
        # showing args + result; emit final text as cl.Message(...).send()
        ...
    else:
        # run ADK Runner.run_async; for each sub-agent event (plan/fetch/analyze/format),
        # open a cl.Step(name=sub_agent_name); emit final text as cl.Message(...).send()
        ...
```
The `cl.Step` surfacing is a **required** learning feature, not optional polish: the colleague must see each tool call and each sub-agent step in the conversation.

- [ ] **Step 3: Write `chainlit.md`** (welcome text naming the 2 profiles and telling the reader to watch the steps + open MLflow) and `scripts/run_chainlit.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail
exec uv run chainlit run src/chainlit_app/app.py -w
```

- [ ] **Step 4: Manual smoke test (both profiles)** — start MLflow + Toolbox, then Chainlit. Select each profile and ask "How many customers are in Germany?". Expected: sensible answers; **tool-call steps visible for LangChain, plan→fetch→analyze→format steps visible for ADK**; a trace lands in the correct experiment for each.

- [ ] **Step 5: Commit**

```bash
git add src/chainlit_app/ scripts/run_chainlit.sh
git commit -m "feat: Chainlit UI with 2 profiles and tool/sub-agent step visibility"
```

## Sprint B.2 — Easy-run + docs

### Task 13: `run_local.sh` + Component B README section

**Files:**
- Create: `scripts/run_local.sh`, `docs/learning/component-b-ui.md`
- Modify: `README.md` (add a "Try it in conversation" section)

- [ ] **Step 1: Write `scripts/run_local.sh`** (no A2A; starts MLflow + Toolbox in background, Chainlit foreground)

```bash
#!/usr/bin/env bash
set -euo pipefail
bash scripts/run_mlflow.sh & MLPID=$!
bash scripts/run_toolbox.sh & TBPID=$!
sleep 4
trap "kill $MLPID $TBPID 2>/dev/null || true" EXIT
uv run chainlit run src/chainlit_app/app.py -w
```

- [ ] **Step 2: Write `docs/learning/component-b-ui.md`** and add a README section: how to launch (`bash scripts/run_local.sh`), pick a profile, chat, and **watch the tool/sub-agent steps** unfold — then open MLflow to see the same run as a trace. Explain the mapping "step in chat ⇄ span in trace." Note the `destructiveHint` annotation behavior if it surfaces in the UI.

- [ ] **Step 3: Manual verification** — from a clean state, `bash scripts/run_local.sh`, exercise both profiles, confirm steps render and traces appear. Fix docs to match actual behavior.

- [ ] **Step 4: Commit**

```bash
git add scripts/run_local.sh docs/learning/component-b-ui.md README.md
git commit -m "docs: run_local script + Component B UI guide"
```

**COMPONENT B REVIEW GATE:** A non-framework user runs one script, chats through both profiles, watches tool/sub-agent steps, and finds the matching traces in MLflow.

---

# COMPONENT C — A2A interop (advanced showcase, optional top layer)

**Deliverable:** LangChain runs as an A2A server; ADK combined mode calls it via `RemoteA2aAgent`; a third Chainlit profile exposes combined mode; combined mode emits two traces per turn.

## Sprint C.1 — LangChain A2A server

### Task 14: Wrap LangChain agent as A2A server

**Files:**
- Create: `src/langchain_agent/a2a_server.py`, `scripts/run_a2a_server.sh`

**Interfaces:**
- Produces: A2A server at `A2A_SERVER_URL` exposing an agent card + skill that proxies to `build_agent()`. Enables `mlflow.langchain.autolog()` at process start (so the server traces to `data-query-langchain`).

- [ ] **Step 1: [DOC-VERIFY] Confirm the `a2a` SDK server pattern for LangGraph**

Fetch `https://adk.dev/a2a/quickstart-exposing/index.md` and the `a2a-sdk` (a2a-samples LangGraph) reference. Confirm: `AgentCard`, `AgentSkill`, an `AgentExecutor` subclass implementing `execute(context, event_queue)`, `DefaultRequestHandler`, `A2AStarletteApplication`, and `uvicorn` run. Implement the executor to call `build_agent().ainvoke(...)` and enqueue the final text.

- [ ] **Step 2: Implement `a2a_server.py`** (to the verified API — enable tracing at process start)

```python
# src/langchain_agent/a2a_server.py  (shape; align names to verified SDK)
from src.shared.mlflow_setup import trace_langchain
from src.langchain_agent.agent import build_agent
# ... a2a imports per DOC-VERIFY ...

trace_langchain()
_graph = build_agent()

# class DataQueryExecutor(AgentExecutor):
#     async def execute(self, context, event_queue): ...call _graph.ainvoke...
# build AgentCard(name="northwind-data-query", skills=[AgentSkill(...)])
# serve with A2AStarletteApplication + uvicorn on port 9999
```

- [ ] **Step 3: Write `scripts/run_a2a_server.sh`**

```bash
#!/usr/bin/env bash
set -euo pipefail
exec uv run python -m src.langchain_agent.a2a_server
```

- [ ] **Step 4: Manual verification** — start the server; `curl http://127.0.0.1:9999/.well-known/agent-card.json` (verified path) returns the agent card.

- [ ] **Step 5: Commit**

```bash
git add src/langchain_agent/a2a_server.py scripts/run_a2a_server.sh
git commit -m "feat: expose LangChain agent as A2A server"
```

### Task 15: A2A round-trip test

**Files:**
- Test: `tests/test_a2a_roundtrip.py`

- [ ] **Step 1: Write test (skips if A2A server down)**

```python
# tests/test_a2a_roundtrip.py
import pytest
from src.shared import config

def _up(url) -> bool:
    import urllib.request
    try:
        urllib.request.urlopen(url + "/.well-known/agent-card.json", timeout=1)
        return True
    except Exception:
        return False

@pytest.mark.skipif(not _up(config.A2A_SERVER_URL), reason="A2A server not running")
def test_agent_card_served():
    import urllib.request, json
    data = json.load(urllib.request.urlopen(
        config.A2A_SERVER_URL + "/.well-known/agent-card.json", timeout=2))
    assert "name" in data
```

- [ ] **Step 2: Run test** (server up) → PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_a2a_roundtrip.py
git commit -m "test: A2A agent card round-trip"
```

## Sprint C.2 — ADK combined mode + Chainlit profile

### Task 16: RemoteA2aAgent wiring

**Files:**
- Create: `src/adk_agent/remote.py`

**Interfaces:**
- Produces: `remote.build_remote_data_agent() -> RemoteA2aAgent` (named `fetch_data`, points at `A2A_SERVER_URL`), and `remote.build_combined_root() -> SequentialAgent` = `agent.build_root(data_agent=build_remote_data_agent())`.

- [ ] **Step 1: [DOC-VERIFY] Confirm `RemoteA2aAgent` constructor**

Fetch `https://adk.dev/a2a/quickstart-consuming/index.md`. Confirm `RemoteA2aAgent(name=..., agent_card=f"{url}/.well-known/agent-card.json")` (exact kwarg names / `AGENT_CARD_WELL_KNOWN_PATH` constant).

- [ ] **Step 2: Implement**

```python
# src/adk_agent/remote.py
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent  # adjust to verified import
from src.adk_agent.agent import build_root
from src.shared import config

def build_remote_data_agent() -> RemoteA2aAgent:
    return RemoteA2aAgent(
        name="fetch_data",
        agent_card=f"{config.A2A_SERVER_URL}/.well-known/agent-card.json",
    )

def build_combined_root():
    return build_root(data_agent=build_remote_data_agent())
```

- [ ] **Step 3: Manual verification** — with MLflow + Toolbox + A2A server running, run a combined-mode query via a scratch script (`Runner(agent=build_combined_root(), ...)`). Expected: answer produced; **two** traces (one `workflow-adk`, one `data-query-langchain`).

- [ ] **Step 4: Commit**

```bash
git add src/adk_agent/remote.py
git commit -m "feat: ADK combined mode via RemoteA2aAgent"
```

### Task 17: Add `Combined (A2A)` profile to Chainlit

**Files:**
- Modify: `src/chainlit_app/app.py`, `src/chainlit_app/chainlit.md`

**Interfaces:**
- Consumes: `adk_agent.remote.build_combined_root`.

- [ ] **Step 1: Add the third profile** — extend `@cl.set_chat_profiles` with `cl.ChatProfile(name="Combined (A2A)", markdown_description="ADK orchestrator → LangChain over A2A.")`. In `@cl.on_chat_start`, when profile == "Combined (A2A)", call `trace_adk()` and build the ADK Runner from `build_combined_root()` (the remote `fetch_data` sub-agent traces itself in the A2A server process). In `@cl.on_message`, reuse the ADK step-surfacing path; surface the remote fetch as its own step. If the A2A server is unreachable, send a clear "data specialist unavailable" `cl.Message`.

- [ ] **Step 2: Manual smoke test** — with MLflow + Toolbox + A2A server + Chainlit up, select `Combined (A2A)` and ask "How many customers are in Germany?". Expected: sensible answer; **two** traces per turn (one per experiment); steps visible.

- [ ] **Step 3: Commit**

```bash
git add src/chainlit_app/app.py src/chainlit_app/chainlit.md
git commit -m "feat: add Combined (A2A) Chainlit profile"
```

## Sprint C.3 — Full orchestration & docs

### Task 18: `run_all.sh` + full README (Component C section)

**Files:**
- Create: `scripts/run_all.sh`, `docs/learning/component-c-a2a.md`
- Modify: `README.md`

- [ ] **Step 1: Write `scripts/run_all.sh`** (MLflow, Toolbox, A2A server in background; Chainlit foreground)

```bash
#!/usr/bin/env bash
set -euo pipefail
bash scripts/run_mlflow.sh & MLPID=$!
bash scripts/run_toolbox.sh & TBPID=$!
sleep 4
bash scripts/run_a2a_server.sh & A2APID=$!
sleep 4
trap "kill $MLPID $TBPID $A2APID 2>/dev/null || true" EXIT
uv run chainlit run src/chainlit_app/app.py -w
```

- [ ] **Step 2: Write `docs/learning/component-c-a2a.md`** and add a README section: what A2A is (one framework calling another as a service), the process topology (Chainlit → ADK → A2A → LangChain → Toolbox → SQLite), why combined mode produces **two** traces, and how each framework still traces independently. Include the architecture at a glance.

- [ ] **Step 3: Full-stack verification** — `bash scripts/run_all.sh`; exercise all three profiles; confirm traces in both experiments at `:5001` and two traces for the combined turn.

- [ ] **Step 4: Commit**

```bash
git add scripts/run_all.sh docs/learning/component-c-a2a.md README.md
git commit -m "docs: run_all script and Component C A2A guide"
```

**COMPONENT C REVIEW GATE:** All three profiles work through Chainlit; combined mode produces two traces; full stack starts from one script; the A2A learning doc explains the topology.

---

## Notes for implementers

- Run `uv run pytest -q` after each task; tests that need live servers **skip** when the server is down — start the relevant server and re-run once to confirm PASS before moving on.
- Start the Toolbox with `bash scripts/run_toolbox.sh` (self-bootstraps `bin/toolbox` v1.6.0; already cached in this working tree). Health: root `/` returns 200; tools over `/mcp` JSON-RPC.
- `[DOC-VERIFY]` steps are mandatory: fetch the cited URL and reconcile imports/signatures before writing code. Package/import names (`toolbox-core` vs `toolbox_core`, `a2a-sdk` vs `a2a`, `RemoteA2aAgent` import path) shift between versions.
- Keep `agent.py` files MLflow-free; if you find yourself importing mlflow there, move it to the runner. This separation is the lesson.
- Learning docs must use **real** observed output (span names, answers) — never invented numbers.
```
