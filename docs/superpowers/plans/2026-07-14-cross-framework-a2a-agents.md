# Cross-framework A2A Agents Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reference app where a Google ADK workflow orchestrator and a LangChain data-query agent interoperate over the A2A protocol, share one MCP-Toolbox DB tool layer (Northwind SQLite), are traced per-agent in MLflow (:5001), and are surfaced through a single Chainlit UI with three chat profiles.

**Architecture:** Each agent is an isolated, standalone-runnable package. LangChain (LangGraph `create_react_agent`) is the data-query specialist and is also wrapped as an A2A server. ADK (`SequentialAgent`) is the orchestrator and, in combined mode, calls the LangChain agent via `RemoteA2aAgent`. Tracing lives in the runner/caller layer only — agent definition files stay framework-pure.

**Tech Stack:** Python 3.13, uv, Google ADK, LangChain + LangGraph, `toolbox-core`/`toolbox-langchain`, `genai-toolbox` server, `a2a` SDK, MLflow, Chainlit, Gemini (`gemini-3.5-flash`, `gemini-3.1-flash-lite`), SQLite (Northwind).

## Global Constraints

- Python `>=3.13`; dependency management via `uv` (`uv add`, `uv run`).
- MLflow tracking URI: `http://127.0.0.1:5001`.
- **Agent definition files (`*/agent.py`) MUST contain NO MLflow code.** Tracing is enabled only in runner/caller modules.
- **Do NOT use `mlflow.google_adk.autolog()`** — it does not exist.
- ADK tracing: set `MLFLOW_USE_DEFAULT_TRACER_PROVIDER=false` **before** `import mlflow`, then `mlflow.tracing.set_destination(MlflowExperimentLocation(exp_id))`.
- LangChain tracing: `mlflow.langchain.autolog()`.
- Per-agent experiments: `data-query-langchain`, `workflow-adk`.
- DB tools are **read-only**, parameterized SQL only.
- Models: `gemini-3.5-flash` (reasoning), `gemini-3.1-flash-lite` (plan/format). Validate exact IDs via live API before first agent run.
- No LiteLLM gateway / cost-span-processor — call Gemini directly (`GOOGLE_API_KEY`/`GEMINI_API_KEY`).
- **Build subagent model:** implement with Sonnet (efficient); the orchestrator (Opus) reviews between tasks.
- **Doc-verify steps are mandatory, not optional** — for tasks marked `[DOC-VERIFY]`, fetch the cited URL and implement to the current API before writing code.

---

## File Structure

```
pyproject.toml                 # deps
.env.example                   # GOOGLE_API_KEY, ports
data/northwind.sqlite          # generated
src/
  shared/
    __init__.py
    config.py                  # model ids, ports, uris, experiment names
    db.py                      # Northwind bootstrap + verify
    mlflow_setup.py            # trace_langchain(), trace_adk() helpers
  toolbox/
    tools.yaml                 # MCP Toolbox tool defs (Northwind)
  langchain_agent/
    __init__.py
    agent.py                   # build_agent() -> compiled graph; NO mlflow
    run_traced.py              # standalone runner + autolog
    a2a_server.py              # expose agent as A2A server
  adk_agent/
    __init__.py
    agent.py                   # root_agent SequentialAgent; NO mlflow
    remote.py                  # build_remote_data_agent() -> RemoteA2aAgent
    run_traced.py              # standalone runner + set_destination
  chainlit_app/
    app.py                     # 3 chat profiles
    chainlit.md
scripts/
  run_mlflow.sh
  run_toolbox.sh
  run_a2a_server.sh
  run_chainlit.sh
  run_all.sh
tests/
  test_db.py
  test_config.py
  test_toolbox_tools.py
  test_langchain_agent.py
  test_adk_agent.py
  test_a2a_roundtrip.py
```

---

# PHASE 1 — LangChain data-query agent, standalone (Toolbox + MLflow)

Deliverable at phase end: `uv run python -m src.langchain_agent.run_traced "question"` answers a Northwind question using Toolbox tools, with a trace in the `data-query-langchain` experiment.

## Sprint 1.1 — Project setup & shared infra

### Task 1: Dependencies & env scaffold

**Files:**
- Modify: `pyproject.toml`
- Create: `.env.example`, `.gitignore` (append)

- [ ] **Step 1: Add dependencies**

Run:
```bash
uv add mlflow chainlit google-adk langchain langgraph langchain-google-genai \
       toolbox-core toolbox-langchain a2a-sdk python-dotenv
```
Expected: resolves and writes to `pyproject.toml`. If any package name 404s, search PyPI for the current name (e.g. `a2a-sdk` vs `a2a`) and adjust.

- [ ] **Step 2: Create `.env.example`**

```
GOOGLE_API_KEY=your-gemini-api-key
GEMINI_API_KEY=your-gemini-api-key
MLFLOW_TRACKING_URI=http://127.0.0.1:5001
TOOLBOX_URL=http://127.0.0.1:5000
A2A_SERVER_URL=http://127.0.0.1:9999
```

- [ ] **Step 3: Append to `.gitignore`**

```
.env
data/northwind.sqlite
mlruns/
.chainlit/
__pycache__/
```

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml .env.example .gitignore
git commit -m "chore: add deps and env scaffold"
```

### Task 2: Shared config module

**Files:**
- Create: `src/__init__.py`, `src/shared/__init__.py`, `src/shared/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `config.MODEL_REASONING: str`, `config.MODEL_LITE: str`, `config.TRACKING_URI: str`, `config.EXPERIMENT_LANGCHAIN: str`, `config.EXPERIMENT_ADK: str`, `config.TOOLBOX_URL: str`, `config.A2A_SERVER_URL: str`, `config.DB_PATH: pathlib.Path`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
from src.shared import config

def test_config_values():
    assert config.TRACKING_URI == "http://127.0.0.1:5001"
    assert config.EXPERIMENT_LANGCHAIN == "data-query-langchain"
    assert config.EXPERIMENT_ADK == "workflow-adk"
    assert "flash" in config.MODEL_REASONING
    assert "lite" in config.MODEL_LITE
    assert config.DB_PATH.name == "northwind.sqlite"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL (module not found)

- [ ] **Step 3: Write implementation**

```python
# src/shared/config.py
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

MODEL_REASONING = os.getenv("MODEL_REASONING", "gemini-3.5-flash")
MODEL_LITE = os.getenv("MODEL_LITE", "gemini-3.1-flash-lite")

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
EXPERIMENT_LANGCHAIN = "data-query-langchain"
EXPERIMENT_ADK = "workflow-adk"

TOOLBOX_URL = os.getenv("TOOLBOX_URL", "http://127.0.0.1:5000")
A2A_SERVER_URL = os.getenv("A2A_SERVER_URL", "http://127.0.0.1:9999")

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "northwind.sqlite"
```

Also create empty `src/__init__.py` and `src/shared/__init__.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/__init__.py src/shared/__init__.py src/shared/config.py tests/test_config.py
git commit -m "feat: shared config module"
```

### Task 3: Northwind DB bootstrap

**Files:**
- Create: `src/shared/db.py`
- Test: `tests/test_db.py`

**Interfaces:**
- Produces: `db.ensure_db() -> Path` (idempotent; downloads/builds Northwind SQLite at `config.DB_PATH`), `db.list_tables() -> list[str]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_db.py
from src.shared import db

def test_ensure_db_creates_file_and_tables():
    path = db.ensure_db()
    assert path.exists()
    tables = db.list_tables()
    assert "Products" in tables or "products" in tables
    assert "Customers" in tables or "customers" in tables
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_db.py -v`
Expected: FAIL

- [ ] **Step 3: [DOC-VERIFY] Choose a Northwind SQLite source and implement**

Use a well-known Northwind SQLite. Preferred: the `jpwhite3/northwind-SQLite3` `dist/northwind.db` (MIT). Fetch the raw file into `config.DB_PATH`. Implement `ensure_db()` to download once (skip if present) and `list_tables()` via `sqlite3`. If the download host is unreachable at build time, fall back to generating a minimal Products/Customers/Orders/Order Details schema with a few seeded rows so tests and demos still run — document which path was taken in a module docstring.

```python
# src/shared/db.py  (skeleton — fill download URL after verifying it resolves)
import sqlite3
import urllib.request
from pathlib import Path
from src.shared.config import DB_PATH

NORTHWIND_URL = "https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db"

def ensure_db() -> Path:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DB_PATH.exists():
        urllib.request.urlretrieve(NORTHWIND_URL, DB_PATH)
    return DB_PATH

def list_tables() -> list[str]:
    with sqlite3.connect(ensure_db()) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    return [r[0] for r in rows]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_db.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/shared/db.py tests/test_db.py
git commit -m "feat: Northwind SQLite bootstrap"
```

### Task 4: MLflow tracing helpers

**Files:**
- Create: `src/shared/mlflow_setup.py`
- Test: `tests/test_config.py` (extend — import-only smoke)

**Interfaces:**
- Produces: `mlflow_setup.trace_langchain() -> None` (sets uri+experiment, calls `mlflow.langchain.autolog()`), `mlflow_setup.trace_adk() -> str` (sets env+uri+experiment, calls `set_destination`, returns experiment_id). **`trace_adk` must be importable without importing mlflow at module top-level in agent code** — env var is set inside the function before `import mlflow`.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_config.py
def test_mlflow_helpers_importable():
    from src.shared import mlflow_setup
    assert callable(mlflow_setup.trace_langchain)
    assert callable(mlflow_setup.trace_adk)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_config.py::test_mlflow_helpers_importable -v`
Expected: FAIL

- [ ] **Step 3: Write implementation**

```python
# src/shared/mlflow_setup.py
import os
from src.shared import config

def trace_langchain() -> None:
    import mlflow
    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_LANGCHAIN)
    mlflow.langchain.autolog()

def trace_adk() -> str:
    # MUST be set before importing mlflow so MLflow claims the OTel provider.
    os.environ.setdefault("MLFLOW_USE_DEFAULT_TRACER_PROVIDER", "false")
    import mlflow
    from mlflow.entities import MlflowExperimentLocation
    mlflow.set_tracking_uri(config.TRACKING_URI)
    exp = mlflow.set_experiment(config.EXPERIMENT_ADK)
    mlflow.tracing.set_destination(MlflowExperimentLocation(exp.experiment_id))
    return exp.experiment_id
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_config.py::test_mlflow_helpers_importable -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/shared/mlflow_setup.py tests/test_config.py
git commit -m "feat: per-agent MLflow tracing helpers"
```

## Sprint 1.2 — MCP Toolbox tool layer

### Task 5: `tools.yaml` + Toolbox run script

**Files:**
- Create: `src/toolbox/tools.yaml`, `scripts/run_toolbox.sh`, `scripts/run_mlflow.sh`

**Interfaces:**
- Produces: a running Toolbox server at `TOOLBOX_URL` exposing a toolset named `northwind` with tools: `search-products`, `get-order-details`, `list-customers-by-country`, `run-readonly-sql`.

- [ ] **Step 1: [DOC-VERIFY] Confirm `genai-toolbox` config + install**

Fetch `https://adk.dev/integrations/mcp-toolbox-for-databases/index.md` and the Toolbox `tools.yaml` reference for the **sqlite** source. Confirm the `sources`/`tools`/`toolsets` schema and how to run the binary (release binary vs `docker run`).

- [ ] **Step 2: Write `tools.yaml`** (adjust keys to the verified schema)

```yaml
sources:
  northwind:
    kind: sqlite
    database: ./data/northwind.sqlite
tools:
  search-products:
    kind: sqlite-sql
    source: northwind
    description: Search products by name substring.
    parameters:
      - name: q
        type: string
        description: name substring
    statement: SELECT ProductID, ProductName, UnitPrice FROM Products WHERE ProductName LIKE '%' || $1 || '%' LIMIT 25;
  list-customers-by-country:
    kind: sqlite-sql
    source: northwind
    description: List customers in a country.
    parameters:
      - name: country
        type: string
        description: country name
    statement: SELECT CustomerID, CompanyName, City FROM Customers WHERE Country = $1 LIMIT 50;
  get-order-details:
    kind: sqlite-sql
    source: northwind
    description: Line items for an order id.
    parameters:
      - name: order_id
        type: integer
        description: order id
    statement: SELECT ProductID, UnitPrice, Quantity, Discount FROM "Order Details" WHERE OrderID = $1;
  run-readonly-sql:
    kind: sqlite-sql
    source: northwind
    description: Run a read-only SELECT statement.
    parameters:
      - name: sql
        type: string
        description: a single SELECT statement
    statement: $1
toolsets:
  northwind:
    - search-products
    - list-customers-by-country
    - get-order-details
    - run-readonly-sql
```
> Note: if the verified schema does not support raw-statement passthrough for `run-readonly-sql`, drop that tool and rely on the three parameterized tools.

- [ ] **Step 3: Write `scripts/run_toolbox.sh`** (adjust to verified run method)

```bash
#!/usr/bin/env bash
set -euo pipefail
# Requires the `toolbox` binary on PATH (see run script from DOC-VERIFY step).
exec toolbox --tools-file src/toolbox/tools.yaml --port 5000
```

- [ ] **Step 4: Write `scripts/run_mlflow.sh`**

```bash
#!/usr/bin/env bash
set -euo pipefail
exec uv run mlflow server --host 127.0.0.1 --port 5001
```

- [ ] **Step 5: Manual verification**

Start MLflow (`bash scripts/run_mlflow.sh`) and Toolbox (`bash scripts/run_toolbox.sh`) in two terminals. Confirm `curl http://127.0.0.1:5000/` (or the verified health path) responds. Record the exact health path in a comment.

- [ ] **Step 6: Commit**

```bash
git add src/toolbox/tools.yaml scripts/run_toolbox.sh scripts/run_mlflow.sh
git commit -m "feat: MCP Toolbox tools.yaml + run scripts"
```

### Task 6: Toolbox tool contract test

**Files:**
- Test: `tests/test_toolbox_tools.py`

**Interfaces:**
- Consumes: running Toolbox at `TOOLBOX_URL`; `toolbox-core` `ToolboxClient`/`ToolboxSyncClient`.

- [ ] **Step 1: [DOC-VERIFY] Confirm `toolbox-core` client API**

Fetch `https://docs.langchain.com/oss/python/integrations/tools/mcp_toolbox` and the `toolbox-core` README to confirm how to load a toolset (`ToolboxSyncClient(url).load_toolset("northwind")`) and invoke a tool.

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

- [ ] **Step 3: Run test**

Run: `uv run pytest tests/test_toolbox_tools.py -v` (with Toolbox running)
Expected: PASS (or SKIP if server down — start it and re-run once to confirm PASS)

- [ ] **Step 4: Commit**

```bash
git add tests/test_toolbox_tools.py
git commit -m "test: Toolbox toolset contract"
```

## Sprint 1.3 — LangChain agent + traced runner

### Task 7: LangChain data-query agent

**Files:**
- Create: `src/langchain_agent/__init__.py`, `src/langchain_agent/agent.py`
- Test: `tests/test_langchain_agent.py`

**Interfaces:**
- Produces: `agent.build_agent() -> <compiled LangGraph>` — a `create_react_agent` over Toolbox tools loaded via `toolbox-langchain`, model `config.MODEL_REASONING`, invoked with `{"messages": [{"role":"user","content": ...}]}`. **No MLflow.**

- [ ] **Step 1: [DOC-VERIFY] Confirm `toolbox-langchain` + `create_react_agent`**

Fetch `https://docs.langchain.com/oss/python/integrations/tools/mcp_toolbox` for `toolbox-langchain` (`ToolboxClient(...).load_toolset(...)` returning LangChain tools) and the current `create_react_agent` import path (`langgraph.prebuilt`).

- [ ] **Step 2: Write the failing test (mocked model, real tool objects)**

```python
# tests/test_langchain_agent.py
def test_build_agent_returns_invocable():
    from src.langchain_agent import agent
    graph = agent.build_agent()
    assert hasattr(graph, "invoke")
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/test_langchain_agent.py -v`
Expected: FAIL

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

- [ ] **Step 5: Run test to verify it passes** (requires Toolbox running)

Run: `uv run pytest tests/test_langchain_agent.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/langchain_agent/__init__.py src/langchain_agent/agent.py tests/test_langchain_agent.py
git commit -m "feat: LangChain data-query agent"
```

### Task 8: Traced standalone runner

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

- [ ] **Step 2: Manual end-to-end verification**

With MLflow + Toolbox running:
Run: `uv run python -m src.langchain_agent.run_traced "How many customers are in Germany?"`
Expected: a numeric answer; a new trace visible at `http://127.0.0.1:5001` under `data-query-langchain`.

- [ ] **Step 3: Commit**

```bash
git add src/langchain_agent/run_traced.py
git commit -m "feat: traced standalone LangChain runner"
```

**PHASE 1 REVIEW GATE:** LangChain agent answers Northwind questions standalone with a visible MLflow trace.

---

# PHASE 2 — ADK workflow orchestrator, standalone

Deliverable: `uv run python -m src.adk_agent.run_traced "question"` runs the Sequential workflow using a **local** Toolbox sub-agent and logs a trace to `workflow-adk`.

## Sprint 2.1 — ADK agents & Sequential workflow

### Task 9: ADK Sequential workflow with local Toolbox sub-agent

**Files:**
- Create: `src/adk_agent/__init__.py`, `src/adk_agent/agent.py`
- Test: `tests/test_adk_agent.py`

**Interfaces:**
- Produces: `agent.root_agent: SequentialAgent` with sub-agents `plan` (`LlmAgent`, `MODEL_LITE`), `fetch_data` (`LlmAgent` with `ToolboxToolset` northwind tools, `MODEL_REASONING`), `analyze` (`LlmAgent`, `MODEL_REASONING`), `format` (`LlmAgent`, `MODEL_LITE`). Also `agent.build_root(data_agent=None) -> SequentialAgent` so combined mode can inject a remote `fetch_data`. **No MLflow.**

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

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/test_adk_agent.py -v`
Expected: FAIL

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

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/test_adk_agent.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/adk_agent/__init__.py src/adk_agent/agent.py tests/test_adk_agent.py
git commit -m "feat: ADK sequential workflow with local Toolbox sub-agent"
```

## Sprint 2.2 — ADK traced runner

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

- [ ] **Step 2: Manual end-to-end verification**

With MLflow + Toolbox running:
Run: `uv run python -m src.adk_agent.run_traced "Which country has the most customers?"`
Expected: an answer; a trace under `workflow-adk` with plan→fetch→analyze→format spans.

- [ ] **Step 3: Commit**

```bash
git add src/adk_agent/run_traced.py
git commit -m "feat: traced standalone ADK runner"
```

**PHASE 2 REVIEW GATE:** ADK workflow runs standalone end-to-end with a 4-step trace.

---

# PHASE 3 — A2A integration + Chainlit UI

Deliverable: LangChain runs as an A2A server; ADK combined mode calls it via `RemoteA2aAgent`; one Chainlit app exposes all three modes.

## Sprint 3.1 — LangChain A2A server

### Task 11: Wrap LangChain agent as A2A server

**Files:**
- Create: `src/langchain_agent/a2a_server.py`, `scripts/run_a2a_server.sh`

**Interfaces:**
- Produces: A2A server at `A2A_SERVER_URL` exposing an agent card + skill that proxies to `build_agent()`. Enables `mlflow.langchain.autolog()` (so the server process traces to `data-query-langchain`).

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

- [ ] **Step 4: Manual verification**

Start the server; `curl http://127.0.0.1:9999/.well-known/agent-card.json` (verified path) returns the agent card.

- [ ] **Step 5: Commit**

```bash
git add src/langchain_agent/a2a_server.py scripts/run_a2a_server.sh
git commit -m "feat: expose LangChain agent as A2A server"
```

### Task 12: A2A round-trip test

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

- [ ] **Step 2: Run test** (server up) → PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_a2a_roundtrip.py
git commit -m "test: A2A agent card round-trip"
```

## Sprint 3.2 — ADK combined mode

### Task 13: RemoteA2aAgent wiring

**Files:**
- Create: `src/adk_agent/remote.py`

**Interfaces:**
- Produces: `remote.build_remote_data_agent() -> RemoteA2aAgent` (named `fetch_data`, points at `A2A_SERVER_URL`), and `remote.build_combined_root() -> SequentialAgent` = `agent.build_root(data_agent=build_remote_data_agent())`.

- [ ] **Step 1: [DOC-VERIFY] Confirm `RemoteA2aAgent` constructor**

Fetch `https://adk.dev/a2a/quickstart-consuming/index.md`. Confirm `RemoteA2aAgent(name=..., agent_card=f"{url}/.well-known/agent-card.json")` (exact kwarg names/AGENT_CARD_WELL_KNOWN_PATH constant).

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

- [ ] **Step 3: Manual verification**

With MLflow + Toolbox + A2A server running, run a combined-mode query via a scratch script (`Runner(agent=build_combined_root(), ...)`). Expected: answer produced; **two** traces (one `workflow-adk`, one `data-query-langchain`).

- [ ] **Step 4: Commit**

```bash
git add src/adk_agent/remote.py
git commit -m "feat: ADK combined mode via RemoteA2aAgent"
```

## Sprint 3.3 — Chainlit UI

### Task 14: Chainlit app with 3 chat profiles

**Files:**
- Create: `src/chainlit_app/app.py`, `src/chainlit_app/chainlit.md`, `scripts/run_chainlit.sh`

**Interfaces:**
- Consumes: `langchain_agent.agent.build_agent`, `adk_agent.agent.build_root`, `adk_agent.remote.build_combined_root`, tracing helpers.
- Produces: Chainlit app with `ChatProfile`s `ADK Workflow`, `LangChain Data-Query`, `Combined (A2A)`; each turn routes to the selected backend and applies that backend's tracing.

- [ ] **Step 1: [DOC-VERIFY] Confirm Chainlit chat profiles + ADK Runner streaming**

Fetch Chainlit docs for `@cl.set_chat_profiles` / `cl.user_session` and confirm running an async ADK `Runner` inside `@cl.on_message`. Note: call `trace_langchain()` / `trace_adk()` once per session in `@cl.on_chat_start` based on the chosen profile.

- [ ] **Step 2: Implement `app.py`** (to verified Chainlit API)

```python
# src/chainlit_app/app.py  (shape)
import chainlit as cl
from src.shared.mlflow_setup import trace_langchain, trace_adk

@cl.set_chat_profiles
async def profiles():
    return [
        cl.ChatProfile(name="LangChain Data-Query", markdown_description="Direct data-query agent."),
        cl.ChatProfile(name="ADK Workflow", markdown_description="Sequential workflow (local tools)."),
        cl.ChatProfile(name="Combined (A2A)", markdown_description="ADK orchestrator → LangChain over A2A."),
    ]

@cl.on_chat_start
async def start():
    profile = cl.user_session.get("chat_profile")
    if profile == "LangChain Data-Query":
        trace_langchain()
        from src.langchain_agent.agent import build_agent
        cl.user_session.set("mode", "lc"); cl.user_session.set("graph", build_agent())
    else:
        trace_adk()
        if profile == "Combined (A2A)":
            from src.adk_agent.remote import build_combined_root as build
        else:
            from src.adk_agent.agent import build_root as build
        # build ADK Runner + session here per verified API
        cl.user_session.set("mode", "adk")

@cl.on_message
async def on_message(msg: cl.Message):
    # route to lc graph.ainvoke OR adk runner.run_async per stored mode;
    # stream/emit final text as cl.Message(...).send()
    ...
```

- [ ] **Step 3: Write `chainlit.md`** (welcome text naming the 3 profiles) and `scripts/run_chainlit.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
exec uv run chainlit run src/chainlit_app/app.py -w
```

- [ ] **Step 4: Manual smoke test (all 3 profiles)**

Start MLflow + Toolbox + A2A server, then Chainlit. In the UI, select each profile in turn and ask "How many customers are in Germany?". Expected: sensible answers; traces appear in the correct experiment(s) — Combined produces two.

- [ ] **Step 5: Commit**

```bash
git add src/chainlit_app/ scripts/run_chainlit.sh
git commit -m "feat: Chainlit UI with 3 chat profiles"
```

## Sprint 3.4 — Orchestration & docs

### Task 15: `run_all` script + README

**Files:**
- Create: `scripts/run_all.sh`, `README.md`

- [ ] **Step 1: Write `scripts/run_all.sh`** (starts MLflow, Toolbox, A2A server in background; then Chainlit foreground)

```bash
#!/usr/bin/env bash
set -euo pipefail
uv run mlflow server --host 127.0.0.1 --port 5001 & MLPID=$!
toolbox --tools-file src/toolbox/tools.yaml --port 5000 & TBPID=$!
sleep 3
uv run python -m src.langchain_agent.a2a_server & A2APID=$!
sleep 3
trap "kill $MLPID $TBPID $A2APID" EXIT
uv run chainlit run src/chainlit_app/app.py -w
```

- [ ] **Step 2: Write `README.md`** — prerequisites (`toolbox` binary, `GOOGLE_API_KEY`), the 5 processes, how to run each phase standalone, where traces land, and the architecture diagram (ADK ⇄ A2A ⇄ LangChain ⇄ Toolbox ⇄ SQLite).

- [ ] **Step 3: Full-stack verification**

Run `bash scripts/run_all.sh`; exercise all three profiles; confirm traces in both experiments at `:5001`.

- [ ] **Step 4: Commit**

```bash
git add scripts/run_all.sh README.md
git commit -m "docs: run_all script and README"
```

**PHASE 3 REVIEW GATE:** All three modes work through Chainlit; combined mode produces two traces; full stack starts from one script.

---

## Notes for implementers

- Run `uv run pytest -q` after each task; tests that need live servers **skip** when the server is down — start the relevant server and re-run once to confirm PASS before moving on.
- `[DOC-VERIFY]` steps are mandatory: fetch the cited URL and reconcile imports/signatures before writing code. Package/import names (`toolbox-core` vs `toolbox_core`, `a2a-sdk` vs `a2a`, `RemoteA2aAgent` import path) shift between versions.
- Confirm the two Gemini model IDs against the live API before Task 7's first real run:
  `uv run python -c "from google import genai; c=genai.Client(); [print(m.name) for m in c.models.list()]"`.
- Keep `agent.py` files MLflow-free; if you find yourself importing mlflow there, move it to the runner.
```
