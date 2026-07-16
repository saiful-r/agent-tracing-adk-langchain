# MLflow Tracing Across Two Agent Frameworks — Google ADK & LangChain

This project is a hands-on lesson, not a production app. It teaches you how to
add [MLflow](https://mlflow.org/) tracing to an LLM agent in two different
frameworks — **Google ADK** and **LangChain** — so you can see, in a browser,
exactly what the agent did: which tools it called, which sub-agents it
delegated to, and what each model saw and returned.

You do not need to know ADK or LangChain already. Both agents answer
questions over the same small SQLite database (Northwind: customers, orders,
products) using the same underlying tool. The point isn't the database — it's
seeing the *same kind of question* produce two differently-shaped traces,
and seeing how little code it takes to turn tracing on in each framework.

## Prerequisites

- [`uv`](https://docs.astral.sh/uv/) installed (manages the Python
  environment and runs commands via `uv run`).
- A `GOOGLE_API_KEY` in a `.env` file at the project root (used by the
  **LangChain** agent to call Gemini directly).
- A running **LiteLLM proxy** with `LITELLM_BASE_URL` + `LITELLM_MASTER_KEY`
  in the same `.env` — the **ADK** agent routes its model calls through this
  gateway instead of calling Gemini directly (see the note below).
- Nothing else to install by hand — the MCP Toolbox binary is downloaded
  automatically the first time you run it (see below).

## Configuration (`.env`)

All configuration lives in **one `.env` file at the repo root** (copy
`.env.example` to `.env` and fill it in). `src/shared/config.py` loads it by
explicit path — from the repo root, regardless of which directory you run from
— and exposes the values as constants that every agent, runner, and UI imports:

| `.env` variable | Read into (`config.py`) | Default if unset |
| --- | --- | --- |
| `GOOGLE_API_KEY` | *(used directly by the google-genai client)* | — (required) |
| `MLFLOW_TRACKING_URI` | `config.TRACKING_URI` | `http://127.0.0.1:5001` |
| `TOOLBOX_URL` | `config.TOOLBOX_URL` | `http://127.0.0.1:5000` |
| `A2A_SERVER_URL` | `config.A2A_SERVER_URL` | `http://127.0.0.1:9999` |
| `MODEL_REASONING` | `config.MODEL_REASONING` | `gemini-3.5-flash` |
| `MODEL_LITE` | `config.MODEL_LITE` | `gemini-3.1-flash-lite` |
| `LITELLM_BASE_URL` | `config.LITELLM_BASE_URL` | — (required for the ADK agent) |
| `LITELLM_MASTER_KEY` | `config.LITELLM_MASTER_KEY` | — (required for the ADK agent) |

Notes:

- **Only `GOOGLE_API_KEY` is needed for the Gemini key.** `GEMINI_API_KEY` also
  works but is redundant — google-genai prefers `GOOGLE_API_KEY` and warns if
  both are set.
- **The ADK agent goes through a LiteLLM proxy gateway.** `config.py` builds two
  gateway models — `MODEL_LITE_GW` and `MODEL_REASONING_GW` — via a small `gw()`
  helper that wraps ADK's `LiteLlm` (`litellm_proxy/<route>` pointed at
  `LITELLM_BASE_URL` with `LITELLM_MASTER_KEY`). The ADK sub-agents use these;
  the LangChain agent still calls Gemini directly with `GOOGLE_API_KEY`. The
  route names (`gemini-3.1-flash-lite`, `gemini-3.5-flash`) **must match models
  registered on your proxy** — a mismatch fails as an "Invalid model name" error
  from the proxy. `LITELLM_BASE_URL`/`LITELLM_MASTER_KEY` have no defaults, so if
  they're unset the ADK agent fails to import.
- **You do *not* need a second `.env` inside `src/adk_agent/`.** ADK's `adk web`
  loads `.env` by walking *up* from the agent folder to the filesystem root, so
  it finds this same repo-root `.env`. (If you put one in `src/adk_agent/.env`,
  ADK would use that one for the ADK agent only — creating a split. Keep a
  single `.env` at the root.)
- **`A2A_SERVER_URL` is reserved for Component C** (A2A interop), which isn't
  built yet — no code reads it today. Leave it as-is; it's there so the config
  surface stays stable when that layer lands.
- `.env` is git-ignored; `.env.example` is the committed template.

### Ports

The local services use fixed default ports. None are hard-wired beyond the
defaults below — each can be moved, but if you move one, update the matching
`.env` URL so the agents dial the right place.

| Service | Default port | How to change | Keep in sync with |
| --- | --- | --- | --- |
| MLflow tracking/UI | `5001` | edit `scripts/run_mlflow.sh` | `MLFLOW_TRACKING_URI` |
| MCP Toolbox | `5000` | `TOOLBOX_PORT=5010 bash scripts/run_toolbox.sh` | `TOOLBOX_URL` |
| `adk web` (optional) | `8000` | `ADK_WEB_PORT=8010 bash scripts/run_adk_web.sh` | — (standalone UI) |
| A2A server (Component C) | `9999` | *(not built yet)* | `A2A_SERVER_URL` |

The two TUIs (`run_langchain_tui.sh`, `run_adk_tui.sh`) don't open ports of
their own — they connect out to MLflow and the Toolbox using the `.env` URLs.

## Fastest path to a first trace

Run these in order (each `bash scripts/...` command blocks and keeps a
server running, so use separate terminals or background them):

```bash
bash scripts/run_mlflow.sh      # MLflow UI at http://127.0.0.1:5001
bash scripts/run_toolbox.sh     # DB tools at http://127.0.0.1:5000 (self-installs binary)
uv run python -m src.langchain_agent.run_traced "How many customers are in Germany?"
uv run python -m src.adk_agent.run_traced   "Which country has the most customers?"
# open http://127.0.0.1:5001 -> experiments data-query-langchain / workflow-adk
```

- `scripts/run_mlflow.sh` starts the MLflow tracking server on port 5001.
  This is where traces are recorded and where you view them.
- `scripts/run_toolbox.sh` starts the
  [MCP Toolbox for Databases](https://github.com/googleapis/genai-toolbox)
  server on port 5000. On first run it downloads the `toolbox` binary into
  `bin/` — no manual install step needed. It exposes the Northwind database
  as callable tools (e.g. `list-customers-by-country`) over MCP.
- The two `run_traced` commands each ask a real question, print the final
  answer to your terminal, and log a full trace to MLflow under a
  framework-specific experiment (`data-query-langchain` or `workflow-adk`).
- Open the MLflow UI, pick the matching experiment, and click into the trace
  to see the timeline of spans — LLM calls, tool calls, and (for ADK)
  sub-agent invocations.

## A few concepts, framework-neutral

If you're new to LLM agent frameworks, here's the minimum vocabulary you
need before reading the trace:

- **Agent** — an LLM wrapped with instructions and (optionally) tools, that
  decides what to do next based on the conversation so far, rather than
  following a fixed script.
- **Tool call** — the agent hands control to a plain function (here, a
  database query) to get real data it can't know on its own, then reads the
  result and continues. In a trace, a tool call shows up as its own span
  with inputs and outputs.
- **Sub-agent / delegation** — instead of one agent doing everything, a
  parent agent (or a fixed workflow) hands the conversation to a *different*
  agent for part of the task, then picks up the result. In a trace, this
  shows up as a nested span for each sub-agent, each with its own LLM calls
  (and possibly its own tool calls) inside it.

This project's LangChain agent does flat tool-calling: one agent, one or
more tool calls. This project's ADK agent does sub-agent delegation: a fixed
four-stage pipeline where only one stage touches the database tool.

## Try it in conversation

Once you've seen a trace, you can also *talk* to each agent interactively and
watch the mechanics live. Each framework gets a small Rich terminal chat that
**also traces every turn to MLflow**. Start the two servers first
(`bash scripts/run_mlflow.sh` and `bash scripts/run_toolbox.sh`), then:

```bash
bash scripts/run_langchain_tui.sh   # LangChain: tool-call steps + memory  -> traces to data-query-langchain
bash scripts/run_adk_tui.sh         # ADK: plan/fetch/analyze/format steps + memory -> traces to workflow-adk
bash scripts/run_adk_web.sh         # ADK (optional): adk's built-in web UI — its own trace panel, NOT MLflow
```

- The **LangChain TUI** streams each tool call (name + args + result) as a
  step, renders the answer as Markdown, and has **short-term memory** (ask a
  follow-up like "What about France?" and it remembers).
- The **ADK TUI** shows the fixed `plan → fetch_data → analyze → format`
  pipeline as steps (only `fetch_data` touches the DB tool), also with memory.
- **`adk web`** is an optional richer web UI for ADK. Note it logs to its *own*
  in-UI trace panel and **not** to our MLflow — use `run_adk_tui.sh` when you
  want the MLflow trace.

Full walkthrough — the memory/checkpointer code, the "step in chat ⇄ span in
trace" mapping, and why we use TUIs — is in
[`docs/learning/component-b-ui.md`](docs/learning/component-b-ui.md).

### Example prompts

The agents answer questions over the Northwind database using three tools
(`list-customers-by-country`, `search-products`, `get-order-details`). Try:

**LangChain TUI** — flat tool-calling, with short-term memory so follow-ups work:

```
How many customers are in Germany?
List the customers in France.
Search for products with "chef" in the name.
What are the order details for order 10248?
```

Then a multi-turn exchange — the follow-ups have no verb/subject on their own,
so they only work because the agent remembers the conversation:

```
You: How many customers are in Germany?
You: What about France?
You: And which of those two has more?
```

**ADK** (`run_adk_tui.sh`, or `adk web` → pick `adk_agent`) — a
`plan → fetch_data → analyze → format` workflow, so "which / compare / most /
fewest / rank" questions make the sub-agents do visible work you can watch in the
trace (or the Events panel in `adk web`). The pipeline shines on analytics that
need a fetch step *and* a reasoning step over the result:

*Superlatives & ranking (one country dimension):*

```
Which country has the most customers?
Which country in Europe has the fewest customers?
Rank the top 5 countries by number of customers.
List every country that has more than 5 customers.
```

*Comparisons (analyze weighs several fetched numbers):*

```
Compare the number of customers in Germany, France, and the UK.
Which has more customers: Germany or the USA — and by how many?
Do France and Spain together have more customers than Germany alone?
```

*Order & product lookups (drill into one record):*

```
What are the order details for order 10248?
How many line items are on order 10248, and which product costs the most?
Search for products with "sauce" in the name and list them.
```

These map cleanly onto the three Northwind tools
(`list-customers-by-country`, `search-products`, `get-order-details`). Questions
that need a dimension the tools don't expose (e.g. "how many products are in the
Beverages *category*") will make `fetch_data` guess or fall back to the model's
own knowledge — a useful thing to *watch* happen in the trace, but not a reliable
answer.

After any run, open MLflow → `data-query-langchain` or `workflow-adk` → the
newest trace, and match the chat steps to the spans.

## Where to go next

For the full side-by-side walkthrough — the exact tracing code, why it lives
in the runner and not the agent, and what each trace shape looks like span
by span — see
[`docs/learning/component-a-tracing.md`](docs/learning/component-a-tracing.md).
