"""Rich terminal chat for the LangChain data-query agent.

A tiny interactive UI (the LangChain counterpart to ADK's `adk web`):
- ask questions in a loop;
- each tool call the agent makes is shown as a step (name + args + result);
- the answer is rendered as Markdown;
- short-term memory is ON via a LangGraph checkpointer + a per-session thread_id,
  so follow-up questions ("and Brazil?") remember the conversation;
- every turn is traced to the `data-query-langchain` MLflow experiment
  (tracing lives here in the runner, not in agent.py).

Run:  bash scripts/run_langchain_tui.sh      (needs MLflow :5001 + Toolbox :5000)
"""
import uuid

from langgraph.checkpoint.memory import InMemorySaver
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from src.shared import config
from src.shared.mlflow_setup import trace_langchain
from src.langchain_agent.agent import build_agent

console = Console()


def _text(content) -> str:
    """Flatten LangChain message content (str or list-of-blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            b.get("text", "") for b in content if isinstance(b, dict)
        ).strip()
    return str(content)


def _render_stream(graph, question: str, cfg: dict) -> str:
    """Stream one turn, printing each tool call/result as a step. Returns the answer."""
    answer = ""
    for chunk in graph.stream(
        {"messages": [{"role": "user", "content": question}]},
        config=cfg,
        stream_mode="updates",
    ):
        for update in chunk.values():
            for msg in (update or {}).get("messages", []) or []:
                tool_calls = getattr(msg, "tool_calls", None)
                if tool_calls:
                    for tc in tool_calls:
                        console.print(
                            Panel(
                                f"args: {tc.get('args')}",
                                title=f"🔧 tool call · {tc.get('name')}",
                                border_style="yellow",
                                expand=False,
                            )
                        )
                elif type(msg).__name__ == "ToolMessage":
                    result = str(getattr(msg, "content", ""))
                    console.print(
                        Panel(
                            result[:800] + ("…" if len(result) > 800 else ""),
                            title="📊 tool result",
                            border_style="cyan",
                            expand=False,
                        )
                    )
                else:
                    text = _text(getattr(msg, "content", ""))
                    if text.strip():
                        answer = text
    return answer


def main() -> None:
    trace_langchain()  # -> MLflow experiment 'data-query-langchain'
    graph = build_agent(checkpointer=InMemorySaver())  # short-term memory ON
    thread_id = str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": thread_id}}

    console.print(
        Panel(
            "[bold]LangChain Data-Query — terminal chat[/bold]\n"
            "Ask about the Northwind database (customers, products, orders).\n"
            "Tool calls show as steps; memory is on for this session; every turn "
            f"is traced to MLflow → [cyan]{config.EXPERIMENT_LANGCHAIN}[/cyan].\n"
            "Type [bold]exit[/bold] (or Ctrl-D) to quit.",
            title="🦜 data-query agent",
            border_style="green",
        )
    )
    console.print(f"[dim]session thread_id = {thread_id}[/dim]\n")

    while True:
        try:
            question = Prompt.ask("[bold green]You[/bold green]")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]bye[/dim]")
            break
        if question.strip().lower() in {"exit", "quit", ":q"}:
            console.print("[dim]bye[/dim]")
            break
        if not question.strip():
            continue
        with console.status("[dim]thinking…[/dim]"):
            answer = _render_stream(graph, question, cfg)
        console.print(Panel(Markdown(answer or "_(no answer)_"),
                            title="🤖 answer", border_style="magenta"))
        console.print()


if __name__ == "__main__":
    main()
