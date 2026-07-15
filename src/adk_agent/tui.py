"""Rich terminal chat for the ADK sequential-workflow agent (with MLflow tracing).

The ADK counterpart to the LangChain TUI. Unlike `adk web` — which runs
`agent.py` through its OWN runner and logs to its own in-UI trace panel, NOT our
MLflow — this runner calls `setup_adk_tracing()` first, so every turn is traced
to the `workflow-adk` MLflow experiment with the OpenInference span shape (and
populated Request/Response). It surfaces each sub-agent stage
(plan -> fetch_data -> analyze -> format) and each tool call as a step, and keeps
one ADK session across turns for short-term memory.

Run:  bash scripts/run_adk_tui.sh      (needs MLflow :5001 + Toolbox :5000)
"""
import asyncio
import json

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from src.shared import config
from src.shared.otel_setup import setup_adk_tracing

console = Console()


def _fmt(obj) -> str:
    """Compact string for a tool result (dict/list/str)."""
    if isinstance(obj, str):
        return obj
    try:
        return json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        return str(obj)


async def _run_turn(runner, types, user_id: str, session_id: str, question: str) -> str:
    """Run one workflow turn, printing each sub-agent stage + tool call as a step.

    Returns the final answer. A SequentialAgent emits a final-response event per
    sub-agent, so we do NOT stop early — we keep the LAST one (the `format`
    stage's output), same rule as the standalone runner.
    """
    answer = ""
    async for ev in runner.run_async(
        user_id=user_id, session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part.from_text(text=question)]),
    ):
        if not (ev.content and ev.content.parts):
            continue
        author = ev.author or "agent"
        for part in ev.content.parts:
            fc = getattr(part, "function_call", None)
            fr = getattr(part, "function_response", None)
            txt = getattr(part, "text", None)
            if fc:
                args = dict(fc.args) if fc.args else {}
                console.print(Panel(f"args: {args}", title=f"🔧 tool call · {fc.name}",
                                    border_style="yellow", expand=False))
            elif fr:
                body = _fmt(fr.response)
                console.print(Panel(body[:800] + ("…" if len(body) > 800 else ""),
                                    title=f"📊 tool result · {fr.name}",
                                    border_style="cyan", expand=False))
            elif txt and txt.strip():
                console.print(Panel(Markdown(txt.strip()), title=f"▶ {author}",
                                    border_style="blue", expand=False))
                if ev.is_final_response():
                    answer = txt.strip()
    return answer


async def _amain() -> None:
    setup_adk_tracing()  # MUST run before importing/constructing any google.adk component
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types
    from src.adk_agent.agent import root_agent

    svc = InMemorySessionService()
    runner = Runner(agent=root_agent, app_name="workflow", session_service=svc)
    user_id = "u"
    session = await svc.create_session(app_name="workflow", user_id=user_id)

    console.print(
        Panel(
            "[bold]ADK Workflow — terminal chat[/bold]\n"
            "A fixed pipeline: [blue]plan → fetch_data → analyze → format[/blue]. "
            "Each stage shows as a step; only [blue]fetch_data[/blue] touches the DB tool.\n"
            "One session is kept across turns (short-term memory); every turn is traced "
            f"to MLflow → [cyan]{config.EXPERIMENT_ADK}[/cyan].\n"
            "Type [bold]exit[/bold] (or Ctrl-D) to quit.",
            title="🧩 workflow agent",
            border_style="green",
        )
    )
    console.print(f"[dim]session id = {session.id}[/dim]\n")

    loop = asyncio.get_running_loop()
    while True:
        try:
            question = await loop.run_in_executor(
                None, lambda: Prompt.ask("[bold green]You[/bold green]")
            )
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]bye[/dim]")
            break
        if question.strip().lower() in {"exit", "quit", ":q"}:
            console.print("[dim]bye[/dim]")
            break
        if not question.strip():
            continue
        answer = await _run_turn(runner, types, user_id, session.id, question)
        console.print(Panel(Markdown(answer or "_(no answer)_"),
                            title="🤖 answer", border_style="magenta"))
        console.print()

    # Flush ADK spans. In this ADK-only process our provider is the global one
    # (no mlflow.langchain.autolog here), so get_tracer_provider() returns it.
    from opentelemetry import trace
    provider = trace.get_tracer_provider()
    for method in ("force_flush", "shutdown"):
        fn = getattr(provider, method, None)
        if callable(fn):
            fn()


def main() -> None:
    asyncio.run(_amain())


if __name__ == "__main__":
    main()
