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
        # Each sub-agent of the SequentialAgent emits its own final-response
        # event, so we must NOT break on the first one (that would stop the
        # workflow after `plan`). Consume every event and keep the last final
        # response, which is the `format` sub-agent's answer.
        answer = ""
        async for ev in runner.run_async(
            user_id="u", session_id=sess.id,
            new_message=types.Content(role="user", parts=[types.Part.from_text(text=question)]),
        ):
            if ev.is_final_response() and ev.content and ev.content.parts:
                answer = (ev.content.parts[0].text or "").strip()
        print(answer)
    asyncio.run(go())

def main() -> None:
    trace_adk()
    q = " ".join(sys.argv[1:]) or "Which country has the most customers?"
    _run(q)

if __name__ == "__main__":
    main()
