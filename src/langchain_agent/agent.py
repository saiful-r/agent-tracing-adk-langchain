from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from toolbox_langchain import ToolboxClient

from src.shared import config

SYSTEM = (
    "You are a data-query specialist for the Northwind database. "
    "Use the provided tools to answer questions with real data. "
    "Never invent numbers; if a tool returns nothing, say so."
)


def build_agent(checkpointer=None):
    """Build the Northwind data-query agent.

    Pass a LangGraph checkpointer (e.g. ``InMemorySaver()``) to give the agent
    short-term memory across turns; invocations must then supply a
    ``config={"configurable": {"thread_id": ...}}``. Left as ``None`` (the
    default), the agent is stateless per invocation — that is how the
    standalone ``run_traced.py`` runner uses it. No MLflow/tracing code here;
    checkpointing is a LangGraph statefulness feature, not observability.
    """
    client = ToolboxClient(config.TOOLBOX_URL)
    tools = client.load_toolset("northwind")
    llm = ChatGoogleGenerativeAI(model=config.MODEL_REASONING)
    return create_agent(llm, tools, system_prompt=SYSTEM, checkpointer=checkpointer)
