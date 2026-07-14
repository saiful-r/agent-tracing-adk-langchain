from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from toolbox_langchain import ToolboxClient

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
    return create_agent(llm, tools, system_prompt=SYSTEM)
