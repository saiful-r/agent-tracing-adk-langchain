"""ADK SequentialAgent workflow: plan -> fetch_data -> analyze -> format.

Demonstrates sub-agent orchestration over the shared MCP Toolbox Northwind
tools. No MLflow tracing here — that is added by a later task's runner.
"""

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.tools.toolbox_toolset import ToolboxToolset

from src.shared import config


def _local_data_agent() -> LlmAgent:
    toolset = ToolboxToolset(config.TOOLBOX_URL, toolset_name="northwind")
    return LlmAgent(
        name="fetch_data",
        model=config.MODEL_REASONING_GW,
        instruction="Fetch the data needed to answer, using the Northwind tools.",
        tools=[toolset],
        output_key="data",
    )


def build_root(data_agent=None) -> SequentialAgent:
    plan = LlmAgent(
        name="plan",
        model=config.MODEL_LITE_GW,
        instruction="Restate the user's question as a concise data-fetch plan.",
        output_key="plan",
    )
    fetch = data_agent or _local_data_agent()
    analyze = LlmAgent(
        name="analyze",
        model=config.MODEL_REASONING_GW,
        instruction="Analyze {data} to answer the question. Be precise.",
        output_key="analysis",
    )
    fmt = LlmAgent(
        name="format",
        model=config.MODEL_LITE_GW,
        instruction="Format {analysis} as a short, clear answer.",
    )
    # A real injected data_agent (Component C's RemoteA2aAgent) is a BaseAgent,
    # so the normal validated constructor handles it and wires parent_agent.
    return SequentialAgent(name="orchestrator", sub_agents=[plan, fetch, analyze, fmt])


root_agent = build_root()
