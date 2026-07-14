def test_root_agent_is_sequential_with_four_steps():
    from src.adk_agent import agent

    root = agent.root_agent
    assert root.__class__.__name__ == "SequentialAgent"
    assert len(root.sub_agents) == 4


def test_build_root_accepts_injected_data_agent():
    from google.adk.agents import LlmAgent

    from src.adk_agent import agent
    from src.shared import config

    # Component C injects a real BaseAgent (a RemoteA2aAgent) in place of the
    # local fetch_data sub-agent. Use a real BaseAgent stand-in here so the
    # injection path exercises the same validated construction as production.
    injected = LlmAgent(name="fetch_data", model=config.MODEL_LITE, instruction="stub")
    root = agent.build_root(data_agent=injected)
    assert injected in root.sub_agents
