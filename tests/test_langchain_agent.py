def test_build_agent_returns_invocable():
    from src.langchain_agent import agent

    graph = agent.build_agent()
    assert hasattr(graph, "invoke")
