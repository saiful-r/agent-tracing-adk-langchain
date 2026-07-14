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
