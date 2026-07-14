"""Inspect the latest trace in a spike experiment: Request/Response + span shape.

Usage: uv run python otlp_inspect.py adk-otlp-spike-builtin
"""
import sys
from collections import Counter

import mlflow
from src.shared import config

mlflow.set_tracking_uri(config.TRACKING_URI)
exp_name = sys.argv[1]
exp = mlflow.get_experiment_by_name(exp_name)
if exp is None:
    print(f"EXPERIMENT {exp_name!r} NOT FOUND")
    sys.exit(0)

print("=" * 70)
print("EXPERIMENT:", exp_name, "id:", exp.experiment_id)
df = mlflow.search_traces(experiment_ids=[exp.experiment_id], max_results=1)
print("traces found:", len(df))
if len(df) == 0:
    sys.exit(0)

tid = df.iloc[0]["trace_id"]
tr = mlflow.get_trace(tid)
info = tr.info
print("latest trace_id:", tid)
print("request_preview :", repr(getattr(info, "request_preview", "<no attr>")))
print("response_preview:", repr(getattr(info, "response_preview", "<no attr>"))[:400])

spans = tr.data.spans
byid = {s.span_id: s.name for s in spans}
print("num spans:", len(spans))
print("type counts:", dict(Counter(str(s.span_type) for s in spans)))
root = next((s for s in spans if not s.parent_id), spans[0])
print("root span:", repr(root.name), "type=", repr(root.span_type))
print("  root.inputs :", repr(root.inputs)[:200])
print("  root.outputs:", repr(root.outputs)[:200])
print("--- span tree (first 45) ---")
for s in spans[:45]:
    parent = byid.get(s.parent_id) if s.parent_id else None
    print(f"- {s.name!r} type={s.span_type!r} parent={parent!r}")
