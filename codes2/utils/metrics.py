"""结构化指标日志：JSONL 格式写入 processed1/metrics.jsonl"""

import json, os
from datetime import datetime
from typing import Any

import numpy as np

PROC = os.path.join(os.path.dirname(os.path.dirname(__file__)), "processed1")
METRICS_FILE = os.path.join(PROC, "metrics.jsonl")


class _NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return super().default(o)


def log_metrics(
    source: str,
    stage: str,
    metrics: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    os.makedirs(PROC, exist_ok=True)
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "stage": stage,
    }
    record.update(metrics)
    if extra:
        record.update(extra)
    with open(METRICS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, cls=_NpEncoder, ensure_ascii=False) + "\n")


def load_metrics(
    source: str | None = None,
    stage: str | None = None,
) -> list[dict[str, Any]]:
    if not os.path.exists(METRICS_FILE):
        return []
    records: list[dict[str, Any]] = []
    with open(METRICS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if source and r.get("source") != source:
                continue
            if stage and r.get("stage") != stage:
                continue
            records.append(r)
    return records
