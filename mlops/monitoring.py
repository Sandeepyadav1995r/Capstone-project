from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import numpy as np


@dataclass
class MetricsRegistry:
    total_predictions: int = 0
    total_errors: int = 0
    recent_flags: deque[int] = field(default_factory=lambda: deque(maxlen=100))
    latencies_ms: list[float] = field(default_factory=list)

    def record_prediction(self, latency_ms: float, cancel_flag: int | None = None) -> None:
        self.total_predictions += 1
        self.latencies_ms.append(float(latency_ms))
        if cancel_flag is not None:
            self.recent_flags.append(int(cancel_flag))

    def record_error(self) -> None:
        self.total_errors += 1

    def cancel_flag_gauge(self) -> float:
        if not self.recent_flags:
            return 0.0
        return float(sum(self.recent_flags) / len(self.recent_flags))

    def latency_percentiles(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
        arr = np.asarray(self.latencies_ms, dtype=float)
        return {
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
        }
