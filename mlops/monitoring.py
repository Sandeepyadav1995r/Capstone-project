from collections import deque
from dataclasses import dataclass, field
import numpy as np
@dataclass
class MetricsRegistry:
    total_predictions: int = 0
    total_errors: int = 0
    recent_flags: deque = field(default_factory=lambda: deque(maxlen=100))
    latencies_ms: list = field(default_factory=list)
    record_prediction = lambda self, latency_ms, cancel_flag=None: (setattr(self, 'total_predictions', self.total_predictions + 1), self.latencies_ms.append(float(latency_ms)), cancel_flag is not None and self.recent_flags.append(int(cancel_flag)))
    record_error = lambda self: setattr(self, 'total_errors', self.total_errors + 1)
    cancel_flag_gauge = lambda self: float(sum(self.recent_flags) / len(self.recent_flags)) if self.recent_flags else 0.0
    latency_percentiles = lambda self: {'p50_ms': float(np.percentile(self.latencies_ms, 50)), 'p95_ms': float(np.percentile(self.latencies_ms, 95)), 'p99_ms': float(np.percentile(self.latencies_ms, 99))} if self.latencies_ms else {'p50_ms': 0.0, 'p95_ms': 0.0, 'p99_ms': 0.0}

