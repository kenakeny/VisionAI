from collections import defaultdict
from threading import Lock

_LATENCY_BUCKETS_MS = (50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0)


class MetricsCollector:
    """Thread-safe in-process Prometheus metrics collector for VisionAI."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._requests: dict[tuple[str, str, str], int] = defaultdict(int)
        self._images: dict[tuple[str, str], int] = defaultdict(int)
        self._duration_sum_ms: dict[tuple[str, str], float] = defaultdict(float)
        self._duration_count: dict[tuple[str, str], int] = defaultdict(int)
        self._buckets: dict[tuple[str, str, float], int] = defaultdict(int)

    def record(
        self,
        *,
        task: str,
        mode: str,
        status: str,
        duration_ms: float | None = None,
        num_images: int = 0,
    ) -> None:
        with self._lock:
            self._requests[(task, mode, status)] += 1
            if num_images > 0:
                self._images[(task, mode)] += num_images
            if duration_ms is not None:
                key = (task, mode)
                self._duration_sum_ms[key] += duration_ms
                self._duration_count[key] += 1
                for bound in _LATENCY_BUCKETS_MS:
                    if duration_ms <= bound:
                        self._buckets[(task, mode, bound)] += 1

    def render(self, *, models_loaded: bool, unavailable_count: int = 0) -> str:
        lines: list[str] = [
            "# HELP visionai_models_loaded Whether model startup has completed (1=yes, 0=no).",
            "# TYPE visionai_models_loaded gauge",
            f"visionai_models_loaded {1 if models_loaded else 0}",
            "# HELP visionai_models_unavailable Number of optional checkpoints currently unavailable.",
            "# TYPE visionai_models_unavailable gauge",
            f"visionai_models_unavailable {unavailable_count}",
            "# HELP visionai_requests_total Total inference requests by task, mode, and status.",
            "# TYPE visionai_requests_total counter",
        ]
        with self._lock:
            for (task, mode, status), count in sorted(self._requests.items()):
                lines.append(
                    f'visionai_requests_total{{task="{task}",mode="{mode}",status="{status}"}} {count}'
                )

            lines.extend([
                "# HELP visionai_images_processed_total Total images processed by task and mode.",
                "# TYPE visionai_images_processed_total counter",
            ])
            for (task, mode), count in sorted(self._images.items()):
                lines.append(
                    f'visionai_images_processed_total{{task="{task}",mode="{mode}"}} {count}'
                )

            lines.extend([
                "# HELP visionai_inference_duration_ms Model inference duration in milliseconds.",
                "# TYPE visionai_inference_duration_ms histogram",
            ])
            for (task, mode), count in sorted(self._duration_count.items()):
                for bound in _LATENCY_BUCKETS_MS:
                    bcount = self._buckets.get((task, mode, bound), 0)
                    lines.append(
                        f'visionai_inference_duration_ms_bucket{{task="{task}",mode="{mode}",le="{bound:g}"}} {bcount}'
                    )
                lines.append(
                    f'visionai_inference_duration_ms_bucket{{task="{task}",mode="{mode}",le="+Inf"}} {count}'
                )
                total_ms = self._duration_sum_ms.get((task, mode), 0.0)
                lines.append(
                    f'visionai_inference_duration_ms_sum{{task="{task}",mode="{mode}"}} {total_ms:.2f}'
                )
                lines.append(
                    f'visionai_inference_duration_ms_count{{task="{task}",mode="{mode}"}} {count}'
                )
        return "\n".join(lines) + "\n"

    def reset(self) -> None:
        with self._lock:
            self._requests.clear()
            self._images.clear()
            self._duration_sum_ms.clear()
            self._duration_count.clear()
            self._buckets.clear()


metrics_collector = MetricsCollector()
