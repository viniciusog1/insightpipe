"""Per-app Prometheus metrics (own registry so tests can create many apps)."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


class AppMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.request_duration = Histogram(
            "http_request_duration_seconds",
            "HTTP request latency",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.predictions = Counter(
            "predictions_total",
            "Predictions served",
            ["subsystem", "cache"],
            registry=self.registry,
        )
        self.data_freshness_hours = Gauge(
            "data_freshness_hours",
            "Hours since last measurement",
            ["subsystem"],
            registry=self.registry,
        )
        self.model_active_version = Gauge(
            "model_active_version",
            "Active model version",
            ["subsystem"],
            registry=self.registry,
        )
        self.model_realized_mae = Gauge(
            "model_realized_mae",
            "Latest realized MAE (daily backtest)",
            ["subsystem"],
            registry=self.registry,
        )
        self.model_drift = Gauge(
            "model_drift",
            "1 when latest evaluation flagged drift",
            ["subsystem"],
            registry=self.registry,
        )

    def render(self) -> bytes:
        return generate_latest(self.registry)
