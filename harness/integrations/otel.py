"""
OpenTelemetry integration.

Configures an OTLP exporter so eval runs emit traces to:
  - Google Cloud Observability
  - Arize Phoenix
  - Langfuse
  - Jaeger / any OTLP-compatible backend
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from harness.core.config import OtelConfig

logger = logging.getLogger(__name__)


def setup_otel(config: "OtelConfig") -> None:
    """Initialise the global TracerProvider with OTLP export."""
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.resources import Resource

    resource = Resource.create({"service.name": config.service_name})
    provider = TracerProvider(resource=resource)

    if config.protocol == "grpc":
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        exporter = OTLPSpanExporter(
            endpoint=config.endpoint,
            headers=config.headers,
        )
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        exporter = OTLPSpanExporter(
            endpoint=config.endpoint,
            headers=config.headers,
        )

    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    logger.info("OpenTelemetry configured → %s (%s)", config.endpoint, config.protocol)


def get_tracer(name: str = "agent-test-harness") -> "trace.Tracer":
    from opentelemetry import trace
    return trace.get_tracer(name)
