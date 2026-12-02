"""Send optional, structured feedback telemetry to Application Insights."""

import logging
import os

_logger = logging.getLogger('sentiment_api.feedback')
_diagnostics = logging.getLogger(__name__)
_configured = False


def configure_telemetry() -> None:
    """Initialize the exporter once when the connection string is configured."""
    global _configured
    if _configured or not os.getenv('APPLICATIONINSIGHTS_CONNECTION_STRING', '').strip():
        return
    try:
        from microsoft.opentelemetry import use_microsoft_opentelemetry

        use_microsoft_opentelemetry(enable_azure_monitor=True, logger_name='sentiment_api.feedback')
        _logger.setLevel(logging.INFO)
        _configured = True
    except Exception:
        # Feedback must remain usable even when the optional exporter cannot start.
        _diagnostics.error('Application Insights initialization failed; feedback remains stored locally.')


def emit_incorrect_prediction(details: dict) -> None:
    """Emit one trace after a negative feedback has been saved successfully."""
    if not _configured:
        return
    _logger.info('incorrect_prediction', extra=details)
