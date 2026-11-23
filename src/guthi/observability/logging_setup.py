"""Configure structlog to write JSON lines with ts, node_id and event."""

import logging
import sys

import structlog


def configure_logging(level: str, node_id: str) -> None:
    """Send JSON lines to stderr; every line carries the node id."""
    logging.basicConfig(format="%(message)s", stream=sys.stderr, level=level)
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", key="ts"),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level)),
        # Look up sys.stderr at each write, so a replaced or closed stream (tests, CLI
        # runners) never breaks later logging.
        logger_factory=lambda *_: structlog.PrintLogger(file=sys.stderr),
        cache_logger_on_first_use=False,
    )
    structlog.contextvars.bind_contextvars(node_id=node_id)
