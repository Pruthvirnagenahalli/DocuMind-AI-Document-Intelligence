import logging


def setup_logging(level: str = "INFO") -> None:
    """Configure application-wide logging without duplicating handlers."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()

    if not root_logger.handlers:
        logging.basicConfig(
            level=numeric_level,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        )
    else:
        root_logger.setLevel(numeric_level)
