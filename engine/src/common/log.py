import logging

LOG_FORMAT = "%(asctime)s %(name)-30s %(levelname)-8s %(message)s"


def configure_logging(level: int | str = logging.INFO) -> None:
    """Set up root logging for a command (`AppSettings.log_level`). Library modules only call
    `logging.getLogger(__name__)`."""
    logging.basicConfig(format=LOG_FORMAT, level=level)
