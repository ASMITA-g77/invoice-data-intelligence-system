
import logging
import os
from datetime import datetime

# Create logs directory
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

# Create a daily log file
LOG_FILE = os.path.join(
    LOG_DIR,
    f"invoice_{datetime.now().strftime('%Y_%m_%d')}.log"
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    ),
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ],
    force=True
)


def get_logger(name: str):
    """Return a named logger."""
    return logging.getLogger(name)
