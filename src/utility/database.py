
import sqlite3
from contextlib import contextmanager

from src.logger import get_logger
from src.exception import CustomException

import sys

logger = get_logger(__name__)


@contextmanager
def get_db_connection(db_path):
    conn = None

    try:
        logger.info("Connecting to SQLite database")

        conn = sqlite3.connect(db_path)
        yield conn

    except Exception as e:
        logger.exception("Database operation failed")
        raise CustomException(
            "Failed to access SQLite database",
            sys
        ) from e

    finally:
        if conn is not None:
            conn.close()
            logger.info("Database connection closed")
