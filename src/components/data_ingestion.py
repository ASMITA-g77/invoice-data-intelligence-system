
import sqlite3
import pandas as pd
from pathlib import Path

from src.logger import get_logger
from src.exception import CustomException
import sys

logger = get_logger(__name__)

DB_PATH = Path("data") / "inventory.db"


def load_freight_data(db_path=DB_PATH):
    """Load data required for freight cost prediction."""
    try:
        logger.info("Loading freight prediction data")

        with sqlite3.connect(db_path) as conn:
            df = pd.read_sql_query(
                """
                SELECT Dollars, Freight
                FROM vendor_invoice
                """,
                conn
            )

        if df.empty:
            raise ValueError("Freight dataset is empty")

        if df[["Dollars", "Freight"]].isnull().any().any():
            logger.warning("Missing values found in freight data")

        logger.info(
            "Freight data loaded successfully. Shape: %s",
            df.shape
        )
        return df

    except Exception as e:
        logger.exception("Failed to load freight data")
        raise CustomException(
            "Freight data ingestion failed", sys
        ) from e


def load_purchases_data(db_path=DB_PATH):
    """Load purchase data required for invoice analysis."""
    try:
        logger.info("Loading purchases data")

        with sqlite3.connect(db_path) as conn:
            df = pd.read_sql_query(
                "SELECT * FROM purchases",
                conn
            )

        if df.empty:
            raise ValueError("Purchases dataset is empty")

        logger.info("Purchases data loaded. Shape: %s", df.shape)
        return df

    except Exception as e:
        logger.exception("Failed to load purchases data")
        raise CustomException(
            "Purchases data ingestion failed", sys
        ) from e


def load_vendor_invoice_data(db_path=DB_PATH):
    """Load invoice-level data for anomaly detection."""
    try:
        logger.info("Loading vendor invoice data")

        with sqlite3.connect(db_path) as conn:
            df = pd.read_sql_query(
                "SELECT * FROM vendor_invoice",
                conn
            )

        if df.empty:
            raise ValueError("Vendor invoice dataset is empty")

        logger.info(
            "Vendor invoice data loaded. Shape: %s",
            df.shape
        )
        return df

    except Exception as e:
        logger.exception("Failed to load vendor invoice data")
        raise CustomException(
            "Vendor invoice ingestion failed", sys
        ) from e


def load_purchase_prices_data(db_path=DB_PATH):
    """Load reference purchase-price data."""
    try:
        logger.info("Loading purchase prices data")

        with sqlite3.connect(db_path) as conn:
            df = pd.read_sql_query(
                "SELECT * FROM purchase_prices",
                conn
            )

        if df.empty:
            raise ValueError("Purchase prices dataset is empty")

        logger.info(
            "Purchase prices data loaded. Shape: %s",
            df.shape
        )
        return df

    except Exception as e:
        logger.exception("Failed to load purchase prices data")
        raise CustomException(
            "Purchase prices ingestion failed", sys
        ) from e
