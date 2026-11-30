
import sqlite3
import sys
import pandas as pd

from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)


def prepare_freight_data(df: pd.DataFrame):
    """Clean and prepare data for freight cost prediction."""
    try:
        logger.info("Starting freight data transformation")

        required_columns = ["Dollars", "Freight"]
        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        df = df[required_columns].copy()

        for col in required_columns:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        df = df.replace(
            [float("inf"), float("-inf")],
            float("nan")
        )

        df = df.dropna(subset=required_columns)

        df = df[
            (df["Dollars"] >= 0)
            & (df["Freight"] >= 0)
        ]

        if df.empty:
            raise ValueError(
                "No valid rows remain for freight prediction"
            )

        X = df[["Dollars"]]
        y = df["Freight"]

        logger.info(
            "Freight transformation completed. X=%s, y=%s",
            X.shape,
            y.shape
        )

        return X, y

    except Exception as e:
        logger.exception("Freight transformation failed")
        raise CustomException(
            "Failed to transform freight data"
        ) from e


def prepare_anomaly_data(db_path="data/inventory.db"):
    """Create invoice-level features for anomaly detection."""
    try:
        logger.info("Starting anomaly feature engineering")

        query = """
        WITH purchase_agg AS (
            SELECT
                PONumber,
                COUNT(DISTINCT Brand) AS total_brands,
                SUM(Quantity) AS total_item_quantity,
                SUM(Dollars) AS total_item_dollars,
                AVG(
                    julianday(ReceivingDate)
                    - julianday(PODate)
                ) AS avg_receiving_delay
            FROM purchases
            GROUP BY PONumber
        )

        SELECT
            vi.PONumber,
            vi.VendorNumber,
            vi.VendorName,
            vi.InvoiceDate,
            vi.Quantity AS invoice_quantity,
            vi.Dollars AS invoice_dollars,
            vi.Freight,

            julianday(vi.InvoiceDate)
            - julianday(vi.PODate)
                AS days_to_go_invoice,

            julianday(vi.PayDate)
            - julianday(vi.InvoiceDate)
                AS days_to_pay,

            pa.total_brands,
            pa.total_item_quantity,
            pa.total_item_dollars,
            pa.avg_receiving_delay

        FROM vendor_invoice vi

        LEFT JOIN purchase_agg pa
            ON vi.PONumber = pa.PONumber
        """

        with sqlite3.connect(db_path) as conn:
            df = pd.read_sql_query(query, conn)

        if df.empty:
            raise ValueError(
                "Anomaly feature dataset is empty"
            )

        numeric_columns = [
            "invoice_quantity",
            "invoice_dollars",
            "Freight",
            "days_to_go_invoice",
            "total_item_quantity",
            "total_item_dollars",
            "avg_receiving_delay",
        ]

        for col in numeric_columns:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        df = df.replace(
            [float("inf"), float("-inf")],
            float("nan")
        )

        logger.info(
            "Anomaly features created. Shape: %s",
            df.shape
        )
        logger.info(
            "Missing values:\n%s",
            df.isnull().sum().to_string()
        )

        return df

    except Exception as e:
        logger.exception(
            "Anomaly feature engineering failed"
        )
        raise CustomException(
            "Failed to prepare anomaly features"
        ) from e
