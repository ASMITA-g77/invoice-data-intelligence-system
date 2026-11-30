
import os
import joblib
import numpy as np
import pandas as pd

from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)

FREIGHT_MODEL_PATH = os.path.join(
    "artifacts", "freight_model.pkl"
)

ANOMALY_MODEL_PATH = os.path.join(
    "artifacts", "anomaly_model.pkl"
)

THRESHOLD_PATH = os.path.join(
    "artifacts", "anomaly_thresholds.pkl"
)

ANOMALY_FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "days_to_go_invoice",
    "total_item_quantity",
    "total_item_dollars",
    "avg_receiving_delay",
]


class InvoicePredictionPipeline:

    def __init__(self):
        self.freight_model = None
        self.anomaly_model = None
        self.thresholds = None

    def _load_model(self, path):
        try:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Model not found: {path}. Train it first."
                )

            return joblib.load(path)

        except Exception as e:
            logger.exception(
                "Model loading failed: %s", path
            )
            raise CustomException(
                f"Unable to load model: {path}"
            ) from e

    # ---------------- FREIGHT PREDICTION ----------------

    def predict_freight(self, dollars):
        try:
            dollars = float(dollars)

            if not np.isfinite(dollars) or dollars < 0:
                raise ValueError(
                    "Invoice amount must be non-negative."
                )

            if self.freight_model is None:
                self.freight_model = self._load_model(
                    FREIGHT_MODEL_PATH
                )

            X = pd.DataFrame({
                "Dollars": [dollars]
            })

            prediction = float(
                self.freight_model.predict(X)[0]
            )

            return {
                "Dollars": dollars,
                "Predicted_Freight": max(0.0, prediction),
            }

        except Exception as e:
            logger.exception("Freight prediction failed")
            raise CustomException(
                "Freight prediction failed"
            ) from e

    def predict_freight_batch(self, df):
        try:
            if df.empty or "Dollars" not in df.columns:
                raise ValueError(
                    "CSV must contain a non-empty Dollars column."
                )

            result = df.copy()

            dollars = pd.to_numeric(
                result["Dollars"], errors="coerce"
            )

            if (
                dollars.isna().any()
                or not np.isfinite(dollars).all()
                or (dollars < 0).any()
            ):
                raise ValueError(
                    "Dollars must contain valid "
                    "non-negative numbers."
                )

            if self.freight_model is None:
                self.freight_model = self._load_model(
                    FREIGHT_MODEL_PATH
                )

            X = pd.DataFrame({
                "Dollars": dollars
            })

            predictions = self.freight_model.predict(X)

            result["Predicted_Freight"] = [
                max(0.0, float(value))
                for value in predictions
            ]

            return result

        except Exception as e:
            logger.exception(
                "Batch freight prediction failed"
            )
            raise CustomException(
                "Batch freight prediction failed"
            ) from e

    # ---------------- HYBRID ANOMALY DETECTION ----------------

    def _load_anomaly_resources(self):
        """Load the trained anomaly model and fixed thresholds."""

        if self.anomaly_model is None:
            self.anomaly_model = self._load_model(
                ANOMALY_MODEL_PATH
            )

        if self.thresholds is None:
            self.thresholds = self._load_model(
                THRESHOLD_PATH
            )

            required_thresholds = {
                "dollar_diff_q95",
                "receiving_delay_q95",
            }

            if not isinstance(self.thresholds, dict):
                raise ValueError(
                    "Threshold file must contain a dictionary."
                )

            missing = required_thresholds - set(
                self.thresholds.keys()
            )

            if missing:
                raise ValueError(
                    f"Missing thresholds: {sorted(missing)}"
                )
    
    def detect_anomaly_batch(self, df):
            """Flag invoices only when IF and business rules agree."""
            try:
                if df.empty:
                    raise ValueError("Input data is empty.")

                missing = [
                    col for col in ANOMALY_FEATURES
                    if col not in df.columns
                ]
                if missing:
                    raise ValueError(
                        f"Missing anomaly features: {missing}"
                    )

                result = df.copy()
                X = result[ANOMALY_FEATURES].copy()

                for col in ANOMALY_FEATURES:
                    X[col] = pd.to_numeric(
                        X[col], errors="coerce"
                    )

                X = X.replace([np.inf, -np.inf], np.nan)

                if X.isna().all(axis=1).any():
                    raise ValueError(
                        "An invoice cannot have all seven features missing."
                    )

                self._load_anomaly_resources()

                # 1. Isolation Forest detection
                predictions = self.anomaly_model.predict(X)

                result["IF_Anomaly"] = predictions == -1
                result["IF_Decision_Score"] = (
                    self.anomaly_model.decision_function(X)
                )

                # 2. Business-rule detection
                dollar_diff = (
                    X["invoice_dollars"]
                    - X["total_item_dollars"]
                ).abs()

                result["Dollar_Diff"] = dollar_diff

                result["Rule_Amount_Mismatch"] = (
                    dollar_diff > 10
                ).fillna(False)

                result["Rule_Delay"] = (
                    X["avg_receiving_delay"] > 10
                ).fillna(False)

                result["Rule_Anomaly"] = (
                    result["Rule_Amount_Mismatch"]
                    | result["Rule_Delay"]
                )

                # 3. Keep ONLY anomalies detected by both methods
                result["Consensus_Anomaly"] = (
                    result["IF_Anomaly"]
                    & result["Rule_Anomaly"]
                )

                # 4. Statistical signals for additional explanation
                result["Statistical_Amount_Anomaly"] = (
                    dollar_diff
                    > self.thresholds["dollar_diff_q95"]
                ).fillna(False)

                result["Statistical_Delay_Anomaly"] = (
                    X["avg_receiving_delay"]
                    > self.thresholds["receiving_delay_q95"]
                ).fillna(False)

                # 5. Calculate score only for consensus anomalies
                raw_score = (
                    result["Rule_Amount_Mismatch"].astype(int) * 40
                    + result["Rule_Delay"].astype(int) * 30
                    + result["Statistical_Amount_Anomaly"].astype(int) * 15
                    + result["Statistical_Delay_Anomaly"].astype(int) * 10
                    + result["IF_Anomaly"].astype(int) * 15
                )

                result["Risk_Score"] = np.where(
                    result["Consensus_Anomaly"],
                    np.minimum(raw_score, 100),
                    0
                )

                result["Risk_Level"] = np.select(
                    [
                        result["Risk_Score"] >= 60,
                        result["Risk_Score"] >= 30,
                    ],
                    ["High", "Medium"],
                    default="Low",
                )

                # Final review decision requires agreement
                result["Review_Required"] = (
                    result["Consensus_Anomaly"]
                )

                result["Anomaly_Status"] = np.where(
                    result["Consensus_Anomaly"],
                    "Review Required",
                    "Not Flagged",
                )

                def explain(row):
                    if not row["Consensus_Anomaly"]:
                        return "Not flagged: both methods did not agree"

                    reasons = ["Isolation Forest and business rules agree"]

                    if row["Rule_Amount_Mismatch"]:
                        reasons.append(
                            "Invoice amount mismatch exceeds 10"
                        )

                    if row["Rule_Delay"]:
                        reasons.append(
                            "Receiving delay exceeds 10 days"
                        )

                    if row["Statistical_Amount_Anomaly"]:
                        reasons.append(
                            "Amount discrepancy exceeds historical threshold"
                        )

                    if row["Statistical_Delay_Anomaly"]:
                        reasons.append(
                            "Receiving delay exceeds historical threshold"
                        )

                    return "; ".join(reasons)

                result["Anomaly_Reason"] = result.apply(
                    explain, axis=1
                )

                logger.info(
                    "Consensus anomalies: %s/%s",
                    int(result["Consensus_Anomaly"].sum()),
                    len(result),
                )

                return result

            except Exception as e:
                logger.exception(
                    "Hybrid anomaly detection failed"
                )
                raise CustomException(
                    "Hybrid anomaly detection failed"
                ) from e
