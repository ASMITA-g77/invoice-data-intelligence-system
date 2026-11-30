
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from src.logger import get_logger
from src.exception import CustomException
from src.components.data_transformation import prepare_anomaly_data

logger = get_logger(__name__)

MODEL_PATH = os.path.join("artifacts", "anomaly_model.pkl")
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


def train_anomaly_model():
    try:
        logger.info("Starting hybrid anomaly model training")

        # --------------------------------------------------
        # 1. Load data
        # --------------------------------------------------
        df = prepare_anomaly_data().copy()

        missing = [
            col for col in ANOMALY_FEATURES
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing anomaly features: {missing}"
            )

        # --------------------------------------------------
        # 2. Clean numeric data
        # --------------------------------------------------
        for col in ANOMALY_FEATURES:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        df = df.replace([np.inf, -np.inf], np.nan)

        # Remove rows where every feature is missing
        df = df.loc[
            ~df[ANOMALY_FEATURES].isna().all(axis=1)
        ].copy()

        if len(df) < 2:
            raise ValueError(
                "At least two usable rows are required."
            )

        # --------------------------------------------------
        # 3. Split BEFORE calculating thresholds
        # --------------------------------------------------
        train_df, test_df = train_test_split(
            df,
            test_size=0.20,
            random_state=42,
            shuffle=True,
        )

        logger.info(
            "Training rows: %s | Test rows: %s",
            len(train_df),
            len(test_df),
        )

        # --------------------------------------------------
        # 4. Calculate quantile thresholds on TRAIN data only
        # --------------------------------------------------
        train_dollar_diff = (
            train_df["invoice_dollars"]
            - train_df["total_item_dollars"]
        ).abs()

        valid_diffs = train_dollar_diff.dropna()
        valid_delays = (
            train_df["avg_receiving_delay"].dropna()
        )

        if valid_diffs.empty or valid_delays.empty:
            raise ValueError(
                "Insufficient training data to calculate "
                "quantile thresholds."
            )

        thresholds = {
            "dollar_diff_q95": float(
                valid_diffs.quantile(0.95)
            ),
            "receiving_delay_q95": float(
                valid_delays.quantile(0.95)
            ),
        }

        # --------------------------------------------------
        # 5. Prepare training features
        # --------------------------------------------------
        X_train = train_df[ANOMALY_FEATURES].copy()
        X_test = test_df[ANOMALY_FEATURES].copy()

        if X_train.empty:
            raise ValueError(
                "No valid training rows available."
            )

        # --------------------------------------------------
        # 6. Build and train the pipeline
        # --------------------------------------------------
        model = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=200,
                    contamination=0.05,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ])

        # Fit only on training data
        model.fit(X_train)

        # --------------------------------------------------
        # 7. Evaluate predictions without retraining
        # --------------------------------------------------
        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        train_anomalies = int(
            (train_predictions == -1).sum()
        )
        test_anomalies = int(
            (test_predictions == -1).sum()
        )

        # --------------------------------------------------
        # 8. Save model and training thresholds
        # --------------------------------------------------
        os.makedirs("artifacts", exist_ok=True)

        joblib.dump(model, MODEL_PATH)
        joblib.dump(thresholds, THRESHOLD_PATH)

        logger.info("Anomaly model saved: %s", MODEL_PATH)
        logger.info(
            "Training thresholds saved: %s",
            THRESHOLD_PATH,
        )

        # --------------------------------------------------
        # 9. Print training summary
        # --------------------------------------------------
        print("\n========== ANOMALY TRAINING SUMMARY ==========")
        print(f"Total usable rows: {len(df)}")
        print(f"Training rows: {len(X_train)}")
        print(f"Test rows: {len(X_test)}")
        print(
            f"Training IF anomalies: {train_anomalies} "
            f"({train_anomalies / len(X_train) * 100:.2f}%)"
        )
        print(
            f"Test IF anomalies: {test_anomalies} "
            f"({test_anomalies / len(X_test) * 100:.2f}%)"
        )
        print(f"Training-only thresholds: {thresholds}")
        print(f"Model saved: {MODEL_PATH}")
        print(f"Thresholds saved: {THRESHOLD_PATH}")
        print("==============================================\n")

        return model

    except Exception as e:
        logger.exception(
            "Hybrid anomaly training failed"
        )
        raise CustomException(
            "Hybrid anomaly model training failed"
        ) from e