
import sys
from pathlib import Path

import joblib
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)


def train_freight_models(X_train, X_test, y_train, y_test):
    try:
        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree Regression": DecisionTreeRegressor(
                random_state=42
            ),
            "Random Forest Regression": RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        }

        results = []
        trained_models = {}

        for name, model in models.items():
            logger.info("Training %s", name)

            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            mae = mean_absolute_error(y_test, predictions)
            rmse = mean_squared_error(
                y_test, predictions
            ) ** 0.5
            r2 = r2_score(y_test, predictions)

            results.append({
                "model_name": name,
                "mae": mae,
                "rmse": rmse,
                "r2": r2
            })

            trained_models[name] = model

            print(f"\n{name}")
            print(f"MAE:  {mae:.4f}")
            print(f"RMSE: {rmse:.4f}")
            print(f"R2:   {r2:.4f}")

        # Select the model with the lowest MAE
        best_result = min(results, key=lambda item: item["mae"])
        best_model = trained_models[best_result["model_name"]]

        artifact_dir = Path("artifacts")
        artifact_dir.mkdir(parents=True, exist_ok=True)

        model_path = artifact_dir / "freight_model.pkl"
        joblib.dump(best_model, model_path)

        logger.info("Best freight model: %s", best_result["model_name"])
        logger.info("Saved model to %s", model_path)

        print(f"\nBest model: {best_result['model_name']}")
        print(f"Saved to: {model_path}")

        return best_model, best_result, results

    except Exception as e:
        logger.exception("Freight model training failed")
        raise CustomException(
            "Failed to train freight models", sys
        ) from e
