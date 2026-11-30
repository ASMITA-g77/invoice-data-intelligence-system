
from src.logger import get_logger
from src.exception import CustomException
from src.components.anomaly_model_trainer import (
    train_anomaly_model,
)

logger = get_logger(__name__)


def run_pipeline():
    """Train the anomaly model and save hybrid thresholds."""
    try:
        logger.info("Running hybrid anomaly training pipeline")

        train_anomaly_model()

        logger.info(
            "Hybrid anomaly training pipeline completed"
        )

    except Exception as e:
        logger.exception(
            "Hybrid anomaly training pipeline failed"
        )
        raise CustomException(
            "Hybrid anomaly training pipeline failed"
        ) from e


if __name__ == "__main__":
    run_pipeline()
