from src.components.data_transformation import prepare_anomaly_data
from src.pipelines.prediction_pipeline import InvoicePredictionPipeline

def test_anomaly_detection():
    df = prepare_anomaly_data()
    assert not df.empty

    pipeline = InvoicePredictionPipeline()
    result = pipeline.detect_anomaly_batch(df)

    assert not result.empty
    assert "Consensus_Anomaly" in result.columns
    assert "Review_Required" in result.columns