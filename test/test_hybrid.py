import pandas as pd
from src.components.data_transformation import prepare_anomaly_data
from src.pipelines.prediction_pipeline import InvoicePredictionPipeline

def test_consensus_logic():
    df = pd.DataFrame({
        "IF_Anomaly": [False, False, True, True],
        "Rule_Anomaly": [False, True, False, True]
    })

    expected = [False, False, False, True]

    actual = (
        df["IF_Anomaly"] & df["Rule_Anomaly"]
    ).tolist()

    assert actual == expected


def test_hybrid_pipeline():
    df = prepare_anomaly_data()
    pipeline = InvoicePredictionPipeline()
    result = pipeline.detect_anomaly_batch(df)

    expected = result["IF_Anomaly"] & result["Rule_Anomaly"]

    assert (result["Consensus_Anomaly"] == expected).all()
    assert (result["Review_Required"] == expected).all()