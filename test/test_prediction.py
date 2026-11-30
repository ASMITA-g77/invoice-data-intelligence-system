from src.pipelines.prediction_pipeline import InvoicePredictionPipeline

def test_freight_prediction():
    pipeline = InvoicePredictionPipeline()

    result = pipeline.predict_freight(dollars=5000)

    assert result is not None