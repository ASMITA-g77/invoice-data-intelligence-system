from src.pipelines.prediction_pipeline import InvoicePredictionPipeline

pipeline = InvoicePredictionPipeline()

result = pipeline.predict_freight(dollars=5000)

print(result)