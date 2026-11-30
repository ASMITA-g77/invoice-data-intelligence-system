from src.pipelines.prediction_pipeline import InvoicePredictionPipeline
from src.components.data_transformation import prepare_anomaly_data
import os

invoice_df = prepare_anomaly_data()
pipeline = InvoicePredictionPipeline()

result = pipeline.detect_anomaly_batch(invoice_df)

flagged_invoices = result[
    result["Consensus_Anomaly"]
].copy()

# Export all available columns for flagged invoices
flagged_invoices.to_csv(
    "artifacts/consensus_flagged_invoices.csv",
    index=False
)

print("Flagged invoices:", len(flagged_invoices))
print("Exported columns:", flagged_invoices.columns.tolist())