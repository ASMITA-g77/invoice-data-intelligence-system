
import os
import pandas as pd

from src.components.data_transformation import prepare_anomaly_data
from src.pipelines.prediction_pipeline import InvoicePredictionPipeline

# 1. Load the existing feature dataset
df = prepare_anomaly_data()

print("Total invoices:", len(df))

# 2. Run the existing hybrid prediction pipeline
pipeline = InvoicePredictionPipeline()
result = pipeline.detect_anomaly_batch(df)

# 3. Compare detection methods
print("\n========== HYBRID DETECTION RESULTS ==========")

print("Total invoices processed:", len(result))
print("Isolation Forest flags:", int(result["IF_Anomaly"].sum()))
print("Business-rule flags:", int(result["Rule_Anomaly"].sum()))
print("Consensus flags:", int(result["Consensus_Anomaly"].sum()))
print("Invoices requiring review:", int(result["Review_Required"].sum()))

# 4. Check that the consensus rule is working
expected_consensus = (
    result["IF_Anomaly"] & result["Rule_Anomaly"]
)

assert (
    result["Consensus_Anomaly"] == expected_consensus
).all(), "Consensus logic validation failed!"

assert (
    result["Review_Required"] == result["Consensus_Anomaly"]
).all(), "Review decision validation failed!"

print("\nConsensus logic validation: PASSED")

# 5. Inspect the flagged invoices
flagged = result[result["Review_Required"]].copy()

columns_to_show = [
    col for col in [
        "PONumber",
        "VendorName",
        "invoice_dollars",
        "total_item_dollars",
        "Dollar_Diff",
        "avg_receiving_delay",
        "IF_Anomaly",
        "Rule_Anomaly",
        "Risk_Score",
        "Risk_Level",
        "Anomaly_Reason",
    ]
    if col in flagged.columns
]

print("\nFlagged invoice sample:")
print(flagged[columns_to_show].head(10).to_string(index=False))

# 6. Save the review queue
os.makedirs("artifacts", exist_ok=True)

output_path = os.path.join(
    "artifacts",
    "consensus_flagged_invoices.csv",
)

flagged.to_csv(output_path, index=False)

print(f"\nFlagged invoices saved to: {output_path}")

flagged = result[result["Consensus_Anomaly"]].copy()

print("=== REVIEW QUEUE BREAKDOWN ===")

print("\nRule reasons:")
print(
    flagged[
        ["Rule_Amount_Mismatch", "Rule_Delay"]
    ].value_counts(dropna=False)
)

print("\nRisk-level distribution:")
print(flagged["Risk_Level"].value_counts())

print("\nAnomaly reasons:")
print(flagged["Anomaly_Reason"].value_counts())

print("\nStatistical signals:")
print(
    flagged[
        [
            "Statistical_Amount_Anomaly",
            "Statistical_Delay_Anomaly",
        ]
    ].sum()
)