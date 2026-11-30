
import streamlit as st
import pandas as pd

from src.pipelines.prediction_pipeline import (
    InvoicePredictionPipeline,
    ANOMALY_FEATURES,
)

st.set_page_config(
    page_title="Invoice Intelligence System",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def get_pipeline():
    return InvoicePredictionPipeline()


pipeline = get_pipeline()

st.title("📊 Invoice Intelligence System")
st.write(
    "Predict freight costs and screen invoices for unusual patterns."
)

operation = st.sidebar.radio(
    "Choose Operation",
    ["Predict Freight", "Detect Invoice Anomalies"],
)

mode = st.sidebar.radio(
    "Choose Input Mode",
    ["Single Invoice", "Bulk CSV Upload"],
)


# ==================================================
# FREIGHT PREDICTION
# ==================================================

if operation == "Predict Freight":

    st.header("🚚 Freight Cost Prediction")

    if mode == "Single Invoice":

        with st.form("freight_form"):
            dollars = st.number_input(
                "Invoice Amount ($)",
                min_value=0.0,
                value=5000.0,
                step=100.0,
            )

            submitted = st.form_submit_button(
                "Predict Freight"
            )

        if submitted:
            try:
                result = pipeline.predict_freight(dollars)

                col1, col2 = st.columns(2)

                col1.metric(
                    "Invoice Amount",
                    f"${result['Dollars']:,.2f}",
                )

                col2.metric(
                    "Predicted Freight",
                    f"${result['Predicted_Freight']:,.2f}",
                )

            except Exception as e:
                st.error(str(e))

    else:

        st.write("Upload a CSV containing a `Dollars` column.")

        file = st.file_uploader(
            "Upload freight CSV",
            type=["csv"],
            key="freight_upload",
        )

        if file:
            try:
                df = pd.read_csv(file)
                st.dataframe(df.head(), use_container_width=True)

                if st.button("Predict All Freight Costs"):
                    result = pipeline.predict_freight_batch(df)

                    st.success(
                        f"Processed {len(result)} invoices."
                    )
                    st.dataframe(result, use_container_width=True)

                    st.download_button(
                        "Download Results",
                        result.to_csv(index=False).encode("utf-8"),
                        "freight_predictions.csv",
                        "text/csv",
                    )

            except Exception as e:
                st.error(str(e))


# ==================================================
# ANOMALY DETECTION
# ==================================================

else:

    st.header("🔍 Invoice Anomaly Detection")

    st.info(
        "Freight must be available for this seven-feature model. "
        "Review Required indicates an unusual pattern, not confirmed fraud."
    )

    if mode == "Single Invoice":

        with st.form("anomaly_form"):

            col1, col2 = st.columns(2)

            with col1:
                invoice_quantity = st.number_input(
                    "Invoice Quantity",
                    min_value=0.0,
                    value=100.0,
                )

                invoice_dollars = st.number_input(
                    "Invoice Amount ($)",
                    min_value=0.0,
                    value=5000.0,
                )

                freight = st.number_input(
                    "Freight Cost ($)",
                    min_value=0.0,
                    value=100.0,
                )

                days_to_go_invoice = st.number_input(
                    "Days from PO to Invoice",
                    value=3.0,
                )

            with col2:
                total_item_quantity = st.number_input(
                    "Total Purchase Item Quantity",
                    min_value=0.0,
                    value=100.0,
                )

                total_item_dollars = st.number_input(
                    "Total Purchase Item Amount ($)",
                    min_value=0.0,
                    value=5000.0,
                )

                avg_receiving_delay = st.number_input(
                    "Average Receiving Delay (Days)",
                    value=4.0,
                )

            submitted = st.form_submit_button(
                "Detect Anomaly"
            )

        if submitted:

            invoice = {
                "invoice_quantity": invoice_quantity,
                "invoice_dollars": invoice_dollars,
                "Freight": freight,
                "days_to_go_invoice": days_to_go_invoice,
                "total_item_quantity": total_item_quantity,
                "total_item_dollars": total_item_dollars,
                "avg_receiving_delay": avg_receiving_delay,
            }

            try:
                result = pipeline.detect_anomaly(invoice)

                if result["Anomaly_Status"] == "Review Required":
                    st.warning("⚠️ Review Required")
                else:
                    st.success("No Anomaly Detected")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Status",
                    result["Anomaly_Status"],
                )

                col2.metric(
                    "Anomaly Score",
                    f"{result['Anomaly_Score']:.4f}",
                )

                st.json(result)

            except Exception as e:
                st.error(str(e))

    else:

        st.write(
            "Upload a CSV containing these seven features:"
        )
        st.code(", ".join(ANOMALY_FEATURES))

        file = st.file_uploader(
            "Upload anomaly CSV",
            type=["csv"],
            key="anomaly_upload",
        )

        if file:
            try:
                df = pd.read_csv(file)
                st.dataframe(df.head(), use_container_width=True)

                missing = [
                    col for col in ANOMALY_FEATURES
                    if col not in df.columns
                ]

                if missing:
                    st.error(
                        f"Missing required columns: {missing}"
                    )

                elif st.button("Detect Anomalies"):
                    result = pipeline.detect_anomaly_batch(df)

                    flagged = int(
                        (result["Anomaly_Status"] == "Review Required").sum()
                    )

                    col1, col2 = st.columns(2)

                    col1.metric("Invoices Analyzed", len(result))
                    col2.metric("Flagged for Review", flagged)

                    st.dataframe(result, use_container_width=True)

                    st.download_button(
                        "Download Anomaly Results",
                        result.to_csv(index=False).encode("utf-8"),
                        "invoice_anomaly_results.csv",
                        "text/csv",
                    )

            except Exception as e:
                st.error(str(e))


st.divider()
st.caption("Invoice Intelligence System | ML-powered invoice screening")
