
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    artifacts = joblib.load("credit_card_fraud_detection_model.pkl")
    return artifacts

artifacts = load_model()

model = artifacts["model"]
scaler = artifacts["scaler"]
threshold = float(artifacts["threshold"])
feature_columns = artifacts["feature_columns"]

# ---------------- PREDICTION FUNCTION ----------------

def predict_transaction(transaction):

    # Maintain the exact feature order used during training
    transaction = transaction[feature_columns].copy()

    # Scale Amount and Time using the saved scaler
    scaled_values = scaler.transform(
        transaction[["Amount", "Time"]]
    )

    transaction["Amount"] = scaled_values[:, 0]
    transaction["Time"] = scaled_values[:, 1]

    # Predict fraud probability
    probability = model.predict_proba(transaction)[:, 1][0]

    # Apply the saved validation-selected threshold
    prediction = int(probability >= threshold)

    return prediction, probability


# ---------------- APP HEADER ----------------

st.title("💳 Credit Card Fraud Detection System")

st.write(
    "An interactive machine learning application that identifies "
    "potentially fraudulent credit card transactions using XGBoost."
)

st.divider()

st.subheader("How it works")

st.write(
    "Enter transaction features manually or upload a dataset. "
    "The trained model analyses the transaction and estimates "
    "its probability of being fraudulent."
)

st.info(
    f"Model: {artifacts['model_name']} | "
    f"Fraud classification threshold: {threshold:.4f}"
)

# ---------------- INPUT OPTIONS ----------------

option = st.radio(
    "Choose prediction method:",
    ["Manual Transaction Entry", "Upload CSV Dataset"],
    horizontal=True
)

# ---------------- MANUAL ENTRY ----------------

if option == "Manual Transaction Entry":

    st.subheader("Enter Transaction Details")

    st.warning(
        "V1 to V28 are anonymised PCA features from the original "
        "dataset. They are technical model inputs, not ordinary "
        "cardholder information."
    )

    with st.form("transaction_form"):

        col1, col2 = st.columns(2)

        with col1:
            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=100.0,
                step=10.0
            )

        with col2:
            time = st.number_input(
                "Transaction Time",
                min_value=0.0,
                value=1000.0,
                step=1.0
            )

        st.markdown("### PCA Features")

        values = {}

        cols = st.columns(4)

        for i in range(1, 29):
            with cols[(i - 1) % 4]:
                values[f"V{i}"] = st.number_input(
                    f"V{i}",
                    value=0.0,
                    format="%.6f",
                    key=f"v{i}"
                )

        submitted = st.form_submit_button(
            "🔍 Predict Transaction",
            use_container_width=True
        )

    if submitted:

        input_data = {
            "Time": time,
            **values,
            "Amount": amount
        }

        transaction = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        prediction, probability = predict_transaction(transaction)

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Fraud Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        if prediction == 1:
            st.error(
                "⚠️ Potentially Fraudulent Transaction Detected"
            )
        else:
            st.success(
                "✅ Transaction Classified as Legitimate"
            )

        st.caption(
            "This is a model prediction, not a confirmed fraud finding."
        )

# ---------------- CSV UPLOAD ----------------

elif option == "Upload CSV Dataset":

    st.subheader("Upload Transaction Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file)

        missing_columns = [
            col for col in feature_columns
            if col not in data.columns
        ]

        if missing_columns:

            st.error(
                f"Missing required columns: {missing_columns}"
            )

        elif data.empty:

            st.error("The uploaded CSV contains no transactions.")

        else:

            st.success(
                f"Successfully loaded {len(data)} transactions."
            )

            st.dataframe(data.head())

            row_number = st.number_input(
                "Select transaction row (starting from 0)",
                min_value=0,
                max_value=len(data) - 1,
                value=0,
                step=1
            )

            if st.button("🔍 Analyse Transaction"):

                transaction = data.iloc[[int(row_number)]][
                    feature_columns
                ].copy()

                prediction, probability = predict_transaction(
                    transaction
                )

                st.divider()
                st.subheader("Prediction Result")

                st.metric(
                    "Fraud Probability",
                    f"{probability * 100:.2f}%"
                )

                st.progress(float(probability))

                if prediction == 1:
                    st.error(
                        "⚠️ Potentially Fraudulent Transaction Detected"
                    )
                else:
                    st.success(
                        "✅ Transaction Classified as Legitimate"
                    )

                st.caption(
                    "This is a model prediction, not a confirmed fraud finding."
                )

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Built using Python, Streamlit, Scikit-learn, SMOTE and XGBoost."
)
