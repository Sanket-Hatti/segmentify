import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Segmentify", page_icon="📊", layout="wide")

# Load models
segmentation_model = joblib.load('models/segmentation_model.pkl')
segmentation_scaler = joblib.load('models/segmentation_scaler.pkl')
spam_model = joblib.load('models/spam_model.pkl')
spam_vectorizer = joblib.load('models/spam_vectorizer.pkl')

st.title("📊 Segmentify")
st.caption("Customer Segmentation & Spam Classification Suite")

tab1, tab2 = st.tabs(["🎯 Customer Segmentation", "📧 Spam Detector"])

# ---------------- TAB 1: Customer Segmentation ----------------
with tab1:
    st.header("Customer Segmentation")
    st.write("Enter customer details to predict which segment they belong to.")

    col1, col2 = st.columns(2)
    with col1:
        income = st.slider("Annual Income (k$)", 0, 150, 50)
    with col2:
        spending = st.slider("Spending Score (1-100)", 0, 100, 50)

    if st.button("Predict Segment", key="seg_btn"):
        input_data = [[income, spending]]
        scaled_input = segmentation_scaler.transform(input_data)
        cluster = segmentation_model.predict(scaled_input)[0]

        cluster_names = {
            0: "Average Customers",
            1: "High Income, Low Spenders",
            2: "Low Income, Low Spenders",
            3: "High Income, High Spenders (Target!)",
            4: "Low Income, High Spenders"
        }

        st.success(f"**Predicted Cluster:** {cluster}")
        st.info(f"**Segment Type:** {cluster_names.get(cluster, 'Unknown')}")

# ---------------- TAB 2: Spam Detector ----------------
with tab2:
    st.header("Spam Message Detector")
    st.write("Enter a message to check if it's spam or not.")

    message = st.text_area("Message", placeholder="Type or paste a message here...")

    if st.button("Check Message", key="spam_btn"):
        if message.strip() == "":
            st.warning("Please enter a message first.")
        else:
            vectorized = spam_vectorizer.transform([message])
            prediction = spam_model.predict(vectorized)[0]
            probability = spam_model.predict_proba(vectorized)[0]

            if prediction == 1:
                st.error(f"🚨 **SPAM** detected! (Confidence: {probability[1]*100:.1f}%)")
            else:
                st.success(f"✅ **NOT SPAM** (Confidence: {probability[0]*100:.1f}%)")

st.divider()
st.caption("Built with Python, Scikit-learn & Streamlit | by Sanket Hatti")