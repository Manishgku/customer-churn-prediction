import os
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")

MODEL_PATH = "model/churn_model.pkl"
METRICS_PATH = "model/metrics.json"

if not os.path.exists(MODEL_PATH):
    st.error("Model file nahi mili! Pehle `python train.py` run karein.")
    st.stop()

model = joblib.load(MODEL_PATH)
with open(METRICS_PATH, "r") as f:
    metrics = json.load(f)


def get_retention_tips(row, prob):
    tips = []
    if prob < 0.4:
        return ["Customer stable hai. Standard loyalty rewards continue rakhein."]
    if row["contract"] == "Month-to-month":
        tips.append("1-year ya 2-year contract par switch karne ke liye 15–20% discount offer karein.")
    if row["tech_support"] == "No":
        tips.append("3 mahine ka free Tech Support add-on offer karein.")
    if row["support_calls"] >= 3:
        tips.append("Priority Support callback schedule karein—baar-baar call aana dissatisfaction ka signal hai.")
    if row["monthly_charges"] >= 85:
        tips.append("Custom budget bundle ya value-pack suggest karein.")
    if row["payment_method"] == "Electronic check":
        tips.append("Auto-pay (Card/Bank transfer) par chhota cashback dekar retention badhayein.")
    if not tips:
        tips.append("Personalized retention call aur loyalty discount offer karein.")
    return tips


# Sidebar
st.sidebar.title("Churn Analytics")
page = st.sidebar.radio(
    "Navigation",
    ["Single Customer Prediction", "Bulk CSV Prediction", "Model Insights"]
)
st.sidebar.divider()
st.sidebar.caption(f"Active Model: **{metrics['best_model']}**")
st.sidebar.caption(f"Training Samples: **{metrics['dataset_size']:,}**")
st.sidebar.caption(f"Overall Churn Rate: **{metrics['churn_rate']:.1%}**")

# ---------------- PAGE 1: SINGLE PREDICTION ----------------
if page == "Single Customer Prediction":
    st.title("Customer Churn Prediction")
    st.write("Customer details enter karein aur real-time churn risk ke saath actionable retention steps dekhein.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Customer Profile")
        tenure = st.slider("Tenure (Months)", 1, 72, 12)
        monthly_charges = st.number_input("Monthly Charges ($)", 15.0, 150.0, 75.0, step=1.0)
        total_charges = st.number_input("Total Charges ($)", 15.0, 12000.0, float(tenure * monthly_charges))
        support_calls = st.slider("Support Calls (Last 6 Months)", 0, 15, 2)

    with col2:
        st.subheader("Service & Billing")
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes"])
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
        )

    if st.button("Analyze Churn Risk", type="primary"):
        row = {
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract": contract,
            "internet_service": internet_service,
            "tech_support": tech_support,
            "payment_method": payment_method,
            "support_calls": support_calls
        }
        input_df = pd.DataFrame([row])
        prob = model.predict_proba(input_df)[0][1]

        st.divider()
        r1, r2 = st.columns([1, 2])
        with r1:
            st.metric("Churn Probability", f"{prob:.1%}")
            if prob >= 0.7:
                st.error("High Risk — Immediate Action Needed")
            elif prob >= 0.4:
                st.warning("Medium Risk — Monitor Closely")
            else:
                st.success("Low Risk — Likely to Stay")

        with r2:
            st.subheader("Recommended Retention Actions")
            for tip in get_retention_tips(row, prob):
                st.write(f"- {tip}")

# ---------------- PAGE 2: BULK CSV PREDICTION ----------------
elif page == "Bulk CSV Prediction":
    st.title("Bulk Customer Churn Scoring")
    st.write("Apne CRM se export ki gayi CSV file upload karein aur saare high-risk customers ki list turant download karein.")

    sample_df = pd.DataFrame([
        {"customer_id": "C1001", "tenure": 5, "monthly_charges": 92.5, "total_charges": 462.5, "contract": "Month-to-month", "internet_service": "Fiber optic", "tech_support": "No", "payment_method": "Electronic check", "support_calls": 4},
        {"customer_id": "C1002", "tenure": 48, "monthly_charges": 55.0, "total_charges": 2640.0, "contract": "Two year", "internet_service": "DSL", "tech_support": "Yes", "payment_method": "Credit card", "support_calls": 0},
        {"customer_id": "C1003", "tenure": 14, "monthly_charges": 78.0, "total_charges": 1092.0, "contract": "Month-to-month", "internet_service": "Fiber optic", "tech_support": "No", "payment_method": "Bank transfer", "support_calls": 2},
    ])

    st.download_button(
        label="Download Sample CSV Template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="sample_customers.csv",
        mime="text/csv"
    )

    uploaded = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        required_cols = ["tenure", "monthly_charges", "total_charges", "contract", "internet_service", "tech_support", "payment_method", "support_calls"]
        missing = [c for c in required_cols if c not in df.columns]

        if missing:
            st.error(f"CSV me ye columns missing hain: {', '.join(missing)}")
        else:
            probs = model.predict_proba(df[required_cols])[:, 1]
            df["churn_probability"] = (probs * 100).round(1)
            df["risk_level"] = pd.cut(probs, bins=[-0.01, 0.4, 0.7, 1.0], labels=["Low", "Medium", "High"])

            high_risk_count = int((df["risk_level"] == "High").sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Customers", len(df))
            c2.metric("High-Risk Customers", high_risk_count)
            c3.metric("Avg Churn Risk", f"{df['churn_probability'].mean():.1f}%")

            st.subheader("Scored Customers (Sorted by Risk)")
            st.dataframe(df.sort_values(by="churn_probability", ascending=False), use_container_width=True)

            st.download_button(
                label="Download Full Scored Report (CSV)",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="churn_predictions_report.csv",
                mime="text/csv"
            )

# ---------------- PAGE 3: MODEL INSIGHTS ----------------
else:
    st.title("Model Performance & Insights")
    st.write("Training ke dauran compare kiye gaye models ke evaluation results.")

    comp_df = pd.DataFrame(metrics["comparison"])
    st.dataframe(comp_df, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        if os.path.exists("model/confusion_matrix.png"):
            st.image("model/confusion_matrix.png", caption="Confusion Matrix (Best Model)")
    with c2:
        if os.path.exists("model/feature_importance.png"):
            st.image("model/feature_importance.png", caption="Top 10 Key Factors Driving Churn")