import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from data.borrower_generator import generate_borrower_dataset
from src.credit_model import CreditRiskModel
from src.underwriting_engine import evaluate_application

st.set_page_config(page_title="AI Loan Default & Credit Scoring Engine", page_icon="🏦", layout="wide")


@st.cache_resource
def load_credit_system():
    df = generate_borrower_dataset(n_samples=2000, seed=42)
    model = CreditRiskModel()
    model.train(df)
    return df, model


dataset_df, credit_model = load_credit_system()

st.title("🏦 AI Loan Default & Credit Risk Scoring Engine")
st.write("Automated **Banking Underwriting Scorecard** predicting **Probability of Default (PD%)**, calibrated **300–900 Credit Scores**, **Risk-Based Interest Rates**, and **Explainable Decision Factors**.")

# Top KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Scorecard ROC-AUC", f"{credit_model.roc_auc}%", "Logistic Scorecard")
k2.metric("Model F1-Score", f"{credit_model.f1}%", "Balanced Weights")
k3.metric("Portfolio Applicants", f"{len(dataset_df):,}", "Training Baseline")
k4.metric("Baseline Default Rate", f"{dataset_df['Default'].mean()*100:.1f}%", "Historical Rate")

st.divider()

tab1, tab2 = st.tabs(["💳 Live Loan Underwriting", "📊 Portfolio Risk Analytics"])

with tab1:
    c_in, c_out = st.columns([1.05, 1.15])

    with c_in:
        st.subheader("Applicant Financial Profile")
        preset = st.selectbox("Quick Applicant Scenario:", [
            "Prime Salaried Borrower",
            "Borderline Near-Prime Applicant",
            "High-Risk Sub-Prime Applicant"
        ])

        if preset == "High-Risk Sub-Prime Applicant":
            d_inc, d_loan, d_ten, d_util, d_emi, d_emp, d_late, d_lines = 420000, 700000, 24, 0.90, 16000, 0.8, 3, 7
        elif preset == "Borderline Near-Prime Applicant":
            d_inc, d_loan, d_ten, d_util, d_emi, d_emp, d_late, d_lines = 850000, 450000, 36, 0.58, 12000, 2.5, 1, 5
        else:
            d_inc, d_loan, d_ten, d_util, d_emi, d_emp, d_late, d_lines = 1600000, 350000, 36, 0.22, 6000, 7.5, 0, 4

        annual_income = st.number_input("Annual Income (INR)", 200000, 5000000, d_inc, 50000)
        loan_amount = st.number_input("Requested Loan Amount (INR)", 50000, 2500000, d_loan, 25000)
        tenure_months = st.selectbox("Loan Tenure (Months)", [12, 24, 36, 48, 60], index=[12, 24, 36, 48, 60].index(d_ten))
        credit_utilization = st.slider("Credit Card Utilization (%)", 5, 100, int(d_util * 100)) / 100.0
        existing_emis = st.number_input("Existing Monthly EMIs (INR)", 0, 100000, d_emi, 1000)
        employment_years = st.slider("Employment Tenure (Years)", 0.2, 20.0, d_emp, 0.2)
        late_payments = st.slider("Late Payments (Last 24 Months)", 0, 8, d_late)
        open_lines = st.slider("Open Credit Lines", 1, 12, d_lines)

    with c_out:
        st.subheader("Underwriting Decision & Scorecard")
        res = evaluate_application(
            annual_income, loan_amount, tenure_months, credit_utilization,
            existing_emis, employment_years, late_payments, open_lines, credit_model
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Credit Score", f"{res['credit_score']} / 900", res["risk_band"])
        m2.metric("Default Risk (PD)", f"{res['pd_pct']}%")
        m3.metric("Offered Interest Rate", f"{res['interest_rate_pct']}% p.a.")

        st.progress(int((res["credit_score"] - 300) / 600 * 100))

        if "APPROVED" in res["decision"]:
            st.success(f"**{res['decision']}**")
        elif "CONDITIONAL" in res["decision"]:
            st.warning(f"**{res['decision']}**")
        else:
            st.error(f"**{res['decision']}**")

        st.info(f"**Estimated Monthly EMI:** `INR {res['est_monthly_emi']:,.0f}` | **Total DTI Ratio:** `{res['dti_pct']}%`")

        st.markdown("**Key Underwriting Risk Factors:**")
        if res["risk_factors"]:
            for rf in res["risk_factors"]:
                st.write(f"- ⚠️ {rf}")
        else:
            st.write("- ✅ Strong repayment capacity, healthy utilization, and clean delinquency record.")

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Credit Utilization vs. DTI Ratio (Default Map)")
        fig1, ax1 = plt.subplots(figsize=(5.5, 3.6))
        good = dataset_df[dataset_df["Default"] == 0]
        bad = dataset_df[dataset_df["Default"] == 1]
        ax1.scatter(good["CreditUtilization"], good["DTI_Ratio"], alpha=0.3, s=12, label="Non-Default", color="#22c55e")
        ax1.scatter(bad["CreditUtilization"], bad["DTI_Ratio"], alpha=0.55, s=16, label="Default", color="#ef4444")
        ax1.set_xlabel("Credit Utilization")
        ax1.set_ylabel("DTI Ratio")
        ax1.legend()
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        st.pyplot(fig1)

    with c2:
        st.subheader("Default Rate by Past Late Payments")
        fig2, ax2 = plt.subplots(figsize=(5.5, 3.6))
        (dataset_df.groupby("LatePayments2Yr")["Default"].mean() * 100).plot(kind="bar", color="#f59e0b", ax=ax2)
        ax2.set_ylabel("Default Rate (%)")
        ax2.tick_params(axis="x", rotation=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        st.pyplot(fig2)
        