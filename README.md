# 🏦 AI Loan Default & Credit Risk Scoring Engine

A modular, banking-grade **Credit Risk & Automated Underwriting** platform built with **Python**, **Scikit-Learn**, **Pandas**, **NumPy**, **Matplotlib**, and **Streamlit**. The engine estimates borrower **Probability of Default (PD%)** using a calibrated **Logistic Regression Scorecard**, translates risk into a **300–900 CIBIL-style Credit Score**, computes **risk-based interest rates**, and highlights explainable underwriting factors.

---

## ✨ Key Capabilities
- **Calibrated Credit Risk Scorecard (`src/credit_model.py`):** Uses a `StandardScaler` + balanced `LogisticRegression` pipeline validated via stratified holdout **ROC-AUC** and **F1-Score**.
- **Automated Underwriting & Pricing (`src/underwriting_engine.py`):** Maps predicted PD% into Prime/Near-Prime/Sub-Prime credit bands (`300–900`), recommends interest rates (`9.5%–18.5% p.a.`), calculates Debt-to-Income (DTI) ratio, and explains approval/decline drivers.
- **Portfolio Risk Analytics:** Visualizes Credit Utilization vs. DTI default clusters and delinquency-based default rate curves.

---

## 📂 Project Architecture

```text
loan-default-credit-scoring-engine/
├── data/
│   ├── __init__.py               # Data package initializer
│   └── borrower_generator.py     # Retail banking loan applicant dataset simulator
├── src/
│   ├── __init__.py               # Core ML & underwriting package initializer
│   ├── credit_model.py           # Balanced Logistic Regression PD scorecard
│   └── underwriting_engine.py    # 300-900 score calibration, pricing & decision rules
├── tests/
│   └── test_credit.py            # Automated pytest unit tests
├── app.py                        # Interactive Banking Credit Risk & Underwriting Studio
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation