import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score

CREDIT_FEATURES = [
    "AnnualIncome", "LoanAmount", "TenureMonths", "CreditUtilization",
    "ExistingEMIs", "EmploymentYears", "LatePayments2Yr", "OpenCreditLines",
    "DTI_Ratio", "LTI_Ratio"
]


class CreditRiskModel:
    def __init__(self):
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
        ])
        self.roc_auc = 0.0
        self.f1 = 0.0

    def train(self, df: pd.DataFrame) -> None:
        X = df[CREDIT_FEATURES]
        y = df["Default"]

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        self.pipeline.fit(X_tr, y_tr)

        probs = self.pipeline.predict_proba(X_te)[:, 1]
        preds = (probs >= 0.5).astype(int)

        self.roc_auc = round(float(roc_auc_score(y_te, probs)) * 100, 1)
        self.f1 = round(float(f1_score(y_te, preds)) * 100, 1)

        # Refit on complete dataset for live inference
        self.pipeline.fit(X, y)

    def predict_pd(self, applicant_df: pd.DataFrame) -> float:
        """Returns Probability of Default (0–100%)."""
        return round(float(self.pipeline.predict_proba(applicant_df[CREDIT_FEATURES])[0, 1]) * 100, 2)
    