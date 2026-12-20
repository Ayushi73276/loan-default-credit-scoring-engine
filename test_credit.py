import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.borrower_generator import generate_borrower_dataset
from src.credit_model import CreditRiskModel
from src.underwriting_engine import evaluate_application


def test_credit_scoring_pipeline():
    df = generate_borrower_dataset(n_samples=600, seed=42)
    model = CreditRiskModel()
    model.train(df)

    assert model.roc_auc > 80.0

    low_risk = evaluate_application(
        annual_income=1800000, loan_amount=300000, tenure_months=36,
        credit_utilization=0.18, existing_emis=5000, employment_years=8.0,
        late_payments_2yr=0, open_credit_lines=4, model=model
    )
    high_risk = evaluate_application(
        annual_income=360000, loan_amount=750000, tenure_months=24,
        credit_utilization=0.92, existing_emis=18000, employment_years=0.6,
        late_payments_2yr=4, open_credit_lines=8, model=model
    )

    assert low_risk["credit_score"] > high_risk["credit_score"]
    assert len(high_risk["risk_factors"]) >= 2
    