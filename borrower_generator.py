import numpy as np
import pandas as pd


def generate_borrower_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generates realistic retail banking loan applicants with default labels."""
    rng = np.random.default_rng(seed)

    annual_income = rng.normal(950000, 380000, size=n_samples).clip(220000, 3500000)
    loan_amount = rng.normal(420000, 220000, size=n_samples).clip(50000, 1800000)
    tenure_months = rng.choice([12, 24, 36, 48, 60], size=n_samples, p=[0.1, 0.2, 0.35, 0.2, 0.15])
    credit_utilization = rng.uniform(0.05, 0.98, size=n_samples)
    existing_emis = rng.uniform(0, 38000, size=n_samples)
    employment_years = rng.uniform(0.2, 18.0, size=n_samples)
    late_payments_2yr = rng.poisson(0.7, size=n_samples).clip(0, 8)
    open_credit_lines = rng.integers(1, 12, size=n_samples)

    monthly_income = annual_income / 12.0
    est_emi = (loan_amount / tenure_months) * 1.12
    dti_ratio = ((existing_emis + est_emi) / monthly_income).clip(0.05, 1.5)
    lti_ratio = loan_amount / annual_income

    # Underlying log-odds risk model for realistic default behavior
    risk_score = (
        2.8 * dti_ratio
        + 2.2 * credit_utilization
        + 0.75 * late_payments_2yr
        + 0.9 * lti_ratio
        - 0.11 * employment_years
        - 3.4
        + rng.normal(0, 0.45, size=n_samples)
    )
    default_prob = 1 / (1 + np.exp(-risk_score))
    default = (default_prob > 0.5).astype(int)

    return pd.DataFrame({
        "AnnualIncome": np.round(annual_income, 0).astype(int),
        "LoanAmount": np.round(loan_amount, 0).astype(int),
        "TenureMonths": tenure_months,
        "CreditUtilization": np.round(credit_utilization, 3),
        "ExistingEMIs": np.round(existing_emis, 0).astype(int),
        "EmploymentYears": np.round(employment_years, 1),
        "LatePayments2Yr": late_payments_2yr,
        "OpenCreditLines": open_credit_lines,
        "DTI_Ratio": np.round(dti_ratio, 3),
        "LTI_Ratio": np.round(lti_ratio, 3),
        "Default": default
    })
