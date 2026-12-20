import pandas as pd


def evaluate_application(
    annual_income: float,
    loan_amount: float,
    tenure_months: int,
    credit_utilization: float,
    existing_emis: float,
    employment_years: float,
    late_payments_2yr: int,
    open_credit_lines: int,
    model
) -> dict:
    monthly_income = max(annual_income / 12.0, 1.0)
    est_emi = (loan_amount / tenure_months) * 1.12
    dti_ratio = round((existing_emis + est_emi) / monthly_income, 3)
    lti_ratio = round(loan_amount / max(annual_income, 1.0), 3)

    row = pd.DataFrame([{
        "AnnualIncome": annual_income,
        "LoanAmount": loan_amount,
        "TenureMonths": tenure_months,
        "CreditUtilization": credit_utilization,
        "ExistingEMIs": existing_emis,
        "EmploymentYears": employment_years,
        "LatePayments2Yr": late_payments_2yr,
        "OpenCreditLines": open_credit_lines,
        "DTI_Ratio": dti_ratio,
        "LTI_Ratio": lti_ratio
    }])

    pd_pct = model.predict_pd(row)
    # Map PD% linearly into 300-900 credit score scale
    credit_score = int(round(900 - (pd_pct / 100.0) * 600))
    credit_score = max(300, min(900, credit_score))

    if credit_score >= 760:
        band = "Prime (Low Risk)"
        decision = "✅ APPROVED — INSTANT OFFER"
        interest_rate = 9.5
    elif credit_score >= 650:
        band = "Near-Prime (Moderate Risk)"
        decision = "⚠️ CONDITIONAL APPROVAL (MANUAL REVIEW)"
        interest_rate = 13.2
    else:
        band = "Sub-Prime (High Risk)"
        decision = "🛑 DECLINED — HIGH DEFAULT RISK"
        interest_rate = 18.5

    factors = []
    if dti_ratio > 0.45:
        factors.append(f"High Debt-to-Income Ratio ({dti_ratio*100:.1f}% vs. recommended < 40%).")
    if credit_utilization > 0.65:
        factors.append(f"Elevated Credit Utilization ({credit_utilization*100:.0f}% of available limit).")
    if late_payments_2yr >= 2:
        factors.append(f"Multiple Late Payments ({late_payments_2yr} recorded in past 24 months).")
    if employment_years < 1.5:
        factors.append(f"Short Employment Tenure ({employment_years} years).")

    return {
        "pd_pct": pd_pct,
        "credit_score": credit_score,
        "risk_band": band,
        "decision": decision,
        "interest_rate_pct": interest_rate,
        "est_monthly_emi": round(est_emi, 0),
        "dti_pct": round(dti_ratio * 100, 1),
        "risk_factors": factors
    }
