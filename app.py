import joblib
import pandas as pd
import streamlit as st
from features import add_features

st.set_page_config(page_title="Loan Risk Checker")
model = st.cache_resource(joblib.load)("model.joblib")
st.title("Loan Risk Checker")
st.write("Enter an applicant's details to estimate their risk of default. "
         "This is a class project, not a real lending decision.")

with st.form("applicant"):
    a, b = st.columns(2)
    row = {
        "Age": a.number_input("Age", 18, 69, 30),
        "Income": a.number_input("Yearly income", 15000, 150000, 60000),
        "LoanAmount": a.number_input("Loan amount", 5000, 250000, 50000),
        "CreditScore": a.number_input("Credit score", 300, 849, 600),
        "MonthsEmployed": a.number_input("Months employed", 0, 119, 24),
        "NumCreditLines": a.number_input("Number of credit lines", 1, 4, 2),
        "InterestRate": a.number_input("Interest rate (%)", 2.0, 25.0, 12.0),
        "LoanTerm": a.selectbox("Loan term (months)", [12, 24, 36, 48, 60]),
        "DTIRatio": b.slider("Debt-to-income ratio", 0.1, 0.9, 0.4),
        "Education": b.selectbox("Education", ["High School", "Bachelor's", "Master's", "PhD"]),
        "EmploymentType": b.selectbox("Employment", ["Full-time", "Part-time", "Self-employed", "Unemployed"]),
        "MaritalStatus": b.selectbox("Marital status", ["Single", "Married", "Divorced"]),
        "HasMortgage": b.selectbox("Has a mortgage?", ["No", "Yes"]),
        "HasDependents": b.selectbox("Has dependents?", ["No", "Yes"]),
        "LoanPurpose": b.selectbox("Loan purpose", ["Auto", "Business", "Education", "Home", "Other"]),
        "HasCoSigner": b.selectbox("Has a co-signer?", ["No", "Yes"]),
    }
    go = st.form_submit_button("Check risk")

if go:
    p = model.predict_proba(add_features(pd.DataFrame([row])))[0, 1]
    if p >= 0.5:
        st.error(f"Higher risk of default (risk score {p:.0%})")
    else:
        st.success(f"Lower risk of default (risk score {p:.0%})")
    st.caption("The score ranks risk. Because the classes were reweighted, it is not a true probability.")
