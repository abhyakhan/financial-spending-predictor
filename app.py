
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Personal Finance Analytics",
    page_icon="💰",
    layout="wide"
)

@st.cache_resource
def load_model():
    path = Path(__file__).parent / "model_pipeline.joblib"
    return joblib.load(path)

bundle = load_model()

model = bundle["pipeline"]
features = bundle["features"]
metrics = bundle["metrics"]
categories = bundle["categories"]
defaults = bundle["defaults"]

st.title("💰 Personal Finance Analytics")

st.subheader("Monthly Expense Predictor")

st.write(
    "Enter financial and demographic information "
    "to estimate monthly expenses using Linear Regression."
)

st.caption(
    "CSI 2810 | Final Data Science Project | Abhya Khan"
)

# Model performance
st.divider()

m1, m2, m3 = st.columns(3)

m1.metric("R-squared", f"{metrics['r2']:.4f}")
m2.metric("Mean Absolute Error", f"${metrics['mae']:,.2f}")
m3.metric("RMSE", f"${metrics['rmse']:,.2f}")

st.divider()

st.header("Enter Your Financial Information")

with st.form("expense_prediction"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=int(defaults["age"])
        )

        income = st.number_input(
            "Monthly Income ($)",
            min_value=0.0,
            value=float(defaults["monthly_income_usd"]),
            step=100.0
        )

        savings = st.number_input(
            "Total Savings ($)",
            min_value=0.0,
            value=float(defaults["savings_usd"]),
            step=100.0
        )

        gender = st.selectbox(
            "Gender",
            categories["gender"]
        )

        education = st.selectbox(
            "Education Level",
            categories["education_level"]
        )

        employment = st.selectbox(
            "Employment Status",
            categories["employment_status"]
        )

    with col2:

        has_loan = st.selectbox(
            "Do you have a loan?",
            categories["has_loan"]
        )

        loan_amount = st.number_input(
            "Loan Amount ($)",
            min_value=0.0,
            value=0.0,
            step=1000.0
        )

        monthly_emi = st.number_input(
            "Monthly EMI ($)",
            min_value=0.0,
            value=0.0,
            step=100.0
        )

        debt_ratio = st.number_input(
            "Debt-to-Income Ratio (dataset units)",
            min_value=0.0,
            value=float(defaults["debt_to_income_ratio"]),
            step=0.01,
            format="%.4f"
        )

        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=850,
            value=int(defaults["credit_score"])
        )

    submitted = st.form_submit_button(
        "Predict Monthly Expenses",
        use_container_width=True
    )

if submitted:

    if has_loan == "No":
        loan_amount = 0.0
        monthly_emi = 0.0

    # Create one-row input DataFrame
    input_data = pd.DataFrame([{
        "age": age,
        "monthly_income_usd": income,
        "savings_usd": savings,
        "has_loan": has_loan,
        "loan_amount_usd": loan_amount,
        "monthly_emi_usd": monthly_emi,
        "debt_to_income_ratio": debt_ratio,
        "credit_score": credit_score,
        "gender": gender,
        "education_level": education,
        "employment_status": employment
    }])

    input_data = input_data[features]

    # Generate prediction
    prediction = float(model.predict(input_data)[0])

    remaining_income = income - prediction

    st.divider()
    st.header("Prediction Results")

    r1, r2 = st.columns(2)

    r1.metric(
        "Predicted Monthly Expenses",
        f"${prediction:,.2f}"
    )

    r2.metric(
        "Estimated Remaining Income",
        f"${remaining_income:,.2f}"
    )

    if income > 0:

        expense_ratio = (prediction / income) * 100

        st.metric(
            "Estimated Expense-to-Income Ratio",
            f"{expense_ratio:.1f}%"
        )

    if prediction < 0:

        st.warning(
            "The model produced an unrealistic negative "
            "prediction. Interpret this result cautiously."
        )

    elif remaining_income < 0:

        st.warning(
            "Estimated expenses exceed monthly income."
        )

    else:

        st.success(
            "Estimated expenses are within monthly income."
        )

    st.subheader("Income and Expense Comparison")

    chart_data = pd.DataFrame({
        "Amount ($)": [
            income,
            prediction,
            remaining_income
        ]
    }, index=[
        "Monthly Income",
        "Predicted Expenses",
        "Remaining Income"
    ])

    st.bar_chart(chart_data)

    with st.expander("View Model Input Data"):
        st.dataframe(input_data)

st.divider()

st.header("About This Project")

st.write(
    "This project analyzes relationships between income, "
    "expenses, savings and loans using a dataset containing "
    "32,424 financial observations."
)

st.write(
    "The original Linear Regression model was selected "
    "after comparison with a baseline model and an "
    "outlier-filtered Linear Regression model."
)

st.info(
    "Educational demonstration only. Predictions are "
    "estimates and should not be used as professional "
    "financial advice. The model has not been validated "
    "on real-world financial data."
)
