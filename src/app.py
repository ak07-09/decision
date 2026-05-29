import pandas as pd
import streamlit as st
import joblib

import matplotlib.pyplot as plt
import seaborn as sns

classifier=joblib.load(
    "models/dt_classifier.pkl"
)

classifier_scaler=joblib.load(
    "models/classifier_scaler.pkl"
)

encoder=joblib.load(
    "models/label_encoder.pkl"
)

regressor=joblib.load(
    "models/dt_regressor.pkl"
)

regressor_scaler=joblib.load(
    "models/regressor_scaler.pkl"
)

df=pd.read_csv(
    "data/Attrition.csv"
)

st.set_page_config(
    page_title="Decision Tree Project",
    layout="wide"
)

st.title(
    "Decision Tree Classification & Regression"
)

option=st.sidebar.selectbox(
    "Choose Model",
    [
        "Classification",
        "Regression"
    ]
)

# ==================================
# CLASSIFICATION
# ==================================

if option=="Classification":

    st.header(
        "Employee Attrition Prediction"
    )

    age=st.slider(
        "Age",
        18,
        60,
        30
    )

    monthly_income=st.slider(
        "Monthly Income",
        1000,
        20000,
        5000
    )

    years=st.slider(
        "Years At Company",
        0,
        40,
        5
    )

    sample=pd.DataFrame({
        "Age":[age],
        "BusinessTravel":["Travel_Rarely"],
        "DailyRate":[800],
        "Department":["Sales"],
        "DistanceFromHome":[5],
        "Education":[3],
        "EducationField":["Life Sciences"],
        "EnvironmentSatisfaction":[3],
        "Gender":["Male"],
        "HourlyRate":[70],
        "JobInvolvement":[3],
        "JobLevel":[2],
        "JobRole":["Sales Executive"],
        "JobSatisfaction":[3],
        "MaritalStatus":["Single"],
        "MonthlyIncome":[monthly_income],
        "MonthlyRate":[10000],
        "NumCompaniesWorked":[2],
        "OverTime":["No"],
        "PercentSalaryHike":[12],
        "PerformanceRating":[3],
        "RelationshipSatisfaction":[3],
        "StockOptionLevel":[1],
        "TotalWorkingYears":[10],
        "TrainingTimesLastYear":[2],
        "WorkLifeBalance":[3],
        "YearsAtCompany":[years],
        "YearsInCurrentRole":[4],
        "YearsSinceLastPromotion":[1],
        "YearsWithCurrManager":[4]
    })

    sample=pd.get_dummies(sample)

    train_cols=pd.get_dummies(
        df.drop("Attrition",axis=1)
    ).columns

    sample=sample.reindex(
        columns=train_cols,
        fill_value=0
    )

    sample=classifier_scaler.transform(sample)

    if st.button(
        "Predict Attrition"
    ):

        prediction=classifier.predict(sample)

        result=encoder.inverse_transform(
            prediction
        )[0]

        st.success(
            f"Predicted Attrition: {result}"
        )

    st.subheader(
        "Attrition Distribution"
    )

    fig,ax=plt.subplots()

    sns.countplot(
        x="Attrition",
        data=df,
        ax=ax
    )

    st.pyplot(fig)

# ==================================
# REGRESSION
# ==================================

else:

    st.header(
        "Monthly Income Prediction"
    )

    age=st.slider(
        "Age ",
        18,
        60,
        30
    )

    years=st.slider(
        "Years At Company ",
        0,
        40,
        5
    )

    overtime=st.selectbox(
        "OverTime",
        [
            "Yes",
            "No"
        ]
    )

    sample=pd.DataFrame({
        "Age":[age],
        "Attrition":["No"],
        "BusinessTravel":["Travel_Rarely"],
        "DailyRate":[800],
        "Department":["Sales"],
        "DistanceFromHome":[5],
        "Education":[3],
        "EducationField":["Life Sciences"],
        "EnvironmentSatisfaction":[3],
        "Gender":["Male"],
        "HourlyRate":[70],
        "JobInvolvement":[3],
        "JobLevel":[2],
        "JobRole":["Sales Executive"],
        "JobSatisfaction":[3],
        "MaritalStatus":["Single"],
        "MonthlyRate":[10000],
        "NumCompaniesWorked":[2],
        "OverTime":[overtime],
        "PercentSalaryHike":[12],
        "PerformanceRating":[3],
        "RelationshipSatisfaction":[3],
        "StockOptionLevel":[1],
        "TotalWorkingYears":[10],
        "TrainingTimesLastYear":[2],
        "WorkLifeBalance":[3],
        "YearsAtCompany":[years],
        "YearsInCurrentRole":[4],
        "YearsSinceLastPromotion":[1],
        "YearsWithCurrManager":[4]
    })

    sample=pd.get_dummies(sample)

    train_cols=pd.get_dummies(
        df.drop("MonthlyIncome",axis=1)
    ).columns

    sample=sample.reindex(
        columns=train_cols,
        fill_value=0
    )

    sample=regressor_scaler.transform(sample)

    if st.button(
        "Predict Monthly Income"
    ):

        prediction=regressor.predict(sample)[0]

        st.success(
            f"Predicted Income: {prediction:.2f}"
        )

    st.subheader(
        "Monthly Income Distribution"
    )

    fig,ax=plt.subplots()

    sns.histplot(
        df["MonthlyIncome"],
        kde=True,
        ax=ax
    )

    st.pyplot(fig)

    st.subheader(
        "Correlation Heatmap"
    )

    fig,ax=plt.subplots(
        figsize=(10,6)
    )

    sns.heatmap(
        df.select_dtypes(
            include="number"
        ).corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)