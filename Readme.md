# Decision Tree Employee Attrition Project

This project uses Decision Tree for:

- Classification
- Regression

using the Attrition dataset.

---

# Dataset

Dataset used:

Attrition.csv

---

# Features

## Classification

Predict employee attrition:

- Yes
- No

---

## Regression

Predict employee monthly income.

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

---

# Project Structure

```text
decision_tree/
│
├── data/
│   └── Attrition.csv
│
├── models/
│
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── train_classifier.py
│   ├── train_regressor.py
│   └── app.py
│
├── requirements.txt
└── README.md
```

---

# Install Requirements

```bash
pip install -r requirements.txt
```

---

# Run EDA

```bash
python src/eda.py
```

---

# Train Classification Model

```bash
python src/train_classifier.py
```

---

# Train Regression Model

```bash
python src/train_regressor.py
```

---

# Run Streamlit App

```bash
streamlit run src/app.py
```

---

# Outputs

- Employee Attrition Prediction
- Monthly Income Prediction
- Interactive Visualizations
- Correlation Heatmap
- Income Distribution

---

# Models Used

- DecisionTreeClassifier
- DecisionTreeRegressor

---

# Author

Aravind