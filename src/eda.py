import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv(
    "data/Attrition.csv"
)

print(df.head())

plt.figure(figsize=(6,4))

sns.countplot(
    x="Attrition",
    data=df
)

plt.title(
    "Attrition Distribution"
)

plt.show()

plt.figure(figsize=(6,4))

sns.histplot(
    df["MonthlyIncome"],
    kde=True
)

plt.title(
    "Monthly Income Distribution"
)

plt.show()

plt.figure(figsize=(6,4))

sns.scatterplot(
    x="Age",
    y="MonthlyIncome",
    hue="Attrition",
    data=df
)

plt.title(
    "Age vs Monthly Income"
)

plt.show()

plt.figure(figsize=(10,6))

sns.heatmap(
    df.select_dtypes(
        include="number"
    ).corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title(
    "Correlation Heatmap"
)

plt.show()