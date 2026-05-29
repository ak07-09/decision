import os
import joblib

from sklearn.tree import DecisionTreeClassifier

from data_preprocessing import (
    load_data,
    clean_data,
    prepare_classifier_data
)

df=load_data(
    "data/Attrition.csv"
)

df=clean_data(df)

(
    X_train,
    X_test,
    y_train,
    y_test,
    scaler,
    encoder
)=prepare_classifier_data(df)

model=DecisionTreeClassifier(
    random_state=42
)

model.fit(X_train,y_train)

os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    model,
    "models/dt_classifier.pkl"
)

joblib.dump(
    scaler,
    "models/classifier_scaler.pkl"
)

joblib.dump(
    encoder,
    "models/label_encoder.pkl"
)

print(
    "Train Accuracy:",
    model.score(X_train,y_train)
)

print(
    "Test Accuracy:",
    model.score(X_test,y_test)
)