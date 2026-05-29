import os
import joblib

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score

from data_preprocessing import (
    load_data,
    clean_data,
    prepare_regressor_data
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
    scaler
)=prepare_regressor_data(df)

model=DecisionTreeRegressor(
    random_state=42
)

model.fit(X_train,y_train)

y_pred=model.predict(X_test)

os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    model,
    "models/dt_regressor.pkl"
)

joblib.dump(
    scaler,
    "models/regressor_scaler.pkl"
)

print(
    "R2 Score:",
    r2_score(y_test,y_pred)
)