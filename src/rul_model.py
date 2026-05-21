from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib

def train_rul_model(
    X_train,
    y_train,
    X_test,
    y_test
):

    model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\nModel Evaluation\n")

    print(f"MAE : {mae:.2f}")
    print(f"MSE : {mse:.2f}")
    print(f"R2  : {r2:.2f}")

    joblib.dump(
        model,
        "models/xgboost_rul_model.pkl"
    )

    print(
        "\nModel Saved Successfully\n"
    )

    return model