from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_data
from src.preprocessing import add_rul
from src.feature_engineering import create_features
from src.anomaly_detection import detect_anomalies
from src.rul_model import train_rul_model

import mlflow

DATA_PATH = "data/raw/train_FD001.txt"

print("\nLoading Dataset...\n")

df = load_data(DATA_PATH)

df = add_rul(df)

df = create_features(df)

df = detect_anomalies(df)

feature_columns = [
    col for col in df.columns
    if 'sensor' in col
]

X = df[feature_columns]

y = df['RUL']

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

with mlflow.start_run():

    print("\nTraining Model...\n")

    model = train_rul_model(
        X_train,
        y_train,
        X_test,
        y_test
    )

    mlflow.log_param(
        "model",
        "XGBoost"
    )

    mlflow.log_param(
        "n_estimators",
        200
    )

    mlflow.log_param(
        "learning_rate",
        0.05
    )

    print(
        "\nMLflow Tracking Completed\n"
    )