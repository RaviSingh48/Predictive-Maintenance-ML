from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_data
from src.preprocessing import add_rul
from src.feature_engineering import create_features
from src.anomaly_detection import detect_anomalies
from src.rul_model import train_rul_model

df = load_data(
    "data/raw/train_FD001.txt"
)

print("\nDataset Loaded Successfully\n")

df = add_rul(df)

print("\nRUL Added Successfully\n")

df = create_features(df)

print("\nFeature Engineering Completed\n")

df = detect_anomalies(df)

print("\nAnomaly Detection Completed\n")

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

print("\nTraining XGBoost RUL Model...\n")

model = train_rul_model(
    X_train,
    y_train,
    X_test,
    y_test
)