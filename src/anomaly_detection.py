from sklearn.ensemble import IsolationForest
import pandas as pd

def detect_anomalies(df):

    feature_columns = [
        col for col in df.columns
        if 'sensor' in col
    ]

    X = df[feature_columns]

    model = IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=42
    )

    df['anomaly'] = model.fit_predict(X)

    return df