import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    layout="wide"
)

st.title(
    "Predictive Failure Detection & RUL Prediction"
)

st.write(
    "Upload sensor telemetry CSV file for prediction."
)

model = joblib.load(
    "models/xgboost_rul_model.pkl"
)

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")

    st.dataframe(df.head())

    sensors = [
        'sensor_2',
        'sensor_3',
        'sensor_4'
    ]

    for sensor in sensors:

        df[f'{sensor}_rolling_mean'] = (
            df[sensor]
            .rolling(window=5)
            .mean()
        )

        df[f'{sensor}_rolling_std'] = (
            df[sensor]
            .rolling(window=5)
            .std()
        )

    df = df.bfill()

    feature_columns = [
        col for col in df.columns
        if 'sensor' in col
    ]

    X = df[feature_columns]

    try:

        predictions = model.predict(X)

        df['Predicted_RUL'] = predictions

        st.subheader("Prediction Results")

        st.dataframe(
            df[
                [
                    'Predicted_RUL'
                ]
            ].head(20)
        )

        st.success(
            "RUL Prediction Completed Successfully"
        )

    except Exception as e:

        st.error(
            f"Prediction Error: {e}"
        )