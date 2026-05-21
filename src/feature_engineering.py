import pandas as pd

def create_features(df):

    sensors = [
        'sensor_2',
        'sensor_3',
        'sensor_4'
    ]

    for sensor in sensors:

        df[f'{sensor}_rolling_mean'] = (
            df.groupby('unit_number')[sensor]
            .transform(
                lambda x:
                x.rolling(window=5).mean()
            )
        )

        df[f'{sensor}_rolling_std'] = (
            df.groupby('unit_number')[sensor]
            .transform(
                lambda x:
                x.rolling(window=5).std()
            )
        )

    df = df.bfill()

    return df