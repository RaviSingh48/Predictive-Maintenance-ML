import pandas as pd
import numpy as np

def load_data(path):

    columns = ['unit_number', 'time_cycles']

    operational_settings = [
        'op_setting_1',
        'op_setting_2',
        'op_setting_3'
    ]

    sensor_columns = [f'sensor_{i}' for i in range(1, 22)]

    columns.extend(operational_settings)
    columns.extend(sensor_columns)

    df = pd.read_csv(
        path,
        sep=r'\s+',
        header=None
    )

    df = df.iloc[:, :26]

    df.columns = columns

    return df


def add_rul(df):

    max_cycle = df.groupby(
        'unit_number'
    )['time_cycles'].max()

    df['RUL'] = df.apply(
        lambda row:
        max_cycle[row['unit_number']]
        - row['time_cycles'],
        axis=1
    )

    return df