import pandas as pd

columns = ['unit_number', 'time_cycles']

operational_settings = [
    'op_setting_1',
    'op_setting_2',
    'op_setting_3'
]

sensor_columns = [
    f'sensor_{i}'
    for i in range(1, 22)
]

columns.extend(operational_settings)
columns.extend(sensor_columns)

df = pd.read_csv(
    "data/raw/train_FD001.txt",
    sep=r'\s+',
    header=None
)

df = df.iloc[:, :26]

df.columns = columns

feature_columns = [
    col for col in df.columns
    if 'sensor' in col
]

sample_df = df[feature_columns].head(20)

sample_df.to_csv(
    "sample_sensor_data.csv",
    index=False
)

print(
    "Sample CSV Created Successfully"
)