import pandas as pd
import os
path = r'data/EduPro Online Platform.xlsx - Users (1).csv'
df = pd.read_csv(path)
print('filename:', os.path.basename(path))
print('shape:', df.shape)
print('columns:', list(df.columns))
print('dtypes:')
print(df.dtypes.to_string())
print('\nhead:')
print(df.head().to_string())
print('\nmissing values:')
print(df.isna().sum().to_string())
print('\nduplicates:', df.duplicated().sum())
