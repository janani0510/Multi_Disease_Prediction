
import pandas as pd

heart_data = pd.read_csv('datasets/heart.csv')
print(sorted(heart_data['thal'].unique()))