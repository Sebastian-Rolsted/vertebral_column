import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

data_dir = Path('/Users/Sebastian_Keller_Rolsted/ML_projekts/vertebral_column/data')

data = pd.read_csv(data_dir/'data.csv')
x = data.iloc[:,:-1]
y = data['class']



x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, stratify=y, random_state=42)

train_data = pd.concat([x_train,y_train], axis=1)
test_data = pd.concat([x_test, y_test], axis=1)

train_data.to_csv(data_dir/'train_data.csv', index=False)
test_data.to_csv(data_dir/'test_data.csv', index=False)
