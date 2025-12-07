import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib  # To save our scalers for later use

# 1. Load Data
# We use pandas to read the CSV file
df = pd.read_csv('data/diabetes_data_upload.csv')
print("Original Data Shape:", df.shape)

# 2. Encoding Categorical Data
# The AI only understands numbers. We convert "Yes"/"No" to 1/0.
label_encoders = {}
for column in df.columns:
    if df[column].dtype == 'object':  # If the column contains text
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

# 3. Scaling
# We scale Age so it's between 0 and 1, just like our other 0/1 features.
scaler = MinMaxScaler()
df['Age'] = scaler.fit_transform(df[['Age']])

# 4. Split into Features (X) and Target (y)
X = df.drop('class', axis=1)  # All columns except 'class'
y = df['class']               # The target we want to predict

# 5. Save processed data for the next step
X.to_csv('data/X_processed.csv', index=False)
y.to_csv('data/y_processed.csv', index=False)

print("Data preprocessing complete. Files saved to data/ folder.")