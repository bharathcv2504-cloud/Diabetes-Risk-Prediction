import tensorflow as tf
import numpy as np
import pandas as pd

# Load the saved model
# Note: Since we used a custom layer (Attention), we must pass it in 'custom_objects'
model = tf.keras.models.load_model(
    'models/diabetes_dbn_model.h5',
    custom_objects={'Attention': None} # We can pass None if not retraining, or define class again
)

# Define the custom layer class again if you need to retrain or strict loading
# For simple inference, we often just need the architecture. 
# *Best Practice:* Copy the Attention class code into this file before loading.

print("Model Loaded Successfully!")

# Create a dummy patient (Sample data)
# Values must match your preprocessing (0 or 1 for Yes/No, Scaled Age)
# Example: Age 0.5 (scaled), Male (1), Polyuria (1), etc...
# Ensure this matches the number of columns in your X_processed.csv
dummy_patient = np.zeros((1, 16)) # Assuming 16 features
dummy_patient[0, 0] = 0.5 # Age
dummy_patient[0, 2] = 1   # Polyuria (Strong symptom)

# Predict
prediction = model.predict(dummy_patient)
print(f"Prediction Score: {prediction[0][0]:.4f}")

if prediction > 0.5:
    print("Result: High Risk of Diabetes")
else:
    print("Result: Low Risk")