import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- 1. SETUP PATHS ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
data_path = os.path.join(project_root, 'data', 'X_augmented.csv')
labels_path = os.path.join(project_root, 'data', 'y_augmented.csv')
models_dir = os.path.join(project_root, 'models')
results_dir = os.path.join(project_root, 'results')

os.makedirs(models_dir, exist_ok=True)
os.makedirs(results_dir, exist_ok=True)

# --- 2. LOAD & FIX DATA SHAPES (CRITICAL FIX HERE) ---
X = pd.read_csv(data_path).values.astype('float32') # Ensure inputs are float32
y = pd.read_csv(labels_path).values.astype('float32')

# FORCE y to be (N, 1) shape. This fixes the [16,1] vs [32,1] error.
y = y.reshape(-1, 1)

print(f"Data Shapes -> X: {X.shape}, y: {y.shape}")

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 3. ATTENTION LAYER ---
class Attention(layers.Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='attention_weight',
                                 shape=(input_shape[-1], input_shape[-1]),
                                 initializer='glorot_uniform',
                                 trainable=True)
        self.b = self.add_weight(name='attention_bias',
                                 shape=(input_shape[-1],),
                                 initializer='zeros',
                                 trainable=True)
        super(Attention, self).build(input_shape)

    def call(self, x):
        e = tf.keras.backend.dot(x, self.W) + self.b
        e = tf.keras.backend.tanh(e)
        a = tf.keras.backend.softmax(e, axis=1)
        output = x * a
        return output

# --- 4. BUILD MODEL ---
def build_model(input_dim):
    inputs = layers.Input(shape=(input_dim,))
    att = Attention()(inputs)
    x = layers.Dense(250, activation='relu')(att)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(250, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(500, activation='relu')(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    return model

model = build_model(X_train.shape[1])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# --- 5. TRAIN ---
print("Starting Training...")
# Using batch_size=16 to be safer with small datasets, but 32 is also fine now with the reshape fix
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2, verbose=1)

# --- 6. EVALUATE & SAVE ---
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
print(f"\nFinal Test Accuracy: {acc*100:.2f}%")

model.save(os.path.join(models_dir, 'diabetes_dbn_model.h5'))
print("Model saved.")

# --- 7. PLOTS ---
# Accuracy Plot
plt.figure(figsize=(10, 6))
plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(results_dir, 'accuracy_plot.png'))
plt.close()

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Risk', 'High Risk'], 
            yticklabels=['No Risk', 'High Risk'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig(os.path.join(results_dir, 'confusion_matrix.png'))
plt.close()

print("Plots saved to results folder.")