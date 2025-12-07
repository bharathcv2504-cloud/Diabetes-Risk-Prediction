import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# Load processed data
X = pd.read_csv('data/X_processed.csv').values
y = pd.read_csv('data/y_processed.csv').values.flatten()

# We only want to generate data for the "Positive" (Diabetic) class if it's the minority
# (Or just to increase dataset size generally). Let's filter for Positive cases.
X_diabetic = X[y == 1]

# GAN Parameters
latent_dim = 10  # Dimension of random noise input
n_inputs = X.shape[1] # Number of features (Age, Gender, etc.)

# --- BUILD GENERATOR ---
generator = models.Sequential([
    layers.Dense(16, activation='relu', input_dim=latent_dim),
    layers.Dense(n_inputs, activation='sigmoid') # Output must be 0-1
])

# --- BUILD DISCRIMINATOR ---
discriminator = models.Sequential([
    layers.Dense(16, activation='relu', input_dim=n_inputs),
    layers.Dense(1, activation='sigmoid') # Output is probability (Real vs Fake)
])
discriminator.compile(loss='binary_crossentropy', optimizer='adam')

# --- BUILD GAN (COMBINED) ---
discriminator.trainable = False  # Freeze discriminator when training generator
gan_input = layers.Input(shape=(latent_dim,))
x = generator(gan_input)
gan_output = discriminator(x)
gan = models.Model(gan_input, gan_output)
gan.compile(loss='binary_crossentropy', optimizer='adam')

# --- TRAINING LOOP ---
print("Starting GAN training...")
batch_size = 32
epochs = 1000

for epoch in range(epochs):
    # 1. Select random real samples
    idx = np.random.randint(0, X_diabetic.shape[0], batch_size)
    real_data = X_diabetic[idx]

    # 2. Generate fake samples
    noise = np.random.normal(0, 1, (batch_size, latent_dim))
    fake_data = generator.predict(noise, verbose=0)

    # 3. Train Discriminator
    d_loss_real = discriminator.train_on_batch(real_data, np.ones((batch_size, 1)))
    d_loss_fake = discriminator.train_on_batch(fake_data, np.zeros((batch_size, 1)))

    # 4. Train Generator (via GAN model)
    # We pass 'ones' because we want to trick the discriminator into thinking fakes are real
    noise = np.random.normal(0, 1, (batch_size, latent_dim))
    g_loss = gan.train_on_batch(noise, np.ones((batch_size, 1)))

    if epoch % 200 == 0:
        print(f"Epoch {epoch}: Generator Loss: {g_loss}")

# --- GENERATE & MERGE DATA ---
# Generate 200 new synthetic diabetic samples
noise = np.random.normal(0, 1, (200, latent_dim))
synthetic_data = generator.predict(noise)

# Save augmented dataset
X_aug = np.vstack((X, synthetic_data))
y_aug = np.concatenate((y, np.ones(200))) # Label new data as 1 (Positive)

pd.DataFrame(X_aug).to_csv('data/X_augmented.csv', index=False)
pd.DataFrame(y_aug).to_csv('data/y_augmented.csv', index=False)
print("Augmentation complete. Saved augmented data.")