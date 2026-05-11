import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from preprocessing import X, y

# Train-Test Split
split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# Build LSTM Model
model = Sequential()

model.add(LSTM(units=64, return_sequences=True,
               input_shape=(X_train.shape[1], 1)))

model.add(Dropout(0.2))

model.add(LSTM(units=64))

model.add(Dropout(0.2))

model.add(Dense(units=1))

# Compile Model
model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)

# Early Stopping
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5
)

# Train Model
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=2,
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)

# Create models folder if not exists
os.makedirs('models', exist_ok=True)

# Save model
model.save('models/lstm_model.h5')

print("\nModel Training Completed Successfully")
print("Model saved as models/lstm_model.h5")