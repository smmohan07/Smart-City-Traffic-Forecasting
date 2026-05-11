import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Load the dataset
data = pd.read_csv('dataset/traffic.csv')

# Remove missing values
data = data.dropna()

# Normalize the Traffic_Volume column
scaler = MinMaxScaler(feature_range=(0, 1))
data['Traffic_Volume'] = scaler.fit_transform(data[['Traffic_Volume']])

# Create sequences for LSTM
def create_sequences(data, sequence_length):
    sequences = []
    targets = []
    values = data['Traffic_Volume'].values
    for i in range(len(values) - sequence_length):
        seq = values[i:i + sequence_length]
        target = values[i + sequence_length]
        sequences.append(seq)
        targets.append(target)
    return np.array(sequences), np.array(targets)

# Example sequence length (can be adjusted)
SEQUENCE_LENGTH = 5
X, y = create_sequences(data, SEQUENCE_LENGTH)

# Reshape input data for LSTM: (samples, time_steps, features)
X = X.reshape((X.shape[0], X.shape[1], 1))
print("Preprocessing Completed Successfully")
print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nSample Input Sequence:")
print(X[0])

print("\nSample Target:")
print(y[0])