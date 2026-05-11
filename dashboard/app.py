import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from preprocessing import X, y

# Title
st.title("Smart City Traffic Forecasting System")

st.write("Traffic Prediction using LSTM Model")

# Load Dataset
df = pd.read_csv('dataset/traffic.csv')

# Show Dataset
st.subheader("Dataset Preview")
st.dataframe(df.head())

# Traffic Graph
st.subheader("Traffic Volume Graph")

fig1, ax1 = plt.subplots(figsize=(10,5))
ax1.plot(df['Traffic_Volume'])

st.pyplot(fig1)

# Load Model
model = load_model('models/lstm_model.h5')

# Predictions
predictions = model.predict(X)

# Prediction Graph
st.subheader("Actual vs Predicted Traffic")

fig2, ax2 = plt.subplots(figsize=(10,5))

ax2.plot(y, label='Actual')
ax2.plot(predictions, label='Predicted')

ax2.legend()

st.pyplot(fig2)

st.success("Traffic Forecasting Completed Successfully")