import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from preprocessing import X, y

# Load trained model
model = load_model('models/lstm_model.h5')

# Predict values
predictions = model.predict(X)

# Plot graph
plt.figure(figsize=(10,5))

plt.plot(y, label='Actual Traffic')
plt.plot(predictions, label='Predicted Traffic')

plt.title('Traffic Prediction Using LSTM')
plt.xlabel('Time')
plt.ylabel('Traffic Volume')

plt.legend()

plt.show()

print("Prediction Completed Successfully")