import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from data_simulator import SensorSimulator
from model import SignalAutoencoder  # Renamed import

# 1. CONFIGURATION
WINDOW_SIZE = 50   # Number of time steps the model sees at once
BATCH_SIZE = 32
EPOCHS = 20

def create_sequences(data, window_size):
    """Splits continuous data into sliding windows for LSTM input."""
    sequences = []
    for i in range(len(data) - window_size):
        seq = data[i : i + window_size]
        sequences.append(seq)
    return np.array(sequences)

# 2. DATA PREPARATION (Training on NORMAL data only)
print("🌊 Generating training data...")

# Generate a long dataset for training (5000 points)
train_sim = SensorSimulator(seq_length=5000)
normal_data = train_sim.generate_normal_data()

# Prepare for PyTorch (Batch, Window, Features)
X_train = create_sequences(normal_data, WINDOW_SIZE)
# Add feature dimension: shape becomes (N, 50, 1)
X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(2)

# 3. MODEL INITIALIZATION
print("🧠 Initializing SignalAutoencoder...")
model = SignalAutoencoder(input_dim=1, hidden_dim=32)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 4. TRAINING LOOP
print("🏋️ Starting training...")
for epoch in range(EPOCHS):
    optimizer.zero_grad()
    
    # Forward pass
    output = model(X_train)
    
    # Loss: Self-supervised learning (Input should equal Output)
    loss = criterion(output, X_train)
    
    # Backward pass
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 5 == 0:
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.6f}")

print("✅ Training complete.")

# 5. ANOMALY DETECTION TEST
print("🚨 Testing with Anomalous Data...")

# Initialize a separate simulator for testing (shorter length)
test_sim = SensorSimulator(seq_length=1000)

# Inject a 'spike' anomaly into the normal data
# Note: generate_normal_data uses the class's default seq_length
test_data, idx = test_sim.inject_anomaly(test_sim.generate_normal_data(), "spike")

# Prepare test data tensor
X_test = create_sequences(test_data, WINDOW_SIZE)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).unsqueeze(2)

# Reconstruction
with torch.no_grad():
    reconstructions = model(X_test_tensor)
    
# Calculate Error (MSE) per sequence
mse_loss = nn.MSELoss(reduction='none')
# Average over features and time window to get a single error score per window
errors = mse_loss(reconstructions, X_test_tensor).mean(dim=2).mean(dim=1)

# Visualization plt.figure(figsize=(12, 6))

# Plot the real sensor data
plt.plot(test_data, label="Real Sensor Data", color='cyan', alpha=0.6)

# Plot the reconstruction error
# We pad the error array to align it visually with the input data
error_np = np.pad(errors.numpy(), (0, WINDOW_SIZE), 'constant') 
plt.plot(error_np * 10, label="Reconstruction Error (x10)", color='red')

# Mark the actual anomaly location
plt.axvline(x=idx, color='yellow', linestyle='--', label="Actual Anomaly")

plt.title("SignalAD Anomaly Detection")
plt.legend()
plt.show()