import numpy as np
import matplotlib.pyplot as plt

class SensorSimulator:
    """
    Simulates sensor data for a cooling system or particle beam.
    Generates normal sine waves and injects anomalies.
    """
    def __init__(self, seq_length=1000):
        self.seq_length = seq_length

    def generate_normal_data(self, noise_level=0.05):
        """
        Generates a standard sine wave representing normal operation.
        """
        x = np.linspace(0, 50, self.seq_length)
        # Combine two sine waves to make it look slightly complex but periodic
        wave = np.sin(x) + 0.5 * np.cos(x)
        # Add random Gaussian noise (simulating sensor noise)
        noise = np.random.normal(0, noise_level, self.seq_length)
        return wave + noise

    def inject_anomaly(self, data, anomaly_type="spike"):
        """
        Injects a fault into the data (Spike, Drop, or Flatline).
        """
        modified_data = data.copy()
        idx = np.random.randint(200, self.seq_length - 200)
        
        if anomaly_type == "spike":
            # Sudden voltage spike
            modified_data[idx:idx+10] += 3.0
        elif anomaly_type == "drop":
            # Power loss
            modified_data[idx:idx+20] -= 2.5
        elif anomaly_type == "flatline":
            # Sensor freeze
            modified_data[idx:idx+50] = 0
            
        return modified_data, idx

# Quick test to visualize
if __name__ == "__main__":
    sim = SensorSimulator()
    normal = sim.generate_normal_data()
    anomalous, idx = sim.inject_anomaly(normal, "spike")

    plt.figure(figsize=(10, 5))
    plt.plot(anomalous, label="Sensor Reading", color='cyan')
    plt.axvline(x=idx, color='red', linestyle='--', label="Anomaly Injection")
    plt.title("Simulated Sensor Data with Anomaly")
    plt.legend()
    plt.show()