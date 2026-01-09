# SignalAD

SignalAD is an unsupervised anomaly detection tool for time-series data using an LSTM Autoencoder. It learns normal patterns from simulated sensor data and detects deviations (anomalies) based on reconstruction error metrics.

## Requirements

* Python 3.8+
* PyTorch
* NumPy
* Matplotlib
* Pandas


## Project Structure
src/model.py: Defines the SignalAutoencoder (LSTM) neural network architecture.

src/data_simulator.py: Utility class for generating synthetic time-series data and injecting faults.

src/train.py: Main execution script for training the model and evaluating performance.

