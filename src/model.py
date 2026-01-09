import torch
import torch.nn as nn

class SignalAutoencoder(nn.Module):
    """
    LSTM-based Autoencoder for Time-Series Anomaly Detection.
    It learns to reconstruct normal sensor patterns. 
    High reconstruction error implies an anomaly.
    """
    def __init__(self, input_dim=1, hidden_dim=64, num_layers=1):
        super(SignalAutoencoder, self).__init__()

        # Encoder: Compresses the time series into a latent representation
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        # Decoder: Reconstructs the time series from the encoder's hidden state
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        
        # Output layer: Maps back to the original input dimension
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_dim)
        
        # 1. Encode
        # enc_out stores the sequence of features, (hidden, cell) stores the final state
        enc_out, (hidden, cell) = self.encoder(x)
        
        # 2. Decode
        # We pass the encoded sequence structure to the decoder
        dec_out, _ = self.decoder(enc_out)
        
        # 3. Reconstruct
        # Map the decoder output back to the original signal space
        reconstruction = self.output_layer(dec_out)
        
        return reconstruction