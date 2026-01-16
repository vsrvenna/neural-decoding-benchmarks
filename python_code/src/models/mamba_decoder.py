"""
Mamba Selective State Space Decoder for Neural Decoding

Implements a pure PyTorch version of Mamba (Selective State Space Models)
for decoding motor cortical activity. This implementation runs on Mac (MPS)
without requiring NVIDIA CUDA kernels.

References:
    Gu & Dao (2023). "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
    https://arxiv.org/abs/2312.00752

Architecture:
    Input → Embedding → Mamba Block 1 → Mamba Block 2 → LayerNorm → Decoder Head

Key Innovation:
    Unlike Kalman Filter (fixed A) and PSID (fixed A in subspace), Mamba uses
    selective state dynamics: A_t = f(x_t), B_t = g(x_t), C_t = h(x_t)
    This allows context-dependent state transitions modeling non-stationary neural dynamics.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score
from typing import Dict, Tuple, Optional
import json


class MambaBlock(nn.Module):
    """
    Selective State Space Model (SSM) Block

    Implements the core Mamba mechanism with:
    - Input-dependent discretization of continuous SSM
    - 1D convolution for temporal mixing
    - Selective scan with learned A, B, C parameters
    - Gating mechanism for residual connections

    Parameters
    ----------
    d_model : int
        Hidden dimension size
    d_state : int, default=16
        SSM state dimension (N in paper)
    d_conv : int, default=4
        Kernel size for 1D convolution
    expand : int, default=2
        Expansion factor for inner dimension

    Forward Pass
    ------------
    x: [Batch, Time, d_model] → output: [Batch, Time, d_model]

    SSM Equations (Continuous):
        h'(t) = A h(t) + B x(t)
        y(t) = C h(t) + D x(t)

    Discretized (Zero-Order Hold):
        h_t = exp(-Δt·A) h_{t-1} + Δt·B x_t
        y_t = C h_t + D x_t

    Selective Innovation:
        A, B, C, Δt are functions of input x_t (not fixed!)
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)
        self.dt_rank = int(np.ceil(d_model / 16))
        self.d_state = d_state

        # Input projection (projects to 2*d_inner for main path and residual)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # 1D Convolution for temporal mixing (causal padding)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,  # Causal padding
            groups=self.d_inner,  # Depthwise convolution
            bias=True
        )

        # Activation function (SiLU/Swish)
        self.activation = nn.SiLU()

        # State Space Parameters Projection
        # Projects x to (dt, B, C) parameters
        self.x_proj = nn.Linear(
            self.d_inner,
            self.dt_rank + self.d_state * 2,  # dt_rank + d_state (B) + d_state (C)
            bias=False
        )

        # Time-step projection (dt must be positive via softplus)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # Initialize A matrix (S4D initialization: A_n = -n for stability)
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.log_A = nn.Parameter(torch.log(A))  # Learn log(A) for numerical stability

        # Skip connection parameter D
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through Mamba block

        Parameters
        ----------
        x : torch.Tensor
            Input tensor [Batch, Time, d_model]

        Returns
        -------
        output : torch.Tensor
            Output tensor [Batch, Time, d_model]
        """
        batch_size, seq_len, _ = x.shape

        # Step 1: Input projection (split into main path and residual gate)
        x_and_res = self.in_proj(x)  # [B, L, 2*d_inner]
        (x_in, res) = x_and_res.split(split_size=[self.d_inner, self.d_inner], dim=-1)

        # Step 2: 1D Convolution (temporal mixing)
        x_conv = x_in.transpose(1, 2)  # [B, d_inner, L] for conv1d
        x_conv = self.conv1d(x_conv)[:, :, :seq_len]  # Trim to original length
        x_conv = self.activation(x_conv.transpose(1, 2))  # [B, L, d_inner]

        # Step 3: Selective SSM (The Core Mamba Magic)
        # Predict dynamic SSM parameters from input
        x_dbl = self.x_proj(x_conv)  # [B, L, dt_rank + 2*d_state]

        # Split into dt (time-step), B (input matrix), C (output matrix)
        (dt, B, C) = x_dbl.split(
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1
        )

        # Ensure dt > 0 via softplus
        dt = F.softplus(self.dt_proj(dt))  # [B, L, d_inner]

        # Discretize A (state transition matrix)
        # Continuous: A_n = -n (negative for stability)
        # Discrete: A_bar = exp(dt * A) where A < 0
        A = -torch.exp(self.log_A)  # [d_inner, d_state], ensure negative
        A_bar = torch.exp(dt.unsqueeze(-1) * A)  # [B, L, d_inner, d_state]

        # Discretize B (input matrix)
        # B_bar = dt * B
        B_bar = dt.unsqueeze(-1) * B.unsqueeze(2)  # [B, L, d_inner, d_state]

        # Step 4: Recurrent Scan (Sequential State Update)
        # h_t = A_bar_t * h_{t-1} + B_bar_t * x_t
        # y_t = C_t * h_t
        y = []
        h = torch.zeros(batch_size, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)

        for t in range(seq_len):
            # State update: h = A_bar * h + B_bar * x
            h = A_bar[:, t] * h + B_bar[:, t] * x_conv[:, t].unsqueeze(-1)

            # Output: y = C * h (sum over state dimension)
            y_t = torch.sum(h * C[:, t].unsqueeze(1), dim=-1)  # [B, d_inner]
            y.append(y_t)

        y = torch.stack(y, dim=1)  # [B, L, d_inner]

        # Step 5: Skip connection and gating
        y = y + x_in * self.D  # Skip connection with learned D
        y = y * self.activation(res)  # Gating mechanism

        # Step 6: Output projection
        output = self.out_proj(y)  # [B, L, d_model]

        return output


class NeuralDecoderMamba(nn.Module):
    """
    Mamba-based Neural Decoder for Motor Cortical Activity

    Architecture:
        Embedding → Mamba Block 1 → Mamba Block 2 → LayerNorm → Head

    Parameters
    ----------
    input_dim : int, default=96
        Number of input channels (neurons)
    d_model : int, default=64
        Hidden dimension
    output_dim : int, default=2
        Output dimension (e.g., 2 for velocity [vx, vy])
    d_state : int, default=16
        SSM state dimension
    d_conv : int, default=4
        Convolution kernel size

    Forward Pass
    ------------
    Input: [Batch, Time, Channels] → Output: [Batch, output_dim]
    (Decodes from last timestep of sequence)
    """

    def __init__(
        self,
        input_dim: int = 96,
        d_model: int = 64,
        output_dim: int = 2,
        d_state: int = 16,
        d_conv: int = 4
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.output_dim = output_dim
        self.d_state = d_state

        # Embedding layer (project input channels to hidden dimension)
        self.embedding = nn.Linear(input_dim, d_model)

        # Stack 2 Mamba blocks for depth
        self.mamba1 = MambaBlock(d_model, d_state=d_state, d_conv=d_conv, expand=2)
        self.mamba2 = MambaBlock(d_model, d_state=d_state, d_conv=d_conv, expand=2)

        # Layer normalization
        self.norm = nn.LayerNorm(d_model)

        # Decoder head (predicts output from last timestep)
        self.head = nn.Linear(d_model, output_dim)

        # Device management
        self.device = self._get_device()
        self.to(self.device)

    def _get_device(self) -> torch.device:
        """Determine best available device (MPS > CUDA > CPU)"""
        if torch.backends.mps.is_available():
            return torch.device("mps")
        elif torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Parameters
        ----------
        x : torch.Tensor
            Input sequences [Batch, Time, Channels]

        Returns
        -------
        output : torch.Tensor
            Decoded outputs [Batch, output_dim]
        """
        # Embedding
        x = self.embedding(x)  # [B, T, d_model]

        # Mamba blocks with residual connections
        x = x + self.mamba1(x)  # [B, T, d_model]
        x = x + self.mamba2(x)  # [B, T, d_model]

        # Normalization
        x = self.norm(x)  # [B, T, d_model]

        # Decode from last timestep
        x_last = x[:, -1, :]  # [B, d_model]
        output = self.head(x_last)  # [B, output_dim]

        return output

    def fit(
        self,
        train_spikes: np.ndarray,
        train_behavior: np.ndarray,
        val_spikes: Optional[np.ndarray] = None,
        val_behavior: Optional[np.ndarray] = None,
        window_size: int = 20,
        batch_size: int = 32,
        epochs: int = 50,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        verbose: bool = True
    ) -> Dict[str, list]:
        """
        Train the Mamba decoder

        Parameters
        ----------
        train_spikes : np.ndarray
            Training spike data [Time, Channels]
        train_behavior : np.ndarray
            Training behavior targets [Time, output_dim]
        val_spikes : np.ndarray, optional
            Validation spike data
        val_behavior : np.ndarray, optional
            Validation behavior targets
        window_size : int, default=20
            Number of timesteps in lookback window
        batch_size : int, default=32
            Batch size for training
        epochs : int, default=50
            Number of training epochs
        learning_rate : float, default=1e-3
            Learning rate for AdamW optimizer
        weight_decay : float, default=1e-4
            Weight decay for regularization
        verbose : bool, default=True
            Print training progress

        Returns
        -------
        history : dict
            Training history with keys: 'train_loss', 'val_loss' (if validation data provided)
        """
        # Normalize spike data (z-score)
        spikes_mean = np.mean(train_spikes, axis=0, keepdims=True)
        spikes_std = np.std(train_spikes, axis=0, keepdims=True) + 1e-6
        train_spikes_norm = (train_spikes - spikes_mean) / spikes_std

        # Store normalization parameters for inference
        self.spikes_mean = spikes_mean
        self.spikes_std = spikes_std

        # Create sequences
        X_train, y_train = self._create_sequences(train_spikes_norm, train_behavior, window_size)

        # Create DataLoader
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.FloatTensor(y_train)
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        # Optional validation data
        val_loader = None
        if val_spikes is not None and val_behavior is not None:
            val_spikes_norm = (val_spikes - spikes_mean) / spikes_std
            X_val, y_val = self._create_sequences(val_spikes_norm, val_behavior, window_size)
            val_dataset = TensorDataset(
                torch.FloatTensor(X_val),
                torch.FloatTensor(y_val)
            )
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Setup training
        optimizer = optim.AdamW(self.parameters(), lr=learning_rate, weight_decay=weight_decay)
        criterion = nn.MSELoss()

        # Training history
        history = {'train_loss': [], 'val_loss': []}

        if verbose:
            print(f"\nTraining Mamba Decoder on {self.device}")
            print(f"Architecture: {self.input_dim} → {self.d_model} → {self.output_dim}")
            print(f"Training samples: {len(X_train)}, Window size: {window_size}")
            print(f"Epochs: {epochs}, Batch size: {batch_size}, LR: {learning_rate}\n")

        # Training loop
        for epoch in range(epochs):
            # Training phase
            self.train()
            train_loss = 0.0

            for inputs, targets in train_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                optimizer.zero_grad()
                outputs = self(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)
            history['train_loss'].append(avg_train_loss)

            # Validation phase
            if val_loader is not None:
                self.eval()
                val_loss = 0.0

                with torch.no_grad():
                    for inputs, targets in val_loader:
                        inputs = inputs.to(self.device)
                        targets = targets.to(self.device)
                        outputs = self(inputs)
                        loss = criterion(outputs, targets)
                        val_loss += loss.item()

                avg_val_loss = val_loss / len(val_loader)
                history['val_loss'].append(avg_val_loss)

                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch [{epoch+1:3d}/{epochs}]  "
                          f"Train Loss: {avg_train_loss:.4f}  "
                          f"Val Loss: {avg_val_loss:.4f}")
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch [{epoch+1:3d}/{epochs}]  Train Loss: {avg_train_loss:.4f}")

        if verbose:
            print("\nTraining complete!")

        return history

    def decode(
        self,
        test_spikes: np.ndarray,
        window_size: int = 20,
        batch_size: int = 64
    ) -> np.ndarray:
        """
        Decode behavior from spike data

        Parameters
        ----------
        test_spikes : np.ndarray
            Test spike data [Time, Channels]
        window_size : int, default=20
            Number of timesteps in lookback window (must match training)
        batch_size : int, default=64
            Batch size for inference

        Returns
        -------
        predictions : np.ndarray
            Decoded behavior [Time-window_size, output_dim]
        """
        # Normalize using training statistics
        test_spikes_norm = (test_spikes - self.spikes_mean) / self.spikes_std

        # Create sequences (no targets needed for inference)
        X_test, _ = self._create_sequences(test_spikes_norm, np.zeros((test_spikes.shape[0], self.output_dim)), window_size)

        # Create DataLoader
        test_dataset = TensorDataset(torch.FloatTensor(X_test))
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        # Inference
        self.eval()
        predictions = []

        with torch.no_grad():
            for (inputs,) in test_loader:
                inputs = inputs.to(self.device)
                outputs = self(inputs)
                predictions.append(outputs.cpu().numpy())

        return np.vstack(predictions)

    def _create_sequences(
        self,
        spikes: np.ndarray,
        behavior: np.ndarray,
        window_size: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create temporal sequences for training/inference

        Parameters
        ----------
        spikes : np.ndarray
            Spike data [Time, Channels]
        behavior : np.ndarray
            Behavior data [Time, output_dim]
        window_size : int
            Lookback window size

        Returns
        -------
        X : np.ndarray
            Input sequences [N, window_size, Channels]
        y : np.ndarray
            Target values [N, output_dim]
        """
        X, y = [], []

        for i in range(len(spikes) - window_size):
            X.append(spikes[i:i+window_size, :])
            y.append(behavior[i+window_size, :])

        return np.array(X), np.array(y)

    def save_model(self, filepath: str):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': {
                'input_dim': self.input_dim,
                'd_model': self.d_model,
                'output_dim': self.output_dim,
                'd_state': self.d_state
            },
            'normalization': {
                'spikes_mean': self.spikes_mean,
                'spikes_std': self.spikes_std
            }
        }, filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.spikes_mean = checkpoint['normalization']['spikes_mean']
        self.spikes_std = checkpoint['normalization']['spikes_std']
        print(f"Model loaded from {filepath}")
        return checkpoint['config']


def compute_r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute R² scores for multi-dimensional outputs

    Parameters
    ----------
    y_true : np.ndarray
        True values [N, dim]
    y_pred : np.ndarray
        Predicted values [N, dim]

    Returns
    -------
    scores : dict
        R² scores for each dimension and average
    """
    scores = {}

    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
        y_pred = y_pred.reshape(-1, 1)

    for i in range(y_true.shape[1]):
        scores[f'r2_dim{i}'] = r2_score(y_true[:, i], y_pred[:, i])

    scores['r2_avg'] = np.mean(list(scores.values()))

    return scores
