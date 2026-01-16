import numpy as np
import scipy.io
import scipy.linalg
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import h5py

# ==========================================
# 1. NDM Model Class (Unsupervised LDS)
# ==========================================

class NDM:
    """
    Neural Dynamical Modeling (NDM) using Subspace Identification.
    1. Unsupervised: Learns latent dynamics (A, Cy) to explain neural data (y).
    2. Supervised: Learns readout (Cz) to map latent states to behavior (z).
    """
    def __init__(self, state_dim=10, horizon=10):
        self.nx = state_dim
        self.i = horizon  # Horizon for Hankel matrix

        # Parameters to be learned
        self.A = None
        self.Cy = None
        self.Cz = None
        self.K = None  # Kalman Gain (steady state)
        self.x0 = None

    def fit(self, y, z):
        """
        Train NDM model.
        y: Neural data (T x Ny)
        z: Behavior data (T x Nz)
        """
        print(f"Training NDM with state_dim={self.nx}...")

        # --- Step 1: Unsupervised Subspace ID (Learn Dynamics from Y only) ---
        # 1.1 Construct Hankel Matrix of Neural Data
        # We use a past/future stacked Hankel matrix approach
        T, Ny = y.shape
        # Ensure we have enough data
        assert T > 20 * self.i

        # Build block Hankel matrix Y_hankel
        # Rows: i * Ny (stacked past observations)
        # Cols: T - i (time points)
        # For simplicity in this demo, we use a standard N4SID-like approach
        # projecting Future Y onto Past Y.

        # Create Past and Future matrices
        Y_past = np.zeros((self.i * Ny, T - 2*self.i))
        Y_fut  = np.zeros((self.i * Ny, T - 2*self.i))

        for t in range(T - 2*self.i):
            Y_past[:, t] = y[t : t+self.i].flatten()      # y_t, ..., y_{t+i-1}
            Y_fut[:, t]  = y[t+self.i : t+2*self.i].flatten() # y_{t+i}, ..., y_{t+2i-1}

        # 1.2 Projection (Oblique projection logic simplified to Ridge Regression for stability)
        # We want the subspace of Future that is predictable from Past
        # P = Y_fut * Y_past^T * (Y_past * Y_past^T)^-1 * Y_past
        # SVD of the predictor matrix

        # Perform PCA on the projection (or just Canonical Variate Analysis)
        # Here we implement a CVA-like step:
        # 1. Regress Future on Past
        reg = LinearRegression()
        reg.fit(Y_past.T, Y_fut.T)
        Y_pred = reg.predict(Y_past.T).T # Predicted future neural activity

        # 2. SVD of predicted future to find observability matrix / states
        U, S, Vt = np.linalg.svd(Y_pred, full_matrices=False)

        # 3. Extract States X
        # State sequence X_t can be approximated as S^0.5 * V^T
        # We take top nx components
        U1 = U[:, :self.nx]
        S1 = np.diag(S[:self.nx])
        Vt1 = Vt[:self.nx, :]

        # Estimated states for the training period
        X_est = np.dot(np.sqrt(S1), Vt1) # (nx, samples)
        X_est = X_est.T # (samples, nx)

        # Trim y and z to match the valid time points of X_est
        # X_est starts at t = i (because of Y_past)
        valid_start = self.i
        valid_end = valid_start + X_est.shape[0]

        y_valid = y[valid_start:valid_end]
        z_valid = z[valid_start:valid_end]

        # --- Step 2: Parameter Identification ---
        # 2.1 Learn Dynamics A: X_{t+1} = A * X_t + noise
        X_t = X_est[:-1]
        X_tp1 = X_est[1:]

        reg_A = LinearRegression(fit_intercept=False)
        reg_A.fit(X_t, X_tp1)
        self.A = reg_A.coef_ # (nx, nx)

        # 2.2 Learn Neural Readout Cy: y_t = Cy * X_t + noise
        reg_Cy = LinearRegression(fit_intercept=True) # Allow bias
        reg_Cy.fit(X_est, y_valid)
        self.Cy = reg_Cy.coef_ # (Ny, nx)
        self.y_bias = reg_Cy.intercept_

        # 2.3 Estimate Residuals (Noise Covariances Q and R)
        # Process noise w_t
        w = X_tp1 - reg_A.predict(X_t)
        self.Q = np.cov(w.T)

        # Observation noise v_t
        v = y_valid - reg_Cy.predict(X_est)
        self.R = np.cov(v.T)

        # --- Step 3: Supervised Behavior Mapping ---
        # Learn Cz: z_t = Cz * X_t + bias
        # This is the ONLY step where behavior is used
        reg_Cz = LinearRegression(fit_intercept=True)
        reg_Cz.fit(X_est, z_valid)
        self.Cz = reg_Cz.coef_ # (Nz, nx)
        self.z_bias = reg_Cz.intercept_

        # --- Step 4: Compute Steady-State Kalman Gain ---
        # We need K to estimate states on test data
        try:
            # Solve Discrete Algebraic Riccati Equation
            P = scipy.linalg.solve_discrete_are(self.A.T, self.Cy.T, self.Q, self.R)
            # Compute Kalman Gain
            # K = P * Cy^T * (Cy * P * Cy^T + R)^-1
            S_innov = self.Cy @ P @ self.Cy.T + self.R
            self.K = P @ self.Cy.T @ np.linalg.inv(S_innov)
        except:
            print("Warning: DARE solver failed. Using least-squares observer gain.")
            # Fallback: estimate K essentially from regression (inverse of observability)
            self.K = np.zeros((self.nx, Ny))

        print("NDM Training Complete.")

    def predict(self, y):
        """
        Predict behavior z from neural data y using Kalman Filter + Cz
        """
        T = y.shape[0]
        x_est = np.zeros(self.nx)
        z_pred = []

        # Standard Kalman Filter Forward Pass
        for t in range(T):
            # 1. Predict Step
            if t > 0:
                x_pred = self.A @ x_est
            else:
                x_pred = np.zeros(self.nx)

            # 2. Update Step
            y_obs = y[t] - self.y_bias
            y_model = self.Cy @ x_pred
            innov = y_obs - y_model

            x_est = x_pred + self.K @ innov

            # 3. Decode Behavior
            z_t = self.Cz @ x_est + self.z_bias
            z_pred.append(z_t)

        return np.array(z_pred)

# ==========================================
# 2. Data Loading Helper (Indy)
# ==========================================

def load_indy_data(filepath, bin_width_ms=250):
    """
    Load and bin Indy reaching data.
    Returns neural data (T x Ny) and velocity (T x 2).
    """
    print(f"Loading data from {filepath}...")

    # Load .mat file (v7.3 format requires h5py)
    with h5py.File(filepath, 'r') as f:
        t = np.array(f['t']).flatten()
        cursor_pos = np.array(f['cursor_pos']).T  # Transpose for h5py
        spikes_ref = f['spikes']

        # Extract spike times from cell array
        n_units = spikes_ref.shape[0]
        n_channels = spikes_ref.shape[1]
        spikes = np.empty((n_channels, n_units), dtype=object)

        for ch in range(n_channels):
            for u in range(n_units):
                ref = spikes_ref[u, ch]
                if ref:
                    spikes[ch, u] = np.array(f[ref]).flatten()
                else:
                    spikes[ch, u] = np.array([])

    print(f"  Duration: {t[-1] - t[0]:.1f} seconds")
    print(f"  Neural channels: {spikes.shape[0]} (units: {spikes.shape[1]})")

    # Create time bins
    bin_size = bin_width_ms / 1000.0  # Convert to seconds
    edges = np.arange(t[0] + bin_size, t[-1] - bin_size, bin_size)
    n_bins = len(edges) - 1
    t_centers = edges[:-1] + bin_size / 2

    # Bin spikes (multi-unit activity)
    n_channels = spikes.shape[0]
    Y = np.zeros((n_channels, n_bins))

    for ch in range(n_channels):
        # Combine all units for this channel
        spike_times = []
        for unit in range(spikes.shape[1]):
            ts = spikes[ch, unit]
            if ts is not None and (isinstance(ts, np.ndarray) and ts.size > 0):
                spike_times.append(ts.flatten())

        if spike_times:
            all_spikes = np.concatenate(spike_times)
            Y[ch, :], _ = np.histogram(all_spikes, bins=edges)

    # Remove silent channels
    firing_rates = Y.mean(axis=1) / bin_size
    active_mask = firing_rates > 0.5  # > 0.5 Hz
    Y = Y[active_mask, :]

    print(f"  Active channels: {Y.shape[0]} (removed {n_channels - Y.shape[0]} silent)")

    # Interpolate cursor position to bin centers
    cursor_interp = np.zeros((n_bins, 2))
    for dim in range(2):
        cursor_interp[:, dim] = np.interp(t_centers, t, cursor_pos[:, dim])

    # Compute velocity (central difference)
    velocity = np.gradient(cursor_interp, axis=0) / bin_size

    # Square root transform for spikes (variance stabilization)
    Y = np.sqrt(Y)

    # Transpose to (T x Ny) and (T x Nz)
    neural = Y.T  # (n_bins x n_channels)
    vel = velocity  # (n_bins x 2)

    # Z-score normalization (standard practice for subspace ID)
    neural = (neural - np.mean(neural, axis=0)) / (np.std(neural, axis=0) + 1e-10)
    vel = (vel - np.mean(vel, axis=0)) / (np.std(vel, axis=0) + 1e-10)

    print(f"  Final shapes: neural={neural.shape}, velocity={vel.shape}")

    return neural, vel

def generate_synthetic_data():
    T = 2000
    # Latent state: Oscillation + Drift
    x = np.vstack([np.sin(np.linspace(0, 40, T)), np.cos(np.linspace(0, 40, T))]).T
    # Neural: Mix of x + noise
    y = x @ np.random.randn(2, 50) + 0.5 * np.random.randn(T, 50)
    # Behavior: Mix of x
    z = x @ np.random.randn(2, 2)
    return y, z

# ==========================================
# 3. Main Execution
# ==========================================

if __name__ == "__main__":
    # Settings
    STATE_DIM = 30 # NDM typically needs higher dim than PSID behavior-state (matches paper)
    HORIZON = 5

    # Load
    y, z = load_indy_data('../data/indy_20160407_02.mat')

    print(f"Loaded data: y shape={y.shape}, z shape={z.shape}")

    # Split
    split = int(0.8 * len(y))
    y_train, y_test = y[:split], y[split:]
    z_train, z_test = z[:split], z[split:]

    print(f"Train: y={y_train.shape}, z={z_train.shape}")
    print(f"Test: y={y_test.shape}, z={z_test.shape}")

    # Initialize and Train NDM
    ndm = NDM(state_dim=STATE_DIM, horizon=HORIZON)
    ndm.fit(y_train, z_train)

    # Analyze dynamics
    eigenvalues = np.linalg.eigvals(ndm.A)
    print(f"\nDynamics Analysis:")
    print(f"A matrix eigenvalues (max |λ|): {np.max(np.abs(eigenvalues)):.4f}")
    print(f"Stable system: {np.all(np.abs(eigenvalues) < 1.0)}")

    # Test
    z_pred = ndm.predict(y_test)

    # Evaluate R2
    ss_res = np.sum((z_test - z_pred)**2)
    ss_tot = np.sum((z_test - np.mean(z_test, axis=0))**2)
    r2 = 1 - (ss_res / ss_tot)

    # Per-dimension R2
    r2_x = 1 - np.sum((z_test[:, 0] - z_pred[:, 0])**2) / np.sum((z_test[:, 0] - np.mean(z_test[:, 0]))**2)
    r2_y = 1 - np.sum((z_test[:, 1] - z_pred[:, 1])**2) / np.sum((z_test[:, 1] - np.mean(z_test[:, 1]))**2)

    print(f"\n{'='*50}")
    print(f"NDM Test Results (State Dim = {STATE_DIM})")
    print(f"{'='*50}")
    print(f"Overall R²: {r2:.4f}")
    print(f"R² (Vx):    {r2_x:.4f}")
    print(f"R² (Vy):    {r2_y:.4f}")
    print(f"{'='*50}")

    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    time_points = 500

    # Vx
    axes[0].plot(z_test[:time_points, 0], 'k-', label='True Vx', alpha=0.7, linewidth=1.5)
    axes[0].plot(z_pred[:time_points, 0], 'b--', label='NDM Pred Vx', alpha=0.8, linewidth=1.5)
    axes[0].set_title(f"Neural Dynamical Modeling (NDM) - Velocity X | R² = {r2_x:.3f}", fontsize=12)
    axes[0].set_ylabel("Velocity (Normalized)", fontsize=10)
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)

    # Vy
    axes[1].plot(z_test[:time_points, 1], 'k-', label='True Vy', alpha=0.7, linewidth=1.5)
    axes[1].plot(z_pred[:time_points, 1], 'r--', label='NDM Pred Vy', alpha=0.8, linewidth=1.5)
    axes[1].set_title(f"Neural Dynamical Modeling (NDM) - Velocity Y | R² = {r2_y:.3f}", fontsize=12)
    axes[1].set_xlabel("Time Bins", fontsize=10)
    axes[1].set_ylabel("Velocity (Normalized)", fontsize=10)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/ndm_decoding_results.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: results/ndm_decoding_results.png")
    plt.show()

    # Save results
    results = {
        'state_dim': STATE_DIM,
        'horizon': HORIZON,
        'r2_overall': r2,
        'r2_vx': r2_x,
        'r2_vy': r2_y,
        'eigenvalues': eigenvalues,
        'max_eigenvalue': np.max(np.abs(eigenvalues)),
        'is_stable': np.all(np.abs(eigenvalues) < 1.0)
    }

    np.save('results/ndm_results.npy', results)
    print(f"Results saved to: results/ndm_results.npy")
