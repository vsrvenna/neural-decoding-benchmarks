function kalman_project_complete()
    % =========================================================================
    % EE 675 FINAL PROJECT: AUTOMATED EXPERIMENTS & OPTIMIZED DECODER
    % -------------------------------------------------------------------------
    % This script performs the complete analysis for your report:
    % 1. Robust Data Loading (Fixes the "Index exceeds bounds" error)
    % 2. Experiment 1: Bin Width Sweep (Optimizes temporal resolution)
    % 3. Experiment 2: Lag Tuning (Optimizes reaction time)
    % 4. Experiment 3: Regularization (Prevents overfitting)
    % 5. Final Run: Generates Trajectory & Velocity plots with best parameters.
    % =========================================================================
    
    clc; clear; close all;
    FILENAME = '/Users/vidyasagarreddy/Documents/USC/Fall-25/EE675/Project/submission/data/indy_20160407_02.mat'; 
    
    if ~isfile(FILENAME), error('Dataset %s not found.', FILENAME); end
    fprintf('Dataset found: %s\n', FILENAME);

    % =========================================================================
    % PART 1: RUN HYPERPARAMETER SWEEPS
    % =========================================================================
    
    % --- Exp 1: Bin Width Sweep ---
    fprintf('\n--- EXPERIMENT 1: BIN WIDTH SWEEP ---\n');
    widths = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25];
    r2_bins = zeros(size(widths));
    
    for i = 1:length(widths)
        [X, Y, ~] = load_and_prep(FILENAME, widths(i), 0); % Lag 0 initially
        r2_bins(i) = quick_eval(X, Y, 0);
        fprintf('Bin: %.3f s | R^2: %.4f\n', widths(i), r2_bins(i));
    end
    [~, b_idx] = max(r2_bins);
    BEST_BIN = widths(b_idx);
    fprintf('>>> OPTIMAL BIN WIDTH: %.3f s\n', BEST_BIN);

    % --- Exp 2: Lag Sweep (Using Best Bin) ---
    fprintf('\n--- EXPERIMENT 2: LAG TUNING ---\n');
    lags = 0 : 0.025 : 0.300;
    r2_lags = zeros(size(lags));
    
    for i = 1:length(lags)
        [X, Y, ~] = load_and_prep(FILENAME, BEST_BIN, lags(i));
        r2_lags(i) = quick_eval(X, Y, 0);
    end
    [~, l_idx] = max(r2_lags);
    BEST_LAG = lags(l_idx);
    fprintf('>>> OPTIMAL LAG: %.3f s\n', BEST_LAG);

    % --- Exp 3: Regularization (Using Best Bin & Lag) ---
    fprintf('\n--- EXPERIMENT 3: RIDGE REGRESSION ---\n');
    lambdas = [0, 10, 100, 500, 1000, 5000];
    r2_regs = zeros(size(lambdas));
    [X_opt, Y_opt, ~] = load_and_prep(FILENAME, BEST_BIN, BEST_LAG);
    
    for i = 1:length(lambdas)
        r2_regs(i) = quick_eval(X_opt, Y_opt, lambdas(i));
        fprintf('Lambda: %4d | R^2: %.4f\n', lambdas(i), r2_regs(i));
    end
    [~, r_idx] = max(r2_regs);
    BEST_LAMBDA = lambdas(r_idx);
    fprintf('>>> OPTIMAL LAMBDA: %d\n', BEST_LAMBDA);

    % =========================================================================
    % PART 2: FINAL OPTIMIZED DECODER RUN
    % =========================================================================
    fprintf('\n=== RUNNING FINAL MODEL (Bin=%.3fs, Lag=%.3fs, L=%d) ===\n', ...
        BEST_BIN, BEST_LAG, BEST_LAMBDA);
    
    % Split Data 80/20
    n_total = size(Y_opt, 2);
    n_train = floor(0.8 * n_total);
    
    X_tr = X_opt(:, 1:n_train); Y_tr = Y_opt(:, 1:n_train);
    X_te = X_opt(:, n_train+1:end); Y_te = Y_opt(:, n_train+1:end);
    
    % Train Parameters (Ridge)
    X1 = X_tr(:, 1:end-1); X2 = X_tr(:, 2:end);
    
    % A Matrix (Dynamics)
    A = (X2 * X1') / (X1 * X1' + BEST_LAMBDA * eye(size(X1,1)));
    A(5, :) = [0 0 0 0 1]; % Enforce bias row
    
    % C Matrix (Observation)
    C = (Y_tr * X_tr') / (X_tr * X_tr' + BEST_LAMBDA * eye(size(X_tr,1)));
    
    % Covariances
    W = cov((X2 - A*X1)') + 1e-6*eye(5); W(5,5) = 1e-10;
    V = cov((Y_tr - C*X_tr)') + 1e-6*eye(size(Y_tr,1));
    
    % --- Run Filter & Smoother ---
    n_test = size(Y_te, 2);
    X_filt = zeros(5, n_test); X_filt(:,1) = X_te(:,1);
    P = W; P_hist = cell(1, n_test); P_hist{1} = P;
    
    % Forward Filter
    for k = 2:n_test
        xm = A * X_filt(:, k-1);
        Pm = A * P * A' + W;
        K = (Pm * C') / (C * Pm * C' + V);
        X_filt(:, k) = xm + K * (Y_te(:, k) - C * xm);
        P = (eye(5) - K * C) * Pm;
        P_hist{k} = P;
    end
    
    % RTS Smoother
    X_smooth = X_filt;
    for k = n_test-1:-1:1
        P_curr = P_hist{k};
        P_next = A * P_curr * A' + W;
        J = (P_curr * A') / P_next;
        X_smooth(:, k) = X_filt(:, k) + J * (X_smooth(:, k+1) - A * X_filt(:, k));
    end
    
    % --- Results ---
    vx_true = X_te(3, :);
    vx_filt = X_filt(3, :);
    vx_smth = X_smooth(3, :);
    
    get_r2 = @(y,f) 1 - sum((y-f).^2)/sum((y-mean(y)).^2);
    r2_final_f = get_r2(vx_true, vx_filt);
    r2_final_s = get_r2(vx_true, vx_smth);
    cc = corrcoef(vx_true, vx_filt);
    
    fprintf('\nFinal Filter R^2:   %.4f\n', r2_final_f);
    fprintf('Final Smoother R^2: %.4f\n', r2_final_s);
    fprintf('Correlation (CC):   %.4f\n', cc(1,2));

    % --- DEPTH ANALYSIS 1: Residual Analysis (Testing Gaussianity) ---
fprintf('\n--- DEPTH ANALYSIS: Residual Checks ---\n');
Y_pred = C * X_filt; 
residuals = Y_te - Y_pred; % Innovations
residuals_flat = residuals(:);

% Statistical Tests
kurt = kurtosis(residuals_flat); % Gaussian = 3
skew = skewness(residuals_flat); % Gaussian = 0
[h_ks, p_ks] = kstest((residuals_flat - mean(residuals_flat))/std(residuals_flat));

fprintf('Residual Kurtosis: %.2f (Gaussian=3)\n', kurt);
fprintf('Residual Skewness: %.2f (Gaussian=0)\n', skew);
fprintf('KS Test p-value:   %.2e (p<0.05 rejects Gaussianity)\n', p_ks);

% Visualization
figure('Color','w','Position',[100 100 1000 400]);
subplot(1,2,1);
histogram(residuals_flat, 100, 'Normalization', 'pdf'); hold on;
x_grid = linspace(min(residuals_flat), max(residuals_flat), 100);
plot(x_grid, normpdf(x_grid, mean(residuals_flat), std(residuals_flat)), 'r', 'LineWidth', 2);
title('Residual Normality Check'); xlabel('Error'); ylabel('PDF'); legend('Empirical','Theoretical Gaussian'); grid on;

subplot(1,2,2);
[acf, lags_acf] = my_autocorr(mean(residuals, 1), 50);
stem(lags_acf*BEST_BIN, acf, 'filled');
title('Residual Whiteness (Autocorrelation)'); xlabel('Lag (s)'); ylabel('ACF'); grid on;
 

% --- DEPTH ANALYSIS 2: Stability (Eigenvalues of A) ---
eigs_A = eig(A);
figure('Color','w','Position',[200 200 500 500]);
theta = linspace(0, 2*pi, 100);
plot(cos(theta), sin(theta), 'k--'); hold on; % Unit circle
scatter(real(eigs_A), imag(eigs_A), 80, 'filled', 'r');
axis equal; grid on;
title('Stability Analysis: Eigenvalues of A');
xlabel('Real'); ylabel('Imaginary');
text(-0.5, 0, sprintf('Max |eig| = %.4f', max(abs(eigs_A))), 'FontSize', 12);

% =========================================================================
% DEPTH ANALYSIS 3: NEURON DROPPING CURVE (ROBUSTNESS)
% =========================================================================
fprintf('\n--- DEPTH ANALYSIS: Robustness Check ---\n');
drop_pcts = 0:0.1:0.9;
n_repeats = 5;
r2_robustness = zeros(length(drop_pcts), n_repeats);

% Use optimal parameters for robustness check
[X_rob, Y_rob, ~] = load_and_prep(FILENAME, BEST_BIN, BEST_LAG);

for i = 1:length(drop_pcts)
    n_total = size(Y_rob, 1);
    n_keep = floor(n_total * (1 - drop_pcts(i)));
    
    if n_keep < 1, continue; end
    
    for r = 1:n_repeats
        % Randomly select neurons to keep
        keep_idx = randperm(n_total, n_keep);
        Y_sub = Y_rob(keep_idx, :);
        
        % Quick Eval re-trains A and C matrices on the subset
        r2_robustness(i, r) = quick_eval(X_rob, Y_sub, BEST_LAMBDA);
    end
    fprintf('Pct Dropped: %.0f%% | Avg R^2: %.4f\n', ...
        drop_pcts(i)*100, mean(r2_robustness(i,:)));
end

% Plot Robustness
figure('Color','w','Position',[100 100 600 400]);
errorbar(drop_pcts*100, mean(r2_robustness,2), std(r2_robustness,0,2), ...
    '-o', 'LineWidth', 2);
xlabel('% Neurons Removed'); ylabel('Decoder Performance (R^2)');
title('Decoder Robustness (Neuron Dropping Curve)'); grid on;

    % --- Visualization ---
    figure('Color','w','Position',[100 100 1200 600]);
    
    % 1. Parameter Sweeps Summary
    subplot(2,3,1); plot(widths*1000, r2_bins, '-o'); title('Exp 1: Bin Width'); xlabel('ms'); grid on;
    subplot(2,3,2); plot(lags*1000, r2_lags, '-o'); title('Exp 2: Lag'); xlabel('ms'); grid on;
    subplot(2,3,3); semilogx(lambdas, r2_regs, '-o'); title('Exp 3: Lambda'); xlabel('L'); grid on;
    
    % 2. Trajectory
    subplot(2,3,4); hold on;
    idx = 1:min(100, n_test); % Plot snippet
    plot(X_te(1,idx), X_te(2,idx), 'k-', 'LineWidth', 1.5);
    plot(X_filt(1,idx), X_filt(2,idx), 'r--', 'LineWidth', 1);
    plot(X_smooth(1,idx), X_smooth(2,idx), 'g:', 'LineWidth', 1.5);
    legend('True','Filter','Smoother'); title('Trajectory'); axis equal; grid on;
    
    % 3. Velocity Trace
    subplot(2,3,[5 6]); hold on;
    t = (1:n_test)*BEST_BIN;
    plot(t(idx), vx_true(idx), 'k', 'LineWidth', 1.5); 
    plot(t(idx), vx_filt(idx), 'r--', 'LineWidth', 1);
    plot(t(idx), vx_smth(idx), 'g:', 'LineWidth', 1.5);
    title(sprintf('Velocity Decoding (R^2 = %.2f)', r2_final_s)); 
    xlabel('Time (s)'); ylabel('Vel X'); grid on;
end

% =========================================================================
% HELPER: Robust Data Loading & Preprocessing
% =========================================================================
function [X, Y, active_mask] = load_and_prep(fname, bw, lag)
    data = load(fname);
    t_raw = data.t;
    
    % ROBUST POSITION HANDLING (Fixes "Index 2 exceeds bounds" error)
    if isfield(data, 'finger_pos') && size(data.finger_pos, 2) >= 3
        % Finger pos is (z, -x, -y) -> Map to (x, y)
        px = -data.finger_pos(:, 2); 
        py = -data.finger_pos(:, 3);
    else
        % Cursor pos is (x, y)
        if isfield(data, 'cursor_pos')
            px = data.cursor_pos(:, 1); 
            py = data.cursor_pos(:, 2);
        else
            error('Cannot find valid position data (finger_pos or cursor_pos).');
        end
    end
    
    % Binning & Kinematics
    edges = min(t_raw)+bw : bw : max(t_raw)-bw;
    centers = edges(1:end-1) + bw/2;
    
    px_b = interp1(t_raw, px, centers);
    py_b = interp1(t_raw, py, centers);
    vx = gradient(px_b)/bw;
    vy = gradient(py_b)/bw;
    
    % Neural Binning
    n_ch = size(data.spikes, 1);
    Y_raw = zeros(n_ch, length(centers));
    for c=1:n_ch
        for u=1:size(data.spikes,2)
            ts = data.spikes{c,u};
            if ~isempty(ts), Y_raw(c,:) = Y_raw(c,:) + histcounts(ts, edges); end
        end
    end
    Y_raw = sqrt(Y_raw);
    
    % Lag Alignment
    lag_bins = round(lag / bw);
    if lag_bins < 0, lag_bins = 0; end
    
    Y = Y_raw(:, 1:end-lag_bins);
    valid = size(Y, 2);
    X = [px_b(1+lag_bins : 1+lag_bins+valid-1);
         py_b(1+lag_bins : 1+lag_bins+valid-1);
         vx(1+lag_bins : 1+lag_bins+valid-1);
         vy(1+lag_bins : 1+lag_bins+valid-1);
         ones(1, valid)];
         
    active_mask = (mean(Y.^2,2)/bw) > 1.0;
    Y = Y(active_mask, :);
end

% =========================================================================
% HELPER: Quick Train/Test for Sweeps
% =========================================================================
function r2 = quick_eval(X, Y, L)
    nt = floor(0.8 * size(Y, 2));
    Xt = X(:, 1:nt); Yt = Y(:, 1:nt);
    Xte = X(:, nt+1:end); Yte = Y(:, nt+1:end);
    
    X1 = Xt(:, 1:end-1); X2 = Xt(:, 2:end);
    A = (X2 * X1') / (X1 * X1' + L * eye(size(X1,1))); A(5,:) = [0 0 0 0 1];
    C = (Yt * Xt') / (Xt * Xt' + L * eye(size(Xt,1)));
    
    W = cov((X2 - A*X1)') + 1e-6*eye(5); W(5,5) = 1e-10;
    V = cov((Yt - C*Xt)') + 1e-6*eye(size(Yt,1));
    
    Xp = zeros(5, size(Yte,2)); Xp(:,1) = Xte(:,1);
    P = W;
    for k=2:size(Yte,2)
        xm = A*Xp(:,k-1); Pm = A*P*A' + W;
        K = (Pm*C') / (C*Pm*C' + V);
        Xp(:,k) = xm + K*(Yte(:,k) - C*xm);
        P = (eye(5)-K*C)*Pm;
    end
    
    vx_t = Xte(3,:); vx_p = Xp(3,:);
    r2 = 1 - sum((vx_t - vx_p).^2) / sum((vx_t - mean(vx_t)).^2);
end



function [acf, lags] = my_autocorr(x, numLags)
    % Manually computes Autocorrelation Function (ACF)
    % x: input vector (residuals)
    % numLags: number of lags to compute
    
    N = length(x);
    x_mean = mean(x);
    var_x = var(x);
    
    acf = zeros(numLags + 1, 1);
    lags = 0:numLags;
    
    for k = 0:numLags
        % Covariance at lag k
        cov_k = sum((x(1:N-k) - x_mean) .* (x(1+k:N) - x_mean)) / N;
        % Normalize by variance
        acf(k+1) = cov_k / var_x;
    end
end