function psid_autotune()
% =========================================================================
%  EE 675: PSID AUTO-TUNING PIPELINE (CLEANED & VISUALIZATION-FOCUSED)
% -------------------------------------------------------------------------
%  Features:
%    1. Preprocessing (Removes silent channels, z-scores spikes)
%    2. Grid Search (Optimizes behaviorally-relevant state dim nx1 & lag)
%    3. Robust Linear Algebra (small ridge regularization)
%    4. Final Test Decoding with Kalman filter
%    5. Clear, slide-ready visualizations:
%         - R^2 heatmap over (nx1, lag)
%         - 2D velocity trajectories (true vs decoded)
%         - Time series (vx, vy)
%         - Latent dynamics (2D & 3D, colored by speed)
%         - Singular value spectrum and decoder weights
% =========================================================================

clc; clear; close all;

%% 1. SETTINGS
FILENAME  = '../data/indy_20160407_02.mat';
BIN_WIDTH = 0.050;                % 50 ms bins

% --- GRID SEARCH RANGES ---
NX_RANGE  = [2, 4, 6, 8, 10, 12, 15, 20];
LAG_RANGE = [5, 10, 15, 20];      % 5 bins=250ms, 20 bins=1s

% plotting style
LW = 1.5;          % default line width
FS = 12;           % default font size
SUBSAMPLE = 10;    % subsampling factor for trajectory / latent plots

%% 2. LOAD AND PREPROCESS
if ~isfile(FILENAME)
    error('File "%s" not found. Check your Current Folder.', FILENAME);
end
fprintf('Loading %s...\n', FILENAME);
data = load(FILENAME);

% --- Time Bins ---
edges     = data.t(1) : BIN_WIDTH : data.t(end);
t_centers = edges(1:end-1) + BIN_WIDTH/2;
num_bins  = length(t_centers);

% --- Build spike count matrix Y (channels x time) ---
[n_chans, n_units] = size(data.spikes);
Y = zeros(n_chans, num_bins);

for c = 1:n_chans
    spike_times = [];
    for u = 1:n_units
        if ~isempty(data.spikes{c,u})
            spike_times = [spike_times; data.spikes{c,u}];  %#ok<AGROW>
        end
    end
    Y(c, :) = histcounts(spike_times, edges);
end

% --- Remove silent channels (almost zero variance) ---
std_devs  = std(Y, 0, 2);
bad_chans = (std_devs < 1e-6);
if any(bad_chans)
    fprintf('Removing %d silent channels.\n', sum(bad_chans));
    Y(bad_chans, :) = [];
end

% --- Z-score neural data channel-wise ---
Y = zscore(Y, 0, 2);

% --- Kinematics: interpolate, differentiate to velocity, smooth ---
cursor_interp = interp1(data.t, data.cursor_pos, t_centers, ...
                        'linear', 'extrap');          % (T x 2)
vel = diff(cursor_interp) / BIN_WIDTH;               % (T-1 x 2)
vel = [vel; 0 0];                                    % pad to length T

% Smoothing strongly improves SNR & R^2
vel = smoothdata(vel, 1, 'gaussian', 5);

% Put kinematics as (dims x time)
Z = vel';

% --- Align lengths (just in case) ---
min_len   = min(size(Y,2), size(Z,2));
Y         = Y(:, 1:min_len);
Z         = Z(:, 1:min_len);
t_centers = t_centers(1:min_len);

%% 3. SPLIT DATA (Train / Val / Test)
% 60% train, 20% val, 20% test
idx_train = floor(0.60 * min_len);
idx_val   = floor(0.80 * min_len);

Y_train = Y(:, 1:idx_train);
Z_train = Z(:, 1:idx_train);

Y_val   = Y(:, idx_train+1:idx_val);
Z_val   = Z(:, idx_train+1:idx_val);

Y_test  = Y(:, idx_val+1:end);
Z_test  = Z(:, idx_val+1:end);
t_test  = t_centers(idx_val+1:end);

fprintf('Data split: Train=%d, Val=%d, Test=%d bins.\n', ...
        size(Y_train,2), size(Y_val,2), size(Y_test,2));

%% 4. HYPERPARAMETER GRID SEARCH
fprintf('\n--- Starting PSID Grid Search ---\n');
results = zeros(length(NX_RANGE), length(LAG_RANGE));  % mean R^2

total_iter = numel(results);
iter = 0;

for i = 1:length(NX_RANGE)
    for j = 1:length(LAG_RANGE)
        curr_nx  = NX_RANGE(i);
        curr_lag = LAG_RANGE(j);
        iter     = iter + 1;

        fprintf('[%d/%d] nx1=%d, lag=%d... ', ...
            iter, total_iter, curr_nx, curr_lag);

        try
            % PSID identification on TRAIN
            model_temp    = psid_learn_local(Y_train, Z_train, curr_nx, curr_lag);
            % small regularization on measurement noise for KF stability
            model_temp.R  = model_temp.R + 1e-4 * eye(size(model_temp.R));

            % Evaluate decoding on VALIDATION set
            [~, R2_val, ~] = run_kalman_local(model_temp, Y_val, Z_val);

            mean_R2      = mean(R2_val);
            results(i,j) = mean_R2;

            fprintf('Val R^2 = %.3f\n', mean_R2);
        catch ME
            fprintf('FAILED (%s)\n', ME.message);
            results(i,j) = NaN;
        end
    end
end

%% 5. SELECT BEST MODEL
results_clean = results;
results_clean(isnan(results_clean)) = -inf;

[max_val, max_idx] = max(results_clean(:));
[best_i, best_j]   = ind2sub(size(results_clean), max_idx);

best_nx  = NX_RANGE(best_i);
best_lag = LAG_RANGE(best_j);

fprintf('\n--- Best Configuration ---\n');
fprintf('Behaviorally-relevant state dim (nx1): %d\n', best_nx);
fprintf('History lag (bins):                  %d (%.0f ms)\n', ...
        best_lag, best_lag*BIN_WIDTH*1000);
fprintf('Validation mean R^2:                 %.3f\n', max_val);

%% 6. FINAL TRAINING ON TRAIN+VAL AND TESTING
fprintf('\nRetraining PSID on Train+Val with best hyperparameters...\n');
Y_combined = [Y_train, Y_val];
Z_combined = [Z_train, Z_val];

final_model    = psid_learn_local(Y_combined, Z_combined, best_nx, best_lag);
final_model.R  = final_model.R + 1e-4 * eye(size(final_model.R));

fprintf('Running final test decoding...\n');
[Z_hat, R2_test, CC_test, X_hat] = run_kalman_local(final_model, Y_test, Z_test);

fprintf('\n=== FINAL PSID TEST RESULTS ===\n');
fprintf('vx: R^2 = %.3f, CC = %.3f\n', R2_test(1), CC_test(1));
fprintf('vy: R^2 = %.3f, CC = %.3f\n', R2_test(2), CC_test(2));
fprintf('Mean R^2: %.3f\n', mean(R2_test));

%% 8. NEW EXPERIMENT: PSID vs PCA Comparison (The "Slide 15" Plot)
fprintf('\n--- Running PSID vs PCA Comparison ---\n');
dims_to_test = [2, 4, 6, 8, 10, 15, 20];
r2_psid = zeros(size(dims_to_test));
r2_pca  = zeros(size(dims_to_test));

% Use the combined Train+Val set for fairness
Y_c = [Y_train, Y_val];
Z_c = [Z_train, Z_val];

for k = 1:length(dims_to_test)
    nx = dims_to_test(k);
    
    % --- 1. Train PSID ---
    model_psid = psid_learn_local(Y_c, Z_c, nx, best_lag);
    [~, r2_p, ~] = run_kalman_local(model_psid, Y_test, Z_test);
    r2_psid(k) = mean(r2_p);
    
    % --- 2. Train PCA + Kalman (Baseline) ---
    % Reduce neural dimensionality using PCA
    [Coeff, Score, ~] = pca(Y_c');
    Y_pca_train = Score(:, 1:nx)';
    
    % Project test data using the SAME coefficients
    Y_test_centered = Y_test' - mean(Y_c', 1); % Center test data
    Y_pca_test = (Y_test_centered * Coeff(:, 1:nx))';
    
    % Train standard Kalman on PCA-reduced data
    % We reuse psid_learn logic but skip the projection step (essentially standard LDS)
    % A simple approximation is treating PCA states as "latent" states
    X_pca = Y_pca_train; 
    Xp = X_pca(:, 1:end-1); Xf = X_pca(:, 2:end);
    A_pca = (Xf * Xp') / (Xp * Xp' + 1e-6 * eye(nx));
    Z_aligned = Z_c(:, 1:end-1); % Align with Xp
    C_pca = (Z_aligned * Xp') / (Xp * Xp' + 1e-6 * eye(nx));
    
    % Run Filter on PCA Data
    % Simple Kalman prediction loop manually for PCA baseline
    x = zeros(nx, 1);
    Z_pca_dec = zeros(size(Z_test));
    for t = 1:size(Y_pca_test, 2)
        x = A_pca * x + 0.1 * (Y_pca_test(:,t) - x); % Simple observer update
        Z_pca_dec(:,t) = C_pca * x;
    end
    
    % Calc R2 for PCA
    res = sum((Z_test - Z_pca_dec).^2, 2);
    tot = sum((Z_test - mean(Z_test,2)).^2, 2);
    r2_pca(k) = mean(1 - res./tot);
    
    fprintf('Dim %d: PSID R2=%.3f | PCA R2=%.3f\n', nx, r2_psid(k), r2_pca(k));
end

% Plot the Comparison
figure('Color','w','Position',[100 100 600 400]);
plot(dims_to_test, r2_psid, '-o', 'LineWidth', 2, 'Color', 'g'); hold on;
plot(dims_to_test, r2_pca, '-s', 'LineWidth', 2, 'Color', 'b');
legend('PSID (Behavioral Subspace)', 'PCA (Neural Variance)');
xlabel('Latent State Dimension'); ylabel('Decoding R^2');
title('Efficiency of Latent Representations (Slide 15 Verification)');
grid on;


%% 9. DEPTH ANALYSIS: Decoding vs. Neural Self-Prediction (Slide 20/51)
fprintf('\n--- DEPTH ANALYSIS: PSID vs PCA Trade-off ---\n');

% We will compare the best PSID model against the PCA-Kalman model
% across dimensions 2 to 20.

dims = [2, 4, 6, 8, 10, 15, 20];
perf_psid = zeros(length(dims), 2); % [Decoding_R2, Neural_R2]
perf_pca  = zeros(length(dims), 2); % [Decoding_R2, Neural_R2]

Y_c = [Y_train, Y_val];
Z_c = [Z_train, Z_val];

for k = 1:length(dims)
    nx = dims(k);
    
    % --- PSID Evaluation ---
    model_p = psid_learn_local(Y_c, Z_c, nx, best_lag);
    [Z_hat_p, ~, ~, X_hat_p] = run_kalman_local(model_p, Y_test, Z_test);
    
    % 1. Decoding Performance (Behavior)
    res_z = sum((Z_test - Z_hat_p).^2, 2);
    tot_z = sum((Z_test - mean(Z_test,2)).^2, 2);
    perf_psid(k, 1) = mean(1 - res_z./tot_z);
    
    % 2. Neural Self-Prediction (Spikes)
    % Y_hat = Cy * x
    Y_hat_p = model_p.Cy * X_hat_p;
    res_y = sum((Y_test - Y_hat_p).^2, 2);
    tot_y = sum((Y_test - mean(Y_test,2)).^2, 2);
    perf_psid(k, 2) = mean(1 - res_y./tot_y);
    
    % --- PCA Evaluation ---
    [Coeff, Score, ~] = pca(Y_c');
    Y_pca_train = Score(:, 1:nx)';
    
    % Train standard linear regression for A and C_y (PCA equivalent of Kalman)
    Xp = Y_pca_train(:, 1:end-1); Xf = Y_pca_train(:, 2:end);
    A_pca = (Xf * Xp') / (Xp * Xp' + 1e-6*eye(nx));
    % C_y is just the PCA coefficients (inverse transform)
    Cy_pca = Coeff(:, 1:nx); 
    
    % Predict on Test
    Y_test_centered = Y_test - mean(Y_c, 2);
    Y_pca_test = (Y_test_centered' * Coeff(:, 1:nx))';
    
    % Decode Behavior (Ridge)
    W_dec = (Z_c * Y_pca_train') / (Y_pca_train * Y_pca_train' + 1e-6*eye(nx));
    Z_hat_pca = W_dec * Y_pca_test;
    
    res_z_pca = sum((Z_test - Z_hat_pca).^2, 2);
    perf_pca(k, 1) = mean(1 - res_z_pca./tot_z);
    
    % Reconstruct Neural (PCA reconstruction)
    Y_hat_pca = (Cy_pca * Y_pca_test) + mean(Y_c, 2);
    res_y_pca = sum((Y_test - Y_hat_pca).^2, 2);
    perf_pca(k, 2) = mean(1 - res_y_pca./tot_y);
    
    fprintf('Dim %d: PSID(Dec=%.2f, Neur=%.2f) | PCA(Dec=%.2f, Neur=%.2f)\n', ...
        nx, perf_psid(k,1), perf_psid(k,2), perf_pca(k,1), perf_pca(k,2));
end

% --- PLOT: The "Slide 20" Trade-off Curve ---
figure('Color','w','Position',[100 100 600 500]);
plot(perf_psid(:,2), perf_psid(:,1), '-o', 'Color', 'g', 'LineWidth', 2, 'MarkerFaceColor', 'g'); hold on;
plot(perf_pca(:,2), perf_pca(:,1), '-s', 'Color', 'm', 'LineWidth', 2, 'MarkerFaceColor', 'm');

% Annotate dimensions
text(perf_psid(1,2), perf_psid(1,1), [' n=' num2str(dims(1))], 'VerticalAlignment','bottom');
text(perf_psid(end,2), perf_psid(end,1), [' n=' num2str(dims(end))], 'VerticalAlignment','bottom');
text(perf_pca(end,2), perf_pca(end,1), [' n=' num2str(dims(end))], 'VerticalAlignment','top');

xlabel('Neural Self-Prediction (R^2)');
ylabel('Behavior Decoding (R^2)');
title('Behavioral Relevance vs. Neural Variance (Slide 20)');
legend('PSID', 'PCA (NDM equivalent)', 'Location', 'Best');
grid on; axis([0 0.6 0 0.7]);


%% 10. DEPTH ANALYSIS: Dynamics (Eigenvalues & Impulse Response)
fprintf('\n--- DEPTH ANALYSIS: Dynamics Characterization ---\n');
figure('Color','w','Position',[100 100 1000 400]);

% A. Eigenvalue Spectrum (The "Modes" of the system)
subplot(1,2,1);
eigs_A = eig(final_model.A);
theta = linspace(0, 2*pi, 100);
plot(cos(theta), sin(theta), 'k--'); hold on; % Unit circle
scatter(real(eigs_A), imag(eigs_A), 80, 'filled', 'r');
axis equal; grid on;
xlabel('Real'); ylabel('Imaginary');
title('Learned Dynamical Modes (Eigenvalues of A)');
text(-0.5, 0, sprintf('Max |eig|=%.4f', max(abs(eigs_A))));

% B. Impulse Response (Simulating a "Mental Push")
% How does velocity evolve if we impulse the latent state?
subplot(1,2,2);
T_impulse = 50; % 2.5 seconds
x_imp = zeros(final_model.nx1, T_impulse);
% Impulse the first behavioral mode (most dominant state)
x_imp(:,1) = final_model.A(:,1) * 1.0; 

for t = 2:T_impulse
    x_imp(:,t) = final_model.A * x_imp(:,t-1);
end
z_imp = final_model.Cz * x_imp; % Decoded velocity response

t_axis = (0:T_impulse-1) * BIN_WIDTH;
plot(t_axis, z_imp(1,:), 'b-', 'LineWidth', 2); hold on;
plot(t_axis, z_imp(2,:), 'r-', 'LineWidth', 2);
xlabel('Time (s)'); ylabel('Velocity Response');
legend('Vel X', 'Vel Y');
title('System Impulse Response (Behavioral Readout)');
grid on;

% 
% %% 11. DEPTH ANALYSIS: Generalization to Unseen Behavior (Slide 16)
% fprintf('\n--- DEPTH ANALYSIS: Generalization (Unseen Vy) ---\n');
% 
% % 1. Train PSID using ONLY Vx (Row 1 of Z)
% Z_train_x = Z_train(1, :); % Hide Vy
% model_gen = psid_learn_local(Y_train, Z_train_x, best_nx, best_lag);
% 
% % 2. Extract Latent States on Test Data
% % We use the model trained on Vx to filter states from Neural Data
% % Note: The model might have reduced nx1 internally, so we rely on its output size
% [~, ~, ~, X_test_gen] = run_kalman_local(model_gen, Y_test, Z_test(1,:));
% 
% % 3. Train a simple regressor to decode Vy from these "Vx-learned" states
% % Can we decode Vy using states that were only taught to care about Vx?
% split = floor(size(X_test_gen,2)/2);
% X_reg_train = X_test_gen(:, 1:split);
% Y_reg_train = Z_test(2, 1:split); % True Vy
% 
% % Calculate actual state dimension derived by the model
% actual_nx = size(X_reg_train, 1); 
% 
% % W_vy = Vy * X' * (X * X')^-1
% % FIX: Use actual_nx instead of best_nx for the identity matrix
% W_vy = (Y_reg_train * X_reg_train') / (X_reg_train * X_reg_train' + 1e-6*eye(actual_nx));
% 
% % 4. Test on second half
% X_reg_test = X_test_gen(:, split+1:end);
% Y_reg_true = Z_test(2, split+1:end);
% Y_reg_pred = W_vy * X_reg_test;
% 
% % Calc R2
% res = sum((Y_reg_true - Y_reg_pred).^2);
% tot = sum((Y_reg_true - mean(Y_reg_true)).^2);
% r2_gen = 1 - res/tot;
% 
% fprintf('Generalization R^2 (Train on Vx -> Predict Vy): %.3f\n', r2_gen);
% 
% % Plot
% figure('Color','w','Position',[100 100 600 300]);
% t_zoom = 1:min(200, length(Y_reg_true));
% plot(t_zoom*BIN_WIDTH, Y_reg_true(t_zoom), 'k', 'LineWidth', 1.5); hold on;
% plot(t_zoom*BIN_WIDTH, Y_reg_pred(t_zoom), 'g--', 'LineWidth', 1.5);
% legend('True Vy', 'Predicted from Vx-Manifold');
% title(sprintf('Generalization to Unseen Dimension (R^2 = %.2f)', r2_gen));
% xlabel('Time (s)'); ylabel('Velocity Y (cm/s)'); grid on;
% set(gca, 'FontSize', 12);



%% 7. VISUALIZATION (CLEAN, UNCLUTTERED FIGURES)

% ---------- Figure 1: Grid Search Heatmap ----------
figure('Color','w','Position',[100 100 600 450]);
imagesc(LAG_RANGE, NX_RANGE, results);
set(gca,'YDir','normal','FontSize',FS);
xlabel('History window (lag, bins)');
ylabel('Behavior state dimension n_{x1}');
title('PSID Hyperparameter Search (Validation R^2)');
cb = colorbar;
cb.Label.String = 'Mean validation R^2';

% ---------- Figure 2: 2D Velocity Trajectory ----------
figure('Color','w','Position',[750 100 600 450]);
idx = 1:SUBSAMPLE:size(Z_test,2);
plot(Z_test(1,idx), Z_test(2,idx), 'k-', 'LineWidth', LW); hold on;
plot(Z_hat(1,idx),  Z_hat(2,idx),  'r--', 'LineWidth', LW);
axis equal; grid on;
xlabel('v_x (cm/s)'); ylabel('v_y (cm/s)');
legend({'True','Decoded'}, 'Location','best');
title(sprintf('PSID Velocity Decoding (mean R^2 = %.3f)', mean(R2_test)));
set(gca,'FontSize',FS);

% ---------- Figure 3: Time Series (vx, vy) ----------
t_plot = t_test - t_test(1);  % start at 0

figure('Color','w','Position',[100 600 900 450]);

subplot(2,1,1);
plot(t_plot, Z_test(1,:), 'k', 'LineWidth', LW); hold on;
plot(t_plot, Z_hat(1,:), 'r--', 'LineWidth', LW);
grid on;
ylabel('v_x (cm/s)');
title(sprintf('X-Velocity | R^2 = %.3f, CC = %.3f', ...
      R2_test(1), CC_test(1)));
legend({'True','Decoded'}, 'Location','best');
set(gca,'FontSize',FS);

subplot(2,1,2);
plot(t_plot, Z_test(2,:), 'k', 'LineWidth', LW); hold on;
plot(t_plot, Z_hat(2,:), 'r--', 'LineWidth', LW);
grid on;
xlabel('Time (s)'); ylabel('v_y (cm/s)');
title(sprintf('Y-Velocity | R^2 = %.3f, CC = %.3f', ...
      R2_test(2), CC_test(2)));
legend({'True','Decoded'}, 'Location','best');
set(gca,'FontSize',FS);

% ---------- Figure 4: 3D Latent Dynamics (if >=3 states) ----------
if final_model.nx1 >= 3
    figure('Color','w','Position',[1050 600 600 450]);
    limit = size(Z_test,2);
    speed = sqrt(Z_test(1,1:limit).^2 + Z_test(2,1:limit).^2);
    idx   = 1:SUBSAMPLE:limit;

    scatter3(X_hat(1,idx), X_hat(2,idx), X_hat(3,idx), ...
             20, speed(idx), 'filled');
    grid on; axis square;
    xlabel('State 1'); ylabel('State 2'); zlabel('State 3');
    title('Latent Dynamics (Top 3 States, colored by speed)');
    c = colorbar; c.Label.String = 'Speed (cm/s)';
    colormap('jet');
    set(gca,'FontSize',FS);
end

% ---------- Figure 5: 2D Latent Dynamics (State 1 vs 2) ----------
if final_model.nx1 >= 2
    figure('Color','w','Position',[100 1080 600 450]);
    limit = size(Z_test,2);
    speed = sqrt(Z_test(1,1:limit).^2 + Z_test(2,1:limit).^2);
    idx   = 1:SUBSAMPLE:limit;

    scatter(X_hat(1,idx), X_hat(2,idx), 20, speed(idx), 'filled');
    grid on; axis square;
    xlabel('State 1'); ylabel('State 2');
    title('Latent Dynamics (State 1 vs State 2, colored by speed)');
    c = colorbar; c.Label.String = 'Speed (cm/s)';
    colormap('jet');
    set(gca,'FontSize',FS);
end

% ---------- Figure 6: Singular Spectrum & Decoder Weights ----------
if isfield(final_model, 'singular_values')
    figure('Color','w','Position',[750 1080 900 350]);

    % A) Singular values (behaviorally-relevant subspace energy)
    subplot(1,3,1);
    sv = final_model.singular_values;
    stem(1:length(sv), sv, 'filled','LineWidth',LW);
    grid on;
    xlabel('Component index');
    ylabel('Singular value');
    title('Behavior-relevant spectrum');
    set(gca,'FontSize',FS);

    % B) Decoder weights to v_x
    subplot(1,3,2);
    bar(final_model.Cz(1,:), 'FaceColor',[0.3 0.3 0.9]);
    grid on;
    xlabel('State index'); ylabel('Weight');
    title('Decoder weights \rightarrow v_x');
    set(gca,'FontSize',FS);

    % C) Decoder weights to v_y
    subplot(1,3,3);
    bar(final_model.Cz(2,:), 'FaceColor',[0.9 0.3 0.3]);
    grid on;
    xlabel('State index'); ylabel('Weight');
    title('Decoder weights \rightarrow v_y');
    set(gca,'FontSize',FS);
end

end % ===== end of main function ===========================================


%% ========================================================================
%  LOCAL FUNCTIONS
% =========================================================================

function model = psid_learn_local(Y, Z, nx1, i)
% PSID_LEARN_LOCAL
%   Minimal PSID implementation for behaviorally-relevant states.
%   Y : neural data  (C x T)
%   Z : kinematics   (p x T)
%   nx1 : desired dimension of behaviorally-relevant subspace
%   i   : history window (lag) in bins

    [C, T] = size(Y);
    [p, ~] = size(Z);
    N      = T - 2*i + 1;

    % Build past neural Hankel Y_p and future behavior Hankel Z_f
    Yp = zeros(C*i, N);
    Zf = zeros(p*i, N);

    for k = 1:N
        y_block      = Y(:, k : k+i-1);
        Yp(:, k)     = y_block(:);

        z_block      = Z(:, k+1 : k+i);
        Zf(:, k)     = z_block(:);
    end

    % --- 1. Project future behavior onto past neural (PSID core step) ---
    SigmaYp = Yp * Yp.';
    regY    = 1e-6 * trace(SigmaYp) / size(SigmaYp,1);   % small ridge

    Beta = (Zf * Yp.') / (SigmaYp + regY * eye(size(SigmaYp)));
    Proj = Beta * Yp;    % projection of future behavior onto past neural

    % Ensure nx1 does not exceed rank
    [U, S, V] = svd(Proj, 'econ');
    max_states = min(size(U,2), size(S,1));
    nx1        = min(nx1, max_states);

    U1 = U(:,1:nx1);
    S1 = S(1:nx1,1:nx1);
    V1 = V(:,1:nx1);

    % State sequence X (nx1 x N)
    X = sqrt(S1) * V1.';

    % --- 2. System matrices (A, Cy, Cz) via regression ---
    Xp = X(:,1:end-1);
    Xf = X(:,2:end);

    SigmaXp = Xp * Xp.';
    regA    = 1e-6 * trace(SigmaXp) / size(SigmaXp,1);
    A       = (Xf * Xp.') / (SigmaXp + regA * eye(size(SigmaXp)));

    % Align Y and Z with state sequence X
    t_idx     = (1:N) + (i - 1);
    Y_aligned = Y(:, t_idx);
    Z_aligned = Z(:, t_idx);

    SigmaX = X * X.';
    regC   = 1e-6 * trace(SigmaX) / size(SigmaX,1);
    denom  = (SigmaX + regC * eye(size(SigmaX)));

    Cy = (Y_aligned * X.') / denom;
    Cz = (Z_aligned * X.') / denom;

    % --- 3. Noise covariances Q, R ---
    Q = cov((Xf - A * Xp).');             % process noise
    R = cov((Y_aligned - Cy * X).');      % measurement noise

    % --- 4. Pack model ---
    model.A               = A;
    model.Cy              = Cy;
    model.Cz              = Cz;
    model.Q               = Q;
    model.R               = R;
    model.nx1             = nx1;
    model.singular_values = diag(S1);     % for spectrum plot
end


function [Z_hat, R2, CC, X_hat] = run_kalman_local(model, Y_test, Z_test)
% RUN_KALMAN_LOCAL
%   Standard Kalman filter using PSID-identified model.
%
%   Returns:
%     Z_hat : decoded kinematics (p x T)
%     R2    : R^2 per kinematic dimension
%     CC    : correlation coefficient per dimension
%     X_hat : filtered latent state sequence (nx x T)

    [~, T] = size(Y_test);
    nx     = model.nx1;

    % initial state and covariance
    x = zeros(nx,1);
    P = eye(nx);

    p     = size(model.Cz,1);
    Z_hat = zeros(p, T);
    X_hat = zeros(nx, T);

    % symmetrize noise covariances for numerical stability
    Q = (model.Q + model.Q.') / 2;
    R = (model.R + model.R.') / 2;

    for t = 1:T
        % ----- Prediction -----
        x_pred = model.A * x;
        P_pred = model.A * P * model.A.' + Q;

        % ----- Update using neural observation -----
        y_err = Y_test(:,t) - model.Cy * x_pred;
        S     = model.Cy * P_pred * model.Cy.' + R;
        S     = S + 1e-6 * eye(size(S));      % small jitter

        K = (P_pred * model.Cy.') / S;        % Kalman gain

        x = x_pred + K * y_err;
        P = P_pred - K * model.Cy * P_pred;

        % store decoded behavior and state
        Z_hat(:,t) = model.Cz * x;
        X_hat(:,t) = x;
    end

    % ----- Compute R^2 and correlation coefficients -----
    D  = size(Z_test,1);
    R2 = zeros(D,1);
    CC = zeros(D,1);

    for d = 1:D
        res = sum((Z_test(d,:) - Z_hat(d,:)).^2);
        tot = sum((Z_test(d,:) - mean(Z_test(d,:))).^2);
        R2(d) = 1 - res/tot;

        C      = corrcoef(Z_test(d,:), Z_hat(d,:));
        CC(d)  = C(1,2);
    end
end
