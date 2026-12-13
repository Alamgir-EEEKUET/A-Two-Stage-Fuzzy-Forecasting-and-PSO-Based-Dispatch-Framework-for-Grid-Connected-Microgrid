%% fcm_tsk_pso_de_EV_V2G_multiday_FFNN_LSTM_V3.m
% Two-stage EMS for a grid-connected microgrid with PV, BESS and one V2G EV.
%   Stage A) DIRECT multi-horizon dimension-robust fuzzy TSK forecasters
%            (HTSK; 72 models: PV, load, price x 24 horizons). Antecedents:
%            output-augmented FCM on all 126 inputs, Gaussian MFs from the
%            fuzzy partition; firing = geometric mean of the memberships,
%            w_r = exp(-D_r/(2d)), which avoids the collapse of the product
%            T-norm in high dimension (V2 diagnostic); ridge-WLS consequents.
%            Benchmarks: persistence, seasonal persistence, FFNN, LSTM and a
%            ridge linear model on the same inputs (B5).
% V3 changes vs V2: HTSK Stage A (K in {2..5}, lambda in 1e-8..1e5, selected
% on validation, refit on train+val; identical to stageA_htsk_select.m),
% ridge benchmark B5 and ridge-driven dispatch, price enhancement disabled,
% firing diagnostics and rule-by-hour table archived, cited cost parameters.
%   Stage B) PSO dispatch (DE as comparator) of BESS power and EV
%            charge/discharge on the Stage-A forecasts, with SoC repair.
% V2 (rerun batch): monthly-prorated demand charge + sweep, ex-post
% settlement, oracle and persistence-driven dispatch, equal-budget PSO/DE
% and standard DE, no-V2G and repair-off ablations, capital-consistent
% degradation, validation-selected price enhancement, all test days,
% FFNN/LSTM refit on train+val, CPU LSTM, corrected seasonal persistence,
% archive of all test-window forecasts for per-horizon DM tests.
% Statistics and tables: analyze_rerun_results_V3.m.

clear; clc; close all;

%diary on
%% --------------------------
% User settings / hyperparams
% --------------------------
% Run-location safe CSV loading:
% Put this .m file and Microgrid_with_EV.csv in the same folder, or run
% the script from the folder containing the CSV. This avoids hard-coded
% Windows paths and makes the code portable.
script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    script_dir = pwd;
end
CSV_FILE = fullfile(script_dir, "Microgrid_with_EV.csv");
if ~isfile(CSV_FILE)
    CSV_FILE = "Microgrid_with_EV.csv";
end

% V2: console log and results archive
LOG_FILE    = fullfile(script_dir, 'result_log_V3.txt');
RESULTS_MAT = fullfile(script_dir, 'rerun_results_V3.mat');
if exist(LOG_FILE, 'file'), delete(LOG_FILE); end
diary(LOG_FILE);
fprintf('%s run on: %s\n', mfilename, char(datetime('now')));

PRED_HORIZON = 24;
LAGS = 24;

TRAIN_FRAC = 0.70;
VAL_FRAC   = 0.15;
TEST_FRAC  = 0.15;

CANDIDATE_CLUSTERS = [2 3 4 5];   % V3

% Ridge-regularized TSK consequent candidates (selected on validation data)
TSK_RIDGE_LAMBDAS = 10.^(-8:5);   % V3: widened (V2 grid edge was selected)

% FCM params
FCM_M = 2.0;
FCM_MAXITER = 200;
FCM_TOL = 1e-5;

% FFNN benchmark params (custom MATLAB implementation; no Neural Network Toolbox needed)
% The FFNN uses the SAME lagged input vector as FCM-TSK and predicts the
% same 24-h multi-output targets: PV, Load, and Price. EV charging/discharging
% remain optimization variables, not forecasting outputs.
RUN_FFNN_BENCHMARK = true;
FFNN_HIDDEN_SIZES = [64 32];
FFNN_EPOCHS = 250;
FFNN_BATCH_SIZE = 256;
FFNN_LEARN_RATE = 1e-3;
FFNN_L2 = 1e-5;
FFNN_PATIENCE = 30;
FFNN_SEED = 2027;
FFNN_VERBOSE = true;

% LSTM benchmark params (requires Deep Learning Toolbox)
% Uses the same 24-h lag information as FCM-TSK/FFNN, rearranged as a
% multivariate sequence. Calendar features are repeated at every time step.
RUN_LSTM_BENCHMARK = true;
LSTM_NUM_HIDDEN = 32;       % smaller network generalizes better on ~6k sequences
LSTM_FC_HIDDEN = 16;         % compact nonlinear readout
LSTM_EPOCHS = 120;
LSTM_MINIBATCH_SIZE = 64;
LSTM_LEARN_RATE = 5e-4;
LSTM_L2 = 1e-4;              % stronger regularization than the first LSTM version
LSTM_PATIENCE = 12;
LSTM_SEED = 2028;
LSTM_VERBOSE = true;
LSTM_EXEC_ENV = 'cpu';      % V2 (D4): CPU training is bit-reproducible

% PSO params
% FIX #1: swarm size and iteration budget increased for this ~72-dim
% problem (3 x PRED_HORIZON decision variables) to reduce run-to-run
% variance. Inertia weight now decays linearly inside custom_pso.
SWARM_SIZE = 150;        % 72-dim BESS+EV problem
PSO_MAXITER = 400;       % keep same budget for fair comparison
W_INERTIA = 0.85;        % w_max; custom_pso decays to 0.4*w_max
C1 = 1.7;
C2 = 1.7;
VEL_CLAMP_FACTOR = 0.25;  % fraction of each variable range; EV needs vector clamp

% V2 (D7): equal evaluation budget. PSO and DE both run the full
% iteration/generation cap with no early stopping, i.e.
% SWARM_SIZE*(PSO_MAXITER+1) evaluations, then the identical local polish.
PSO_PATIENCE = Inf;      % V1: 60
DE_PATIENCE  = Inf;      % V1: 150
RUN_DE_STANDARD = true;  % classic DE/rand/1/bin: fixed F, synchronous update
DE_STD_F = 0.5;          % Storn & Price default

% FIX #1/#2: multi-run validation protocol settings
N_VALIDATION_RUNS = 20;
SEED_BASE = 1000;        % deterministic; matched across strategies for paired comparison

% --------------------------
% Multi-day evaluation settings
% --------------------------
% V2 (D7): every midnight-start test day is evaluated (55 days).
RUN_MULTIDAY_EVALUATION = true;
MULTIDAY_USE_ALL_DAYS = true;
MULTIDAY_N_DAYS = 20;        % used only when MULTIDAY_USE_ALL_DAYS = false
MULTIDAY_N_RUNS = 10;        % runs/day/algorithm
MULTIDAY_INCLUDE_DE = true;
MULTIDAY_DAY_SELECTION = "evenly";
MULTIDAY_SAVE_CSV = true;
MULTIDAY_PARFOR_WORKERS = 0; % 0 = serial; set to the core count if Parallel Computing Toolbox is installed

% V2 experiment switches
RUN_S3A_NO_V2G       = true;  % D7: V2G ablation (smart charging, no discharge)
RUN_REPAIR_OFF       = true;  % D7: penalty-only constraint handling
RUN_ORACLE_DISPATCH  = true;  % D2: perfect-forecast dispatch
RUN_PERSIST_DISPATCH = true;  % D2: seasonal-persistence-driven dispatch
RUN_RIDGE_DISPATCH   = true;  % V3: ridge (B5)-driven dispatch (fuzzy vs linear in cost terms)
RUN_RHO_SWEEP        = true;  % D1: demand-charge sweep
SWEEP_N_RUNS         = 5;     % PSO runs per day per sweep value
REPAIR_OFF_PENALTY   = 100;   % $/kWh of SoC-bound or time-window violation (repair-off ablation)
RUN_SINGLE_DAY_DM    = false; % D5: single-day DM dropped; per-horizon DM is in analyze_rerun_results_V3.m

% Battery/grid params
% V2G-emphasis scenario: reduce stationary BESS dominance so EV flexibility is visible.
% This is suitable when the paper wants to demonstrate meaningful EV/V2G participation.
Pmax = 1.5;      % kW (max BESS charge/discharge power; reduced from 2.0)
Ecap = 4.0;      % kWh (BESS capacity; reduced from 5.0)
SoC0 = 0.50;
SoC_min = 0.25;
SoC_max = 0.90;
eta_ch = 0.95;
eta_dis = 0.95;
dt = 1.0;        % hour

% PV capacity (from data analysis - peak around 1.6 kW)
PV_CAPACITY = 1.8;  % kW (slightly above historical max of ~1.6 kW)

% Demand charge rate (residential = $2/kW, commercial = $8/kW)
% Commercial/office demand-charge scenario to make V2G peak shaving economically meaningful.
% V2 (D1): headline demand charge = monthly tariff prorated per day.
DEMAND_RATE_MONTH = 15.0;                        % $/kW-month; NREL/CEG 2017 demand-charge survey
demand_charge_rate = DEMAND_RATE_MONTH / 30;     % $/kW-day (headline)
RHO_SWEEP = unique([0, demand_charge_rate, 20/30, 51.25/30, 2.5, 5.0]);   % $/kW-day ($20, $51.25/kW-month: NREL/CEG 2017)

% V2 (D7): capital-consistent degradation costs ($ per equivalent full cycle)
BESS_CAPEX_PER_KWH   = 500;    % $/kWh installed (V1 value)
BESS_CYCLE_LIFE      = 2800;   % EFC; Powerwall 2 warranty 37.8 MWh / 13.5 kWh
EV_PACK_COST_PER_KWH = 97;     % $/kWh; BNEF 2024 BEV pack average
EV_CYCLE_LIFE        = 3000;   % EFC; ASSUMPTION - cite before submission
BESS_DEG_PER_CYCLE   = BESS_CAPEX_PER_KWH * Ecap / BESS_CYCLE_LIFE;   % V1: 0.05
BESS_DOD_COST        = 0.02;   % V1 value

% Publication-safety switches
% Price enhancement is applied as a fixed deterministic rule. Do NOT choose
% between original/enhanced forecasts using test-day actual values.
USE_LOAD_ADAPTIVE_PRICE_ENHANCEMENT = false;   % V3: disabled (V2: worse test MAE for all models)
% V2 (D7): enhancement parameters selected on the VALIDATION set with the
% train-only models; the identity rule (all multipliers 1) is in the grid.
PE_SELECT_ON_VALIDATION = true;
PE_GRID = struct('load_thr', [3.0 3.25 3.5 3.75 4.0], 'lvl_mult', [1.00 1.025 1.05 1.075 1.10], ...
                 'ramp_thr', [0.2 0.3 0.4], 'up_mult', [1.00 1.03 1.05], 'dn_mult', [0.95 0.97 1.00]);

% Check if file exists
if ~isfile(CSV_FILE)
    error('CSV file "%s" not found. Put it in working dir or set path.', CSV_FILE);
end

%% --------------------------
% 1) Load CSV and detect columns
% --------------------------
T = readtable(CSV_FILE);
cols = string(T.Properties.VariableNames);
disp("CSV columns found:");
disp(cols.');

TS_col    = detect_col(cols, ["Timestamp","timestamp","time","date"], T);
PV_col    = detect_col(cols, ["PV","pv","solar"], T);
Load_col  = detect_col(cols, ["Load","load","demand"], T);
Price_col = detect_col(cols, ["Price","price","tariff"], T);
SoC_col   = detect_col(cols, ["SoC","soc","stateofcharge"], T);

ts = T.(TS_col);
if ~isdatetime(ts)
    % The provided Microgrid_with_EV.csv uses strings such as
    % 01/01/2012 00:00, so parse this explicitly first. Fall back to
    % MATLAB auto-detection for other timestamp formats.
    try
        ts = datetime(ts, 'InputFormat','MM/dd/yyyy HH:mm', ...
            'Format','yyyy-MM-dd HH:mm:ss');
    catch
        try
            ts = datetime(ts, 'Format','yyyy-MM-dd HH:mm:ss');
        catch
            error("Timestamp column could not be parsed. Expected e.g. 01/01/2012 00:00.");
        end
    end
end
if all(isnat(ts))
    error("Timestamp column could not be parsed.");
end

PV_hist    = double(T.(PV_col));
Load_hist  = double(T.(Load_col));
Price_hist = double(T.(Price_col));
SoC_hist   = double(T.(SoC_col));

EV_Charging_hist = double(T.EV_Charging_kW);
EV_Discharging_hist = double(T.EV_Discharging_kW);
EV_SoC_hist = double(T.EV_SoC);
Vehicle_Count_hist = double(T.Vehicle_Count);

%% EV Parameters - Single V2G-Enabled Electric Vehicle
EV_params = struct();
EV_params.EV_capacity_total = 40;      % kWh

% Correct EV-mobility scenario:
% The EV is no longer an optional battery. It arrives with a low SoC and
% must leave with a higher driver-required SoC. Therefore every strategy
% must serve the EV charging demand. Optimization decides WHEN to charge
% and whether limited V2G is economically useful.
EV_params.EV_SoC0 = 0.35;              % EV arrival SoC = 35%
EV_params.EV_final_soc_req = 0.70;     % EV departure requirement = 70%
EV_params.ev_terminal_shortage_cost = 200.0;  % strong $/kWh penalty for unmet departure energy

EV_params.EV_SoC_min = 0.20;
EV_params.EV_SoC_max = 0.95;
EV_params.eta_ev_ch = 0.92;
EV_params.eta_ev_dis = 0.92;
EV_params.P_ev_max = 7.2;
EV_params.vehicle_count = 1;
EV_params.ev_degradation_cost = EV_PACK_COST_PER_KWH * EV_params.EV_capacity_total / EV_CYCLE_LIFE;  % V2: $/EFC (V1: 0.005)
EV_params.mode_change_cost = 0.005;    % small cost; avoid suppressing useful V2G
EV_params.max_net_discharge_frac = 0.20;  % max net V2G discharge beyond daily charging, as fraction of EV capacity

% V2G-service case: the EV is assumed to be enrolled in a peak-support
% program. It must deliver a small amount of V2G energy during evening peak
% hours while still satisfying the departure SoC requirement. Without this
% service requirement, the economically optimal solution may be zero V2G,
% because discharge must later be replaced with lossy charging.
EV_params.v2g_required_energy = 2.0;       % kWh required V2G energy in peak window
EV_params.v2g_requirement_weight = 30.0;   % penalty weight for unmet V2G service
EV_params.v2g_overdelivery_weight = 10.0;  % penalty for excessive V2G beyond service target
EV_params.v2g_overdelivery_margin = 1.25;  % allow up to 125% of target before over-delivery penalty
EV_params.v2g_allowed_hours = 17:21;       % clock hours where V2G is allowed
EV_params.no_charge_hours = 17:21;         % prevent EV charging during peak-price hours
EV_params.P_ev_ch_max = 3.6;               % practical AC charging limit (kW)
EV_params.P_ev_dis_max = 3.6;              % practical V2G discharge limit (kW)
EV_params.horizon_start_hour = 0;          % overwritten after t0 is selected

N = numel(PV_hist);
if ~(numel(Load_hist)==N && numel(Price_hist)==N && numel(SoC_hist)==N && numel(ts)==N)
    error("CSV columns have inconsistent lengths.");
end

if mean(PV_hist,'omitnan') > 100
    PV_hist = PV_hist / 1000.0;
    disp("Converted PV from W to kW");
end
if mean(Load_hist,'omitnan') > 100
    Load_hist = Load_hist / 1000.0;
    disp("Converted Load from W to kW");
end
if mean(Price_hist,'omitnan') > 10
    Price_hist = Price_hist / 100.0;
    disp("Adjusted Price scaling");
end

PV_hist    = max(0.0, PV_hist);
Load_hist  = max(0.0, Load_hist);
Price_hist = max(0.0, Price_hist);

EV_Charging_hist    = max(0.0, EV_Charging_hist);
EV_Discharging_hist = max(0.0, EV_Discharging_hist);
EV_Charging_hist    = min(EV_Charging_hist, EV_params.P_ev_max * EV_params.vehicle_count);
EV_Discharging_hist = min(EV_Discharging_hist, EV_params.P_ev_max * EV_params.vehicle_count);
EV_SoC_hist         = min(max(EV_SoC_hist, EV_params.EV_SoC_min), EV_params.EV_SoC_max);
Vehicle_Count_hist  = max(0.0, Vehicle_Count_hist);

fprintf("Total samples: %d\n", N);
fprintf("PV range: [%.3f, %.3f] kW\n", min(PV_hist), max(PV_hist));
fprintf("Load range: [%.3f, %.3f] kW\n", min(Load_hist), max(Load_hist));
fprintf("Price range: [%.3f, %.3f] $\n", min(Price_hist), max(Price_hist));

%% --------------------------
% 2) Enhanced calendar features
% --------------------------
cal_all = enhanced_calendar_features(ts);
fprintf('Calendar features count: %d\n', size(cal_all, 2));
if size(cal_all, 2) ~= 6
    warning('Calendar features has %d dimensions, expected 6', size(cal_all, 2));
end
n_cal_feat = size(cal_all, 2);
hod_all = hour(ts);   % V2: clock hour of every sample

%% --------------------------
% 3) Build lagged supervised dataset (INCLUDING EV features)
% --------------------------
X_list = [];
Y_pv = [];
Y_load = [];
Y_price = [];
Y_ev_ch = [];
Y_ev_dis = [];
t_target = [];

fprintf("\nBuilding lagged dataset with LAGS=%d...\n", LAGS);
expected_features = LAGS * 5 + n_cal_feat;
fprintf('Expected features per sample: %d\n', expected_features);

for t = LAGS:(N-PRED_HORIZON)
    pv_lag    = PV_hist(t-LAGS+1:t)';
    load_lag  = Load_hist(t-LAGS+1:t)';
    price_lag = Price_hist(t-LAGS+1:t)';
    ev_soc_lag = EV_SoC_hist(t-LAGS+1:t)';
    vehicle_lag = Vehicle_Count_hist(t-LAGS+1:t)';

    cal_feat = cal_all(t+1, :);

    x_tr = [pv_lag, load_lag, price_lag, ev_soc_lag, vehicle_lag, cal_feat];

    if t == LAGS
        fprintf('Sample feature vector size: %d (should be %d)\n', length(x_tr), expected_features);
        if length(x_tr) ~= expected_features
            error('Feature size mismatch! Got %d, expected %d', length(x_tr), expected_features);
        end
    end

    X_list = [X_list; x_tr];
    Y_pv    = [Y_pv;    PV_hist(t+1 : t+PRED_HORIZON).'];
    Y_load  = [Y_load;  Load_hist(t+1 : t+PRED_HORIZON).'];
    Y_price = [Y_price; Price_hist(t+1 : t+PRED_HORIZON).'];
    Y_ev_ch = [Y_ev_ch; EV_Charging_hist(t+1 : t+PRED_HORIZON).'];
    Y_ev_dis = [Y_ev_dis; EV_Discharging_hist(t+1 : t+PRED_HORIZON).'];
    t_target = [t_target; (t+1)];
end

X_all = double(X_list);
M = size(X_all, 1);
fprintf("Lagged samples: %d (each with %d features)\n", M, size(X_all,2));

%% --------------------------
% 4) Chronological Train/Val/Test split
% --------------------------
idx_train_end = floor(TRAIN_FRAC * M);
idx_val_end   = idx_train_end + floor(VAL_FRAC * M);

idx_train = (1:idx_train_end).';
idx_val   = (idx_train_end+1:idx_val_end).';
idx_test  = (idx_val_end+1:M).';

fprintf("\nSplit summary:\n");
fprintf("  Train: %d samples (%.1f%%)\n", numel(idx_train), 100*numel(idx_train)/M);
fprintf("  Val:   %d samples (%.1f%%)\n", numel(idx_val), 100*numel(idx_val)/M);
fprintf("  Test:  %d samples (%.1f%%)\n", numel(idx_test), 100*numel(idx_test)/M);

X_train = X_all(idx_train,:);
X_val   = X_all(idx_val,:);
X_test  = X_all(idx_test,:);

%% --------------------------
% 5) Normalize inputs
% --------------------------
mu = mean(X_train, 1);
sd = std(X_train, 0, 1) + 1e-12;
mu = mu(:)';
sd = sd(:)';

fprintf('\n=== Normalization Info ===\n');
fprintf('Number of features in training: %d\n', size(X_train, 2));
fprintf('mu size: %d, sd size: %d\n', length(mu), length(sd));

normalize = @(X) (X - mu) ./ sd;

X_train_n = normalize(X_train);
X_val_n   = normalize(X_val);
X_test_n  = normalize(X_test);

Ypv_train = Y_pv(idx_train,:);    Ypv_val = Y_pv(idx_val,:);    Ypv_test = Y_pv(idx_test,:);
Yld_train = Y_load(idx_train,:);  Yld_val = Y_load(idx_val,:);  Yld_test = Y_load(idx_test,:);
Ypr_train = Y_price(idx_train,:); Ypr_val = Y_price(idx_val,:); Ypr_test = Y_price(idx_test,:);

%% --------------------------
% 6) Train models (PV, Load, Price only - NO EV forecasting)
% --------------------------
fprintf('\n============================================================\n');
fprintf('Stage A: Training forecasters (PV, Load, Price only)\n');
fprintf('============================================================\n');

fprintf('\n=== Multi-horizon training ===\n');

% V3: dimension-robust fuzzy TSK (HTSK) identification. Same procedure and
% code path as stageA_htsk_select.m: for each variable and horizon, K in
% CANDIDATE_CLUSTERS and lambda in TSK_RIDGE_LAMBDAS are selected on the
% validation MSE (log domain for PV) with train-only fits; the selected
% (K*, lambda*) model is then re-identified on train+validation. The ridge
% benchmark B5 (K = 1) is selected and refitted the same way.
X_all_n = normalize(X_all);
idx_tv = [idx_train; idx_val];
fprintf('\n=== HTSK identification (K %s, lambda 1e%d..1e%d) ===\n', mat2str(CANDIDATE_CLUSTERS), ...
    round(log10(min(TSK_RIDGE_LAMBDAS))), round(log10(max(TSK_RIDGE_LAMBDAS))));
[pv_final_all, pv_ridge_all] = train_multi_horizon_htsk(X_train_n, log(Ypv_train+0.05), X_val_n, log(Ypv_val+0.05), ...
    X_all_n(idx_tv,:), log(Y_pv(idx_tv,:)+0.05), CANDIDATE_CLUSTERS, TSK_RIDGE_LAMBDAS, FCM_M, FCM_MAXITER, FCM_TOL);
[load_final_all, load_ridge_all] = train_multi_horizon_htsk(X_train_n, Yld_train, X_val_n, Yld_val, ...
    X_all_n(idx_tv,:), Y_load(idx_tv,:), CANDIDATE_CLUSTERS, TSK_RIDGE_LAMBDAS, FCM_M, FCM_MAXITER, FCM_TOL);
[price_final_all, price_ridge_all] = train_multi_horizon_htsk(X_train_n, Ypr_train, X_val_n, Ypr_val, ...
    X_all_n(idx_tv,:), Y_price(idx_tv,:), CANDIDATE_CLUSTERS, TSK_RIDGE_LAMBDAS, FCM_M, FCM_MAXITER, FCM_TOL);
pv_model_all = pv_final_all; load_model_all = load_final_all; price_model_all = price_final_all;  % legacy names

pv_k_selected    = cellfun(@(mh) mh.k_requested, pv_final_all);
load_k_selected  = cellfun(@(mh) mh.k_requested, load_final_all);
price_k_selected = cellfun(@(mh) mh.k_requested, price_final_all);
pv_lambda_selected    = cellfun(@(mh) mh.lambda, pv_final_all);
load_lambda_selected  = cellfun(@(mh) mh.lambda, load_final_all);
price_lambda_selected = cellfun(@(mh) mh.lambda, price_final_all);
pv_keff    = cellfun(@(mh) mh.k, pv_final_all);    pv_nmerged    = cellfun(@(mh) mh.n_merged, pv_final_all);
load_keff  = cellfun(@(mh) mh.k, load_final_all);  load_nmerged  = cellfun(@(mh) mh.n_merged, load_final_all);
price_keff = cellfun(@(mh) mh.k, price_final_all); price_nmerged = cellfun(@(mh) mh.n_merged, price_final_all);
pv_ridge_lambda    = cellfun(@(mh) mh.lambda, pv_ridge_all);
load_ridge_lambda  = cellfun(@(mh) mh.lambda, load_ridge_all);
price_ridge_lambda = cellfun(@(mh) mh.lambda, price_ridge_all);
htsk_valmse  = [cellfun(@(mh) mh.val_mse, pv_final_all(:)).'; cellfun(@(mh) mh.val_mse, load_final_all(:)).'; cellfun(@(mh) mh.val_mse, price_final_all(:)).'];
ridge_valmse = [cellfun(@(mh) mh.val_mse, pv_ridge_all(:)).'; cellfun(@(mh) mh.val_mse, load_ridge_all(:)).'; cellfun(@(mh) mh.val_mse, price_ridge_all(:)).'];

fprintf('  PV requested clusters per horizon:    %s\n', mat2str(pv_k_selected(:).'));
fprintf('  Load requested clusters per horizon:  %s\n', mat2str(load_k_selected(:).'));
fprintf('  Price requested clusters per horizon: %s\n', mat2str(price_k_selected(:).'));
fprintf('  PV effective rules K_eff per horizon:    %s\n', mat2str(pv_keff(:).'));
fprintf('  Load effective rules K_eff per horizon:  %s\n', mat2str(load_keff(:).'));
fprintf('  Price effective rules K_eff per horizon: %s\n', mat2str(price_keff(:).'));
fprintf('  PV HTSK lambda per horizon:    %s\n', mat2str(pv_lambda_selected(:).'));
fprintf('  Load HTSK lambda per horizon:  %s\n', mat2str(load_lambda_selected(:).'));
fprintf('  Price HTSK lambda per horizon: %s\n', mat2str(price_lambda_selected(:).'));
fprintf('  Ridge (B5) lambda PV/Load/Price: %s / %s / %s\n', mat2str(pv_ridge_lambda(:).'), ...
    mat2str(load_ridge_lambda(:).'), mat2str(price_ridge_lambda(:).'));
fprintf('  Mean validation MSE HTSK vs ridge (PV log domain): PV %.6g/%.6g, Load %.6g/%.6g, Price %.6g/%.6g\n', ...
    mean(htsk_valmse(1,:)), mean(ridge_valmse(1,:)), mean(htsk_valmse(2,:)), mean(ridge_valmse(2,:)), ...
    mean(htsk_valmse(3,:)), mean(ridge_valmse(3,:)));
% Reproducibility check against the Stage-A selection run, if present
chk_file = fullfile(script_dir, 'stageA_htsk_models.mat');
if isfile(chk_file)
    CHK = load(chk_file, 'HTSK');
    dmax = 0;
    for h = 1:PRED_HORIZON
        dmax = max([dmax, max(abs(CHK.HTSK.PV{h}.a(:) - pv_final_all{h}.a(:))), ...
            max(abs(CHK.HTSK.Load{h}.a(:) - load_final_all{h}.a(:))), max(abs(CHK.HTSK.Price{h}.a(:) - price_final_all{h}.a(:)))]);
    end
    fprintf('  Reproducibility vs stageA_htsk_models.mat: max |delta consequent| = %.3g\n', dmax);
end

% V2 (D7): select the price-enhancement parameters on the validation set,
% using the train-only (selection-stage) load and price models.
LOAD_PLAUSIBLE_MAX  = 3 * max(Load_hist);
PRICE_PLAUSIBLE_MAX = 3 * max(Price_hist);
% V3: price enhancement disabled (V2: validation-selected rule worsened
% test-window MAE for FCM-TSK, FFNN and LSTM). Defaults kept for archiving.
PE = default_price_enhancement(); pe_table = [];
pe_val_mae_raw = NaN; pe_val_mae_v1 = NaN; pe_val_mae_sel = NaN;
fprintf('\n=== Price enhancement: disabled in V3 ===\n');

%% ------------------------------------------------------------
% FFNN forecasting benchmark: PV, Load, and Price only
% ------------------------------------------------------------
% This benchmark is intentionally simple and reviewer-friendly. It uses the
% same normalized lagged input matrix as the FCM-TSK forecaster and predicts
% the same 24-hour output vector. It is included only for forecast comparison,
% not for EV scheduling/dispatch optimization.
if RUN_FFNN_BENCHMARK
    fprintf('\n============================================================\n');
    fprintf('Training custom FFNN forecasting benchmark (PV, Load, Price)\n');
    fprintf('============================================================\n');

    ffnn_opts = struct();
    ffnn_opts.epochs = FFNN_EPOCHS;
    ffnn_opts.batch_size = FFNN_BATCH_SIZE;
    ffnn_opts.learn_rate = FFNN_LEARN_RATE;
    ffnn_opts.l2 = FFNN_L2;
    ffnn_opts.patience = FFNN_PATIENCE;
    ffnn_opts.seed = FFNN_SEED;
    ffnn_opts.verbose = FFNN_VERBOSE;

    % Use the original chronological training/validation split to tune the
    % neural benchmark. This avoids using any test-day information.
    ffnn_pv_model = train_custom_ffnn_regressor( ...
        X_train_n, Ypv_train, X_val_n, Ypv_val, ...
        FFNN_HIDDEN_SIZES, ffnn_opts, 'PV');

    ffnn_load_model = train_custom_ffnn_regressor( ...
        X_train_n, Yld_train, X_val_n, Yld_val, ...
        FFNN_HIDDEN_SIZES, ffnn_opts, 'Load');

    ffnn_price_model = train_custom_ffnn_regressor( ...
        X_train_n, Ypr_train, X_val_n, Ypr_val, ...
        FFNN_HIDDEN_SIZES, ffnn_opts, 'Price');

    % V2 (D6): refit on train+validation for the validation-selected
    % number of epochs, matching the FCM-TSK refit.
    ffnn_best_epoch = [ffnn_pv_model.best_epoch, ffnn_load_model.best_epoch, ffnn_price_model.best_epoch];
    fprintf('  FFNN best validation epochs (PV, Load, Price): %s\n', mat2str(ffnn_best_epoch));
    o = ffnn_opts; o.fixed_epochs = ffnn_best_epoch(1);
    ffnn_pv_model = train_custom_ffnn_regressor(X_all_n(idx_tv,:), Y_pv(idx_tv,:), ...
        X_all_n(idx_tv,:), Y_pv(idx_tv,:), FFNN_HIDDEN_SIZES, o, 'PV-refit');
    o.fixed_epochs = ffnn_best_epoch(2);
    ffnn_load_model = train_custom_ffnn_regressor(X_all_n(idx_tv,:), Y_load(idx_tv,:), ...
        X_all_n(idx_tv,:), Y_load(idx_tv,:), FFNN_HIDDEN_SIZES, o, 'Load-refit');
    o.fixed_epochs = ffnn_best_epoch(3);
    ffnn_price_model = train_custom_ffnn_regressor(X_all_n(idx_tv,:), Y_price(idx_tv,:), ...
        X_all_n(idx_tv,:), Y_price(idx_tv,:), FFNN_HIDDEN_SIZES, o, 'Price-refit');
else
    ffnn_pv_model = [];
    ffnn_load_model = [];
    ffnn_price_model = [];
end

%% ------------------------------------------------------------
% LSTM forecasting benchmark: same inputs and 24-h outputs
% ------------------------------------------------------------
if RUN_LSTM_BENCHMARK
    if exist('trainNetwork','file') ~= 2
        warning('Deep Learning Toolbox/trainNetwork is unavailable. LSTM benchmark disabled.');
        RUN_LSTM_BENCHMARK = false;
        lstm_pv_model = []; lstm_load_model = []; lstm_price_model = [];
    else
        fprintf('\n============================================================\n');
        fprintf('Training LSTM forecasting benchmark (PV, Load, Price)\n');
        fprintf('============================================================\n');

        % Convert each flattened lag vector to [features x time].
        Xseq_train = flat_inputs_to_lstm_sequences(X_train_n, LAGS, n_cal_feat);
        Xseq_val   = flat_inputs_to_lstm_sequences(X_val_n,   LAGS, n_cal_feat);

        lstm_opts = struct('num_hidden',LSTM_NUM_HIDDEN, ...
            'fc_hidden',LSTM_FC_HIDDEN, 'epochs',LSTM_EPOCHS, ...
            'batch_size',LSTM_MINIBATCH_SIZE, 'learn_rate',LSTM_LEARN_RATE, ...
            'l2',LSTM_L2, 'patience',LSTM_PATIENCE, 'seed',LSTM_SEED, ...
            'verbose',LSTM_VERBOSE, 'exec_env',LSTM_EXEC_ENV);

        lstm_pv_model = train_lstm_regressor(Xseq_train, Ypv_train, ...
            Xseq_val, Ypv_val, lstm_opts, 'PV');
        lstm_load_model = train_lstm_regressor(Xseq_train, Yld_train, ...
            Xseq_val, Yld_val, lstm_opts, 'Load');
        lstm_price_model = train_lstm_regressor(Xseq_train, Ypr_train, ...
            Xseq_val, Ypr_val, lstm_opts, 'Price');

        % V2 (D6): refit on train+validation for the selected epoch count.
        lstm_best_epoch = [lstm_pv_model.best_epoch, lstm_load_model.best_epoch, lstm_price_model.best_epoch];
        fprintf('  LSTM best validation epochs (PV, Load, Price): %s\n', mat2str(lstm_best_epoch));
        Xseq_tv = flat_inputs_to_lstm_sequences(X_all_n(idx_tv,:), LAGS, n_cal_feat);
        o = lstm_opts; o.fixed_epochs = lstm_best_epoch(1);
        lstm_pv_model = train_lstm_regressor(Xseq_tv, Y_pv(idx_tv,:), [], [], o, 'PV-refit');
        o.fixed_epochs = lstm_best_epoch(2);
        lstm_load_model = train_lstm_regressor(Xseq_tv, Y_load(idx_tv,:), [], [], o, 'Load-refit');
        o.fixed_epochs = lstm_best_epoch(3);
        lstm_price_model = train_lstm_regressor(Xseq_tv, Y_price(idx_tv,:), [], [], o, 'Price-refit');
    end
else
    lstm_pv_model = []; lstm_load_model = []; lstm_price_model = [];
end

%% ---------------------------
% V2: data and model bundles shared by every forecast call
% ---------------------------
if ~exist('ffnn_best_epoch', 'var'), ffnn_best_epoch = []; end
if ~exist('lstm_best_epoch', 'var'), lstm_best_epoch = []; end
D = struct();
D.ts = ts; D.hod = hod_all;
D.PV_hist = PV_hist; D.Load_hist = Load_hist; D.Price_hist = Price_hist;
D.EV_SoC_hist = EV_SoC_hist; D.Vehicle_Count_hist = Vehicle_Count_hist;
D.cal_all = cal_all; D.mu = mu; D.sd = sd;
D.LAGS = LAGS; D.H = PRED_HORIZON; D.PV_CAPACITY = PV_CAPACITY;
D.LOAD_MAX = LOAD_PLAUSIBLE_MAX;  D.PRICE_MAX = PRICE_PLAUSIBLE_MAX;
D.LOAD_SOFT = 1.5 * max(Load_hist); D.PRICE_SOFT = 1.5 * max(Price_hist);
M = struct();
M.pv = pv_final_all; M.load = load_final_all; M.price = price_final_all;
M.ridge = struct(); M.ridge.pv = pv_ridge_all; M.ridge.load = load_ridge_all; M.ridge.price = price_ridge_all;
M.n_cal_feat = n_cal_feat; M.pe = PE; M.use_pe = USE_LOAD_ADAPTIVE_PRICE_ENHANCEMENT;
if RUN_FFNN_BENCHMARK
    M.ffnn = struct('pv', ffnn_pv_model, 'load', ffnn_load_model, 'price', ffnn_price_model);
else
    M.ffnn = [];
end
if RUN_LSTM_BENCHMARK
    M.lstm = struct('pv', lstm_pv_model, 'load', lstm_load_model, 'price', lstm_price_model);
else
    M.lstm = [];
end

%% ---------------------------
% FIX #4: Membership-function plots now sourced from the ACTUAL trained
% model (pv_final_all{1}, load_final_all{1}, price_final_all{1} -> the
% 1-hour-ahead models), denormalized back into physical units, instead of
% an unrelated from-scratch clustering on raw [PV,Load,Price,SoC].
%
% Feature ordering inside the 126-d vector is:
%   [pv_lag(1:24), load_lag(1:24), price_lag(1:24), ev_soc_lag(1:24),
%    vehicle_lag(1:24), cal_feat(1:6)]
% so the MOST RECENT lag of each variable sits at:
%   PV    -> column 24
%   Load  -> column 48
%   Price -> column 72
% ---------------------------
idx_pv_recent    = LAGS;            % 24
idx_load_recent  = 2*LAGS;          % 48
idx_price_recent = 3*LAGS;          % 72

plot_actual_model_mfs(pv_final_all{1},    idx_pv_recent,    mu, sd, 'PV (kW)',    'Actual Trained Model: PV input MF (h=1)',    true,  PV_CAPACITY);
plot_actual_model_mfs(load_final_all{1},  idx_load_recent,  mu, sd, 'Load (kW)',  'Actual Trained Model: Load input MF (h=1)',  false, []);
plot_actual_model_mfs(price_final_all{1}, idx_price_recent, mu, sd, 'Price ($/kWh)', 'Actual Trained Model: Price input MF (h=1)', false, []);

% ---- Original illustrative clustering, kept but clearly relabeled ----
% NOTE: this is a SEPARATE, from-scratch FCM run on raw [PV,Load,Price,SoC]
% purely for illustration. It is NOT the deployed multi-horizon model
% (that one is plotted above). Do not present this as "the model's MFs."
numClusters = 5;
m_fcm = 2;
maxIter_fcm = 200;
tol_fcm = 1e-5;

X_illustrative = [PV_hist, Load_hist, Price_hist, SoC_hist];
numInputs = size(X_illustrative, 2);

rng(2026);  % FIX #3: explicit, fixed seed for this illustrative-only block
idx_seed = randperm(size(X_illustrative,1), numClusters);
C_illustrative = X_illustrative(idx_seed,:);

U_illustrative = zeros(size(X_illustrative,1), numClusters);
for iter = 1:maxIter_fcm
    for i = 1:size(X_illustrative,1)
        for j = 1:numClusters
            denom = 0;
            for k = 1:numClusters
                denom = denom + ( (norm(X_illustrative(i,:) - C_illustrative(j,:)) + 1e-8) / ...
                                   (norm(X_illustrative(i,:) - C_illustrative(k,:)) + 1e-8) )^(2/(m_fcm-1));
            end
            U_illustrative(i,j) = 1/denom;
        end
    end
    C_old = C_illustrative;
    for j = 1:numClusters
        numc = sum((U_illustrative(:,j).^m_fcm).*X_illustrative);
        denc = sum(U_illustrative(:,j).^m_fcm);
        C_illustrative(j,:) = numc/denc;
    end
    if max(abs(C_illustrative(:)-C_old(:))) < tol_fcm, break; end
end

center_ill = zeros(numInputs, numClusters);
sigma_ill = zeros(numInputs, numClusters);
for in = 1:numInputs
    for c = 1:numClusters
        center_ill(in,c) = C_illustrative(c,in);
        w = U_illustrative(:,c).^m_fcm;
        sigma_ill(in,c) = sqrt( sum(w .* (X_illustrative(:,in)-center_ill(in,c)).^2) / (sum(w)+1e-8) );
        if sigma_ill(in,c) < 1e-3
            sigma_ill(in,c) = 1e-3;
        end
    end
end

colors = {'b', 'r', 'g', 'm', 'c'};
input_names = {'PV','Load','Price','SoC'};
x_labels = {'PV (kW)','Load (kW)','Price ($/kWh)','State of Charge'};

for in = 1:numInputs
    centers = center_ill(in, :);
    sigmas = sigma_ill(in, :);
    [centers, sidx] = sort(centers);
    sigmas = sigmas(sidx);

    figure('Name', sprintf('[ILLUSTRATIVE ONLY] Gaussian MFs for %s Input', input_names{in}), ...
           'Position', [100, 100, 550, 400], 'Color', 'w');

    x_min = min(centers) - max(sigmas)*2;
    x_max = max(centers) + max(sigmas)*2;
    if in == 1
        x_min = max(0, x_min);
    end
    xv = linspace(x_min, x_max, 300);

    hold on;
    for c = 1:numClusters
        mf = exp(-(xv - centers(c)).^2 ./ (2 * sigmas(c)^2));
        plot(xv, mf, 'Color', colors{c}, 'LineWidth', 2, ...
            'DisplayName', sprintf('MF %d (center=%.3f)', c, centers(c)));
    end
    title(sprintf('[ILLUSTRATIVE ONLY, not the deployed model] %s Input', input_names{in}), ...
          'FontSize', 11, 'FontWeight', 'bold');
    xlabel(x_labels{in}, 'FontSize', 11);
    ylabel('\mu', 'FontSize', 11);
    legend('Location', 'best', 'FontSize', 9);
    grid on;
    ylim([0 1.1]);
    hold off;
end

fprintf('\n=== [Illustrative-only] Cluster Centers for Each Raw Input ===\n');
fprintf('Input\t\tMF1\tMF2\tMF3\tMF4\tMF5\n');
fprintf('PV (kW):\t'); fprintf('%.3f\t', center_ill(1,:));
fprintf('\nLoad (kW):\t'); fprintf('%.3f\t', center_ill(2,:));
fprintf('\nPrice ($):\t'); fprintf('%.3f\t', center_ill(3,:));
fprintf('\nSoC:\t\t'); fprintf('%.3f\t', center_ill(4,:));
fprintf('\n');

%% --------------------------
% 7) 24h forecast rollout (PV, Load, Price only)
% --------------------------
fprintf('\n=== Pre-rollout checks ===\n');
if ~exist('pv_final_all', 'var'),   error('pv_final_all does not exist!');   end
if ~exist('load_final_all', 'var'), error('load_final_all does not exist!'); end
if ~exist('price_final_all', 'var'),error('price_final_all does not exist!');end
fprintf('All models exist\n');

test_start_indices = t_target(idx_test);
test_timestamps = ts(test_start_indices);
hour_of_day = hour(test_timestamps);
midnight_indices = find(hour_of_day == 0);

if isempty(midnight_indices)
    t0 = test_start_indices(1);
    fprintf('Warning: No midnight start found, using: %s\n', datestr(ts(t0)));
else
    t0 = test_start_indices(midnight_indices(1));
end

fprintf('\n============================================================\n');
fprintf('24h Forecast starting at: %s\n', datestr(ts(t0), 'yyyy-mm-dd HH:MM:SS'));
fprintf('============================================================\n');

% Store forecast start hour so EV charging/V2G windows inside the repair
% and objective functions use real clock hours, not only array indices.
EV_params.horizon_start_hour = hour(ts(t0));

% Baseline EV parameters: Strategy 1 and Strategy 2 serve the same
% mandatory EV charging demand, but they are NOT enrolled in the V2G service.
% Therefore they should not receive a V2G-service shortage penalty. This
% prevents the uncontrolled-EV baseline from being artificially inflated.
EV_params_base = EV_params;
EV_params_base.v2g_required_energy = 0.0;
EV_params_base.v2g_requirement_weight = 0.0;
EV_params_base.v2g_overdelivery_weight = 0.0;
EV_params_base.v2g_allowed_hours = [];
EV_params_base.no_charge_hours = [];

% V2: the representative-day forecast uses the same routine as every
% multi-day day and every test window (forecast_one_origin), so the
% post-processing is identical everywhere.
fc0 = forecast_one_origin(t0, D, M, datestr(ts(t0), 'yyyy-mm-dd'), true);
x_n = fc0.x_n;
PV_fore = fc0.PV;
Load_fore = fc0.Load;
Price_fore_original = fc0.Price_raw;
Price_fore_enhanced = fc0.Price_enh;
PV_ffnn_fore = fc0.ffnn.PV;  Load_ffnn_fore = fc0.ffnn.Load;  Price_ffnn_fore = fc0.ffnn.Price;
Price_ffnn_fore_original = fc0.ffnn.Price_raw;  Price_ffnn_fore_enhanced = fc0.ffnn.Price_enh;
PV_lstm_fore = fc0.lstm.PV;  Load_lstm_fore = fc0.lstm.Load;  Price_lstm_fore = fc0.lstm.Price;

Price_actual = Price_hist(t0:t0+PRED_HORIZON-1);
mae_original = mean(abs(Price_actual - Price_fore_original));
mae_enhanced = mean(abs(Price_actual - Price_fore_enhanced));

fprintf('\n========================================\n');
fprintf('PRICE FORECAST ENHANCEMENT RESULTS\n');
fprintf('========================================\n');
fprintf('Original FCM-TSK MAE:  $%.4f/kWh\n', mae_original);
fprintf('Enhanced FCM-TSK MAE:   $%.4f/kWh\n', mae_enhanced);
fprintf('Improvement:            %.1f%%\n', (1 - mae_enhanced/mae_original)*100);

if USE_LOAD_ADAPTIVE_PRICE_ENHANCEMENT
    Price_fore = Price_fore_enhanced;
    fprintf('\nUsing ENHANCED price forecast for optimization\n');
else
    Price_fore = Price_fore_original;
    fprintf('\nUsing ORIGINAL price forecast for optimization\n');
end

% === RULE-BASED EV SCHEDULE (not forecasted) ===
[EV_ch_fore, EV_dis_fore] = rule_based_ev_schedule(Price_fore, Load_fore, PV_fore, EV_params, ts(t0));

EV_soc_fore = zeros(PRED_HORIZON+1, 1);
EV_soc_fore(1) = EV_params.EV_SoC0;
for h = 1:PRED_HORIZON
    if h < PRED_HORIZON
        delta_soc = (EV_ch_fore(h) * EV_params.eta_ev_ch - EV_dis_fore(h) / EV_params.eta_ev_dis) / EV_params.EV_capacity_total;
        EV_soc_fore(h+1) = max(EV_params.EV_SoC_min, min(EV_params.EV_SoC_max, EV_soc_fore(h) + delta_soc));
    end
end

PV_actual    = PV_hist(t0:t0+PRED_HORIZON-1);
Load_actual  = Load_hist(t0:t0+PRED_HORIZON-1);
Price_actual = Price_hist(t0:t0+PRED_HORIZON-1);
EV_ch_actual = EV_Charging_hist(t0:t0+PRED_HORIZON-1);
EV_dis_actual = EV_Discharging_hist(t0:t0+PRED_HORIZON-1);

pv_error = mean(abs(PV_actual - PV_fore));
load_error = mean(abs(Load_actual - Load_fore));
price_error = mean(abs(Price_actual - Price_fore));

if RUN_FFNN_BENCHMARK
    pv_error_ffnn = mean(abs(PV_actual - PV_ffnn_fore));
    load_error_ffnn = mean(abs(Load_actual - Load_ffnn_fore));
    price_error_ffnn = mean(abs(Price_actual - Price_ffnn_fore));
else
    pv_error_ffnn = NaN;
    load_error_ffnn = NaN;
    price_error_ffnn = NaN;
end

fprintf('\nForecast Accuracy (FCM-TSK used for proposed dispatch):\n');
fprintf('  PV MAE:       %.4f kW\n', pv_error);
fprintf('  Load MAE:     %.4f kW\n', load_error);
fprintf('  Price MAE:    %.4f $/kWh\n', price_error);
if RUN_FFNN_BENCHMARK
    fprintf('\nForecast Accuracy (custom FFNN benchmark):\n');
    fprintf('  PV MAE:       %.4f kW\n', pv_error_ffnn);
    fprintf('  Load MAE:     %.4f kW\n', load_error_ffnn);
    fprintf('  Price MAE:    %.4f $/kWh\n', price_error_ffnn);
    fprintf('\nFCM-TSK improvement over FFNN: PV %.1f%%, Load %.1f%%, Price %.1f%%\n', ...
        100*(1 - pv_error/max(pv_error_ffnn,eps)), ...
        100*(1 - load_error/max(load_error_ffnn,eps)), ...
        100*(1 - price_error/max(price_error_ffnn,eps)));
end

if RUN_LSTM_BENCHMARK
    pv_error_lstm = mean(abs(PV_actual - PV_lstm_fore));
    load_error_lstm = mean(abs(Load_actual - Load_lstm_fore));
    price_error_lstm = mean(abs(Price_actual - Price_lstm_fore));
    fprintf('\nForecast Accuracy (LSTM benchmark):\n');
    fprintf('  PV MAE:       %.4f kW\n', pv_error_lstm);
    fprintf('  Load MAE:     %.4f kW\n', load_error_lstm);
    fprintf('  Price MAE:    %.4f $/kWh\n', price_error_lstm);
    fprintf('\nFCM-TSK improvement over LSTM: PV %.1f%%, Load %.1f%%, Price %.1f%%\n', ...
        100*(1-pv_error/max(pv_error_lstm,eps)), ...
        100*(1-load_error/max(load_error_lstm,eps)), ...
        100*(1-price_error/max(price_error_lstm,eps)));
else
    pv_error_lstm = NaN; load_error_lstm = NaN; price_error_lstm = NaN;
end

[EV_ch_persistence, EV_dis_persistence] = persistence_ev_forecast(...
    EV_Charging_hist, EV_Discharging_hist, t0, PRED_HORIZON);
[EV_ch_persistence_week, EV_dis_persistence_week] = persistence_ev_forecast_enhanced(...
    EV_Charging_hist, EV_Discharging_hist, ts, t0, PRED_HORIZON, 'weekly');
[EV_ch_hourly_avg, EV_dis_hourly_avg] = persistence_ev_forecast_enhanced(...
    EV_Charging_hist, EV_Discharging_hist, ts, t0, PRED_HORIZON, 'hourly');

[EV_ch_persistence, EV_dis_persistence] = repair_ev_schedule(EV_ch_persistence, EV_dis_persistence, EV_params, dt);
[EV_ch_persistence_week, EV_dis_persistence_week] = repair_ev_schedule(EV_ch_persistence_week, EV_dis_persistence_week, EV_params, dt);
[EV_ch_hourly_avg, EV_dis_hourly_avg] = repair_ev_schedule(EV_ch_hourly_avg, EV_dis_hourly_avg, EV_params, dt);

[EV_ch_fore, EV_dis_fore] = rule_based_ev_schedule(Price_fore, Load_fore, PV_fore, EV_params, ts(t0));

fprintf('\n=== EV SCHEDULE BASELINE COMPARISON (not FCM-TSK forecast) ===\n');
fprintf('Method                  | Charging (kWh) | Discharging (kWh)\n');
fprintf('------------------------|----------------|-------------------\n');
fprintf('Persistence (daily)     | %.2f           | %.2f\n', sum(EV_ch_persistence), sum(EV_dis_persistence));
fprintf('Persistence (weekly)    | %.2f           | %.2f\n', sum(EV_ch_persistence_week), sum(EV_dis_persistence_week));
fprintf('Hourly Average          | %.2f           | %.2f\n', sum(EV_ch_hourly_avg), sum(EV_dis_hourly_avg));
fprintf('Rule-based preliminary  | %.2f          | %.2f\n', sum(EV_ch_fore), sum(EV_dis_fore));

% === MANDATORY EV BASELINE SCHEDULE ===
% This schedule represents an uncontrolled charger: it charges immediately
% from arrival until the required departure SoC is met. This EV demand is
% included in Strategy 1 and Strategy 2, so the optimized BESS+EV case is
% compared fairly against baselines that serve the same mobility demand.
[EV_ch_uncontrolled, EV_dis_uncontrolled] = uncontrolled_ev_charging_schedule(EV_params_base, PRED_HORIZON, dt, ts(t0));
fprintf('\n=== MANDATORY EV BASELINE USED IN DISPATCH COMPARISON ===\n');
fprintf('Uncontrolled EV charging energy: %.2f kWh\n', sum(EV_ch_uncontrolled)*dt);
fprintf('Uncontrolled EV discharging energy: %.2f kWh\n', sum(EV_dis_uncontrolled)*dt);
[~, ~, EV_soc_uncontrolled_check] = repair_ev_schedule(EV_ch_uncontrolled, EV_dis_uncontrolled, EV_params_base, dt);
fprintf('Uncontrolled EV final SoC: %.1f%%\n', 100*EV_soc_uncontrolled_check(end));
fprintf('Required EV final SoC: %.1f%%\n', 100*EV_params.EV_final_soc_req);
if EV_soc_uncontrolled_check(end) + 1e-6 < EV_params.EV_final_soc_req
    warning('Uncontrolled EV baseline does not meet the required final SoC. Check P_ev_ch_max or horizon length.');
end

%% --------------------------
% 8) Prepare battery parameters structure
% --------------------------
battery_params = struct();
battery_params.Pmax = Pmax;
battery_params.Ecap = Ecap;
battery_params.SoC0 = SoC0;
battery_params.SoC_min = SoC_min;
battery_params.SoC_max = SoC_max;
battery_params.eta_ch = eta_ch;
battery_params.eta_dis = eta_dis;
battery_params.dt = dt;
battery_params.demand_charge_rate = demand_charge_rate;
battery_params.terminal_soc_target = SoC0;
battery_params.terminal_soc_weight = 50.0;
battery_params.SoC_reserve = 0.35;
battery_params.reserve_soc_weight = 30.0;   % reduced; avoid reserve penalty dominating savings
battery_params.soc_smoothing_weight = 0.5;  % reduced; allow useful peak shaving
% FIX (demand-charge shaping): smooth p-norm relaxation of the demand
% charge, added as an EXTRA shaping term on top of (not replacing) the
% true max()-based demand charge. Gives every high-import hour -- not
% just the single literal peak hour -- a continuous incentive to reduce
% import, addressing the flat/uninformative landscape that max() alone
% presents to derivative-free search (PSO/GA) and local_polish.
battery_params.demand_shaping_weight = 0.0;  % keep reported cost economic; set 0.02 only for surrogate tuning
battery_params.demand_shaping_p = 6;          % unused when demand_shaping_weight = 0
% V2: degradation constants and constraint-handling mode
battery_params.deg_cost_per_cycle = BESS_DEG_PER_CYCLE;   % $/EFC (V1 hard-coded 0.05)
battery_params.dod_cost = BESS_DOD_COST;
battery_params.repair_mode = 'repair';                    % 'penalty' only in the repair-off ablation
battery_params.repair_off_penalty = REPAIR_OFF_PENALTY;
fprintf('  Demand charge: $%.2f/kW-month -> $%.4f/kW-day (headline); sweep %s $/kW-day\n', ...
    DEMAND_RATE_MONTH, demand_charge_rate, mat2str(RHO_SWEEP, 3));
fprintf('  Degradation: BESS $%.3f/EFC (life %d EFC), EV $%.3f/EFC (life %d EFC)\n', ...
    BESS_DEG_PER_CYCLE, BESS_CYCLE_LIFE, EV_params.ev_degradation_cost, EV_CYCLE_LIFE);

fprintf('\nBattery parameters prepared:\n');
fprintf('  Pmax: %.1f kW\n', battery_params.Pmax);
fprintf('  Ecap: %.1f kWh\n', battery_params.Ecap);
fprintf('  SoC range: [%.2f, %.2f]\n', battery_params.SoC_min, battery_params.SoC_max);
fprintf('  Demand charge rate: $%.2f/kW\n', demand_charge_rate);
fprintf('  Demand shaping: weight=%.2f, p=%d\n', battery_params.demand_shaping_weight, battery_params.demand_shaping_p);
fprintf('EV scenario prepared:\n');
fprintf('  EV initial SoC: %.1f%%\n', 100*EV_params.EV_SoC0);
fprintf('  EV final SoC requirement: %.1f%%\n', 100*EV_params.EV_final_soc_req);
fprintf('  EV mode-change cost: $%.2f/change\n', EV_params.mode_change_cost);
fprintf('  V2G service target: %.2f kWh during hours %s\n', ...
    EV_params.v2g_required_energy, mat2str(EV_params.v2g_allowed_hours));

%% --------------------------
% 9) FIX #1/#2/#3: Fair, reproducible, multi-run dispatch comparison
%    Strategy 1 (grid+uncontrolled-EV) is deterministic.
%    Strategy 2 (BESS only) and Strategy 3 (BESS+EV) are each run
%    N_VALIDATION_RUNS times with MATCHED seeds for a paired comparison.
%    The headline number is MEAN +/- STD, not the best of N.
% --------------------------
BuyPrice  = Price_fore;
SellPrice = 0.85 * Price_fore;
% V2: actuals for ex-post settlement, and algorithm options
actual_day = struct('PV', PV_actual(:), 'Load', Load_actual(:), 'Price', Price_actual(:));
ALGO_PSO    = struct('patience', PSO_PATIENCE);
ALGO_DE     = struct('patience', DE_PATIENCE, 'F_mode', 'dither', 'update', 'async');
ALGO_DE_STD = struct('patience', DE_PATIENCE, 'F_mode', 'fixed', 'F_fixed', DE_STD_F, 'update', 'sync');

% --- Strategy 1: No BESS + uncontrolled mandatory EV charging (deterministic baseline) ---
% IMPORTANT: Since the EV has a required departure SoC, the baseline must
% include EV charging. Comparing BESS+EV against "no EV" would be unfair.
zeroPbat = zeros(PRED_HORIZON, 1);
[zeroCost, hist_s1] = total_cost_withGrid_and_soc_repair_EV(zeroPbat, ...
    EV_ch_uncontrolled, EV_dis_uncontrolled, ...
    PV_fore, Load_fore, Price_fore, SellPrice, PRED_HORIZON, SoC0, SoC_min, SoC_max, ...
    Ecap, Pmax, eta_ch, eta_dis, dt, EV_params_base, battery_params);

fprintf('\n============================================================\n');
fprintf('Stage B: Multi-run PSO Optimization (BESS+uncontrolled-EV vs BESS+optimized-EV)\n');
fprintf('============================================================\n');
fprintf('Strategy 1 (grid + uncontrolled mandatory EV charging) cost = %.4f $ [deterministic]\n', zeroCost);
s1_mon = hist_s1.monetary_cost;
s1_ex = settle_schedule(zeros(PRED_HORIZON,1), EV_ch_uncontrolled, EV_dis_uncontrolled, ...
    actual_day.PV, actual_day.Load, actual_day.Price, battery_params, EV_params_base);
fprintf('Strategy 1 monetary cost = %.4f $; ex-post on actuals = %.4f $; peak %.2f kW\n', ...
    s1_mon, s1_ex.monetary, hist_s1.peak_import);

% FIX (shared init): generate ONE initial population per run, used
% IDENTICALLY by PSO and GA below. This removes the previously-discovered
% confound where custom_pso's asymmetric init formula and custom_ga's
% uniform init formula put the two algorithms' EV-variable populations in
% very different starting regions of the search space (PSO's formula
% happened to clamp a large fraction of EV-power genes to exactly 0,
% giving PSO an unintended head start on the EV mutual-exclusivity and
% cycling penalties). With shared_init, any PSO-vs-GA difference reported
% below reflects the algorithms themselves, not how each one happened to
% be seeded.
%
% WIDER WARM START: rather than seeding just ONE individual with the
% rule-based EV schedule (a single, easily-lost foothold), WARM_START_FRAC
% of the BESS+EV population is seeded as perturbed copies of it. The best
% observed solution across many multi-run experiments has consistently
% landed close to this region (e.g. $39-40/day), but neither PSO nor GA
% was finding it reliably with only one warm-started individual out of
% SWARM_SIZE. Giving the search more footholds near that known-reasonable
% region -- while still leaving most of the population free to explore
% broadly -- is intended to improve how often the mean run reaches it,
% without artificially forcing every run there.
WARM_START_FRAC = 0.40;   % 40% warm-started; stabilizes BESS+EV search
                          % uncontrolled EV seed; the remaining population is
                          % uniformly random for exploration.
rng(20260101, 'twister');   % Stage-B RNG firewall: makes dispatch seeding
                            % independent of any RNG draws consumed by
                            % Stage-A training (FFNN/LSTM)                          
fprintf('Generating shared initial populations (identical for PSO and DE/GA)...\n');
fprintf('  Warm-starting %.0f%% of EACH population (%d of %d individuals): BESS-only near Pbat=0, BESS+EV near [Pbat=0, uncontrolled EV schedule].\n', ...
    100*WARM_START_FRAC, max(1, round(WARM_START_FRAC*SWARM_SIZE)), SWARM_SIZE);
% Use the uncontrolled mandatory EV schedule as the warm start because it
% satisfies the departure SoC requirement. The rule-based V2G schedule is
% still reported above, but it is not used as the main initial condition
% because it may violate the new mandatory EV energy requirement.
EV_ch_seed = EV_ch_uncontrolled;
EV_dis_seed = EV_dis_uncontrolled;

shared_init = generate_shared_init_populations(PRED_HORIZON, battery_params, EV_params, ...
    EV_ch_seed, EV_dis_seed, SWARM_SIZE, N_VALIDATION_RUNS, SEED_BASE, WARM_START_FRAC);

mrc = multirun_pso_compare(PV_fore, Load_fore, Price_fore, BuyPrice, SellPrice, ...
    battery_params, EV_params, EV_params_base, EV_ch_seed, EV_dis_seed, EV_ch_uncontrolled, EV_dis_uncontrolled, ...
    PRED_HORIZON, SWARM_SIZE, PSO_MAXITER, W_INERTIA, C1, C2, VEL_CLAMP_FACTOR, ...
    N_VALIDATION_RUNS, SEED_BASE, shared_init, ...
    struct('algo', ALGO_PSO, 'run_s2', true, 'run_s3', true, 'expost', actual_day));

fprintf('\n--- Strategy 2: BESS Only (n=%d runs) ---\n', N_VALIDATION_RUNS);
fprintf('  Mean:   $%.4f +/- $%.4f (std)\n', mrc.s2_mean, mrc.s2_std);
fprintf('  Median: $%.4f\n', mrc.s2_median);
fprintf('  Best:   $%.4f   Worst: $%.4f\n', mrc.s2_min, mrc.s2_max);
fprintf('  CV:     %.2f%%\n', 100*mrc.s2_std/mrc.s2_mean);

fprintf('\n--- Strategy 3: BESS + EV (n=%d runs) ---\n', N_VALIDATION_RUNS);
fprintf('  Mean:   $%.4f +/- $%.4f (std)\n', mrc.s3_mean, mrc.s3_std);
fprintf('  Median: $%.4f\n', mrc.s3_median);
fprintf('  Best:   $%.4f   Worst: $%.4f\n', mrc.s3_min, mrc.s3_max);
fprintf('  CV:     %.2f%%\n', 100*mrc.s3_std/mrc.s3_mean);
fprintf('  EV charge:    %.2f +/- %.2f kWh\n', mrc.s3_ev_ch_mean, mrc.s3_ev_ch_std);
fprintf('  EV discharge: %.2f +/- %.2f kWh\n', mrc.s3_ev_dis_mean, mrc.s3_ev_dis_std);
fprintf('  EV final SoC: %.1f +/- %.1f%%\n', 100*mrc.s3_ev_final_soc_mean, 100*mrc.s3_ev_final_soc_std);
fprintf('  Monetary cost S2 / S3 (mean of %d runs): $%.4f / $%.4f\n', N_VALIDATION_RUNS, mean(mrc.s2_monetary), mean(mrc.s3_monetary));
fprintf('  Ex-post monetary S1 / S2 / S3: $%.4f / $%.4f / $%.4f\n', s1_ex.monetary, mean(mrc.s2_ex_monetary), mean(mrc.s3_ex_monetary));
fprintf('  V2G service (mean of %d runs): %.2f +/- %.2f kWh; S3 peak import %.2f +/- %.2f kW\n', ...
    N_VALIDATION_RUNS, mrc.s3_v2g_mean, mrc.s3_v2g_std, mrc.s3_peak_mean, mrc.s3_peak_std);
fprintf('  Evaluations per run (incl. polish): S2 %.0f, S3 %.0f; S3 pre-polish mean $%.4f\n', ...
    mean(mrc.s2_nfe), mean(mrc.s3_nfe), mean(mrc.s3_prepolish));

fprintf('\n--- Local Polish Diagnostic (PSO) ---\n');
fprintf('  BESS-only:  improved %d/%d runs, mean improvement $%.4f\n', ...
    mrc.s2_polish_n_improved, N_VALIDATION_RUNS, mrc.s2_polish_mean);
fprintf('  BESS+EV:    improved %d/%d runs, mean improvement $%.4f\n', ...
    mrc.s3_polish_n_improved, N_VALIDATION_RUNS, mrc.s3_polish_mean);

fprintf('\n--- Paired comparison across matched seeds ---\n');
fprintf('  Strategy 2 vs Strategy 1 (baseline): mean diff = $%.4f\n', zeroCost - mrc.s2_mean);
fprintf('  Strategy 3 vs Strategy 1 (baseline): mean diff = $%.4f\n', zeroCost - mrc.s3_mean);
fprintf('  Strategy 3 vs Strategy 2 (paired signrank test): p = %.4f\n', mrc.p_s3_vs_s2);
if mrc.p_s3_vs_s2 < 0.05
    if mrc.s3_mean < mrc.s2_mean
        fprintf('    => EV adds a statistically significant BENEFIT over BESS-only.\n');
    else
        fprintf('    => EV produces a statistically significant DETRIMENT (higher cost) relative to BESS-only.\n');
        fprintf('       (The low p-value confirms the difference is real, not noise -- but the\n');
        fprintf('        difference runs the WRONG direction for an "EV helps" claim.)\n');
    end
else
    fprintf('    => No statistically significant difference between BESS+uncontrolled-EV and BESS+optimized-EV.\n');
end

if mrc.s3_mean >= zeroCost
    fprintf('\n*** WARNING: mean Strategy-3 cost is NOT better than the grid+uncontrolled-EV baseline. ***\n');
    fprintf('*** Any "savings" quoted from a single best run would be cherry-picked. ***\n');
end

% --- Representative run for downstream figures/tables ---
% FIX #2: instead of carrying forward the single luckiest run, downstream
% figures use the run whose cost is CLOSEST TO THE MEDIAN of the N runs
% (i.e., a "typical" run), so plots reflect what you'd normally expect to
% see in practice, not a best-case outlier.
bestPbat     = mrc.s3_repr_Pbat;
bestP_ev_ch  = mrc.s3_repr_P_ev_ch;
bestP_ev_dis = mrc.s3_repr_P_ev_dis;
bestCost     = mrc.s3_repr_cost;
hist         = mrc.s3_repr_hist;
pso_hist     = mrc.s3_repr_convergence;

fprintf('\nRepresentative (median-cost) Strategy-3 run used for figures: $%.4f\n', bestCost);
fprintf('(Mean across %d runs: $%.4f, Best observed: $%.4f, Worst observed: $%.4f)\n', ...
    N_VALIDATION_RUNS, mrc.s3_mean, mrc.s3_min, mrc.s3_max);

fprintf('\n==========================================\n');
fprintf('FINAL DISPATCH SUMMARY (representative run) WITH DEGRADATION & DEMAND CHARGES\n');
fprintf('==========================================\n');

fprintf('\n--- COST BREAKDOWN ---\n');
fprintf('  Grid Energy Cost:   $%.4f\n', hist.grid_energy_cost);
fprintf('  Constraint Penalty: $%.4f\n', hist.other_penalty_cost);
fprintf('  Degradation Cost:   $%.4f (%.2f equivalent cycles)\n', ...
    hist.degradation_cost, hist.equivalent_cycles);
fprintf('  Demand Charge:      $%.4f (peak: %.2f kW)\n', ...
    hist.demand_charge, hist.peak_demand);
fprintf('  Demand Shaping Pen.:$%.4f\n', hist.demand_shaping_penalty);
fprintf('  Terminal SoC Pen.:  $%.4f\n', hist.terminal_soc_penalty);
if isfield(hist, 'ev_terminal_soc_penalty')
    fprintf('  EV Final SoC Pen.:  $%.4f\n', hist.ev_terminal_soc_penalty);
end
if isfield(hist, 'v2g_service_penalty')
    fprintf('  V2G Service Pen.:   $%.4f (delivered %.2f kWh)\n', ...
        hist.v2g_service_penalty, hist.v2g_service_energy);
end
fprintf('  SoC Smooth Pen.:    $%.4f\n', hist.soc_smoothing_penalty);
fprintf('  -- Constraint-penalty components: reserve $%.4f, mode-change $%.4f (%d switches), mutex $%.4f,\n', ...
    hist.penalty_reserve, hist.penalty_mode_change, hist.mode_changes, hist.penalty_mutex);
fprintf('     energy-mismatch $%.4f, net-discharge $%.4f, ratio $%.4f, EV-cycling $%.4f, EV-SoC $%.4f, daily-discharge $%.4f, BESS-cycles $%.4f\n', ...
    hist.penalty_energy_mismatch, hist.penalty_net_discharge, hist.penalty_charge_ratio, hist.penalty_excess_ev_cycle, ...
    hist.penalty_ev_soc, hist.penalty_daily_discharge, hist.penalty_bess_cycles);
fprintf('  -- EV derating activations: charge %d h, discharge %d h\n', hist.n_derate_ch, hist.n_derate_dis);

component_sum = hist.grid_energy_cost + hist.other_penalty_cost + ...
                hist.degradation_cost + hist.demand_charge + ...
                hist.terminal_soc_penalty + hist.soc_smoothing_penalty + ...
                hist.demand_shaping_penalty;

fprintf('====================================\n');
fprintf('  Component Sum:      $%.4f\n', component_sum);
fprintf('  TOTAL COST:         $%.4f\n', bestCost);
fprintf('  Cost Residual:      $%.6f\n', abs(bestCost - component_sum));

fprintf('\n--- OPERATIONAL METRICS ---\n');
fprintf('  Grid Import:        %.2f kWh\n', sum(max(0,hist.GridPower)));
fprintf('  Grid Export:        %.2f kWh\n', -sum(min(0,hist.GridPower)));
fprintf('  Battery Throughput: %.2f kWh\n', sum(abs(hist.Pbat)));
fprintf('  Battery Cycles:     %.2f equivalent cycles\n', hist.equivalent_cycles);
fprintf('  Max DoD:            %.1f%%\n', max(abs(hist.SoC - SoC0)) * 100);
fprintf('  Final SoC:          %.3f (target [%.2f, %.2f])\n', hist.SoC(end), SoC_min, SoC_max);
fprintf('\n=== PSO-Optimized EV Dispatch (representative run) ===\n');
fprintf('  EV Charging Energy: %.2f kWh\n', sum(hist.P_ev_ch));
fprintf('  EV Discharging Energy: %.2f kWh\n', sum(hist.P_ev_dis));
if isfield(hist, 'v2g_service_energy')
    fprintf('  EV V2G service energy: %.2f kWh (target %.2f kWh)\n', ...
        hist.v2g_service_energy, EV_params.v2g_required_energy);
end
fprintf('  Final EV SoC:        %.1f%%\n', hist.EV_SoC(end)*100);

% ---- Monetary cost vs objective value (report BOTH in the paper) ----
monetary_cost = hist.grid_energy_cost + hist.degradation_cost + hist.demand_charge;
fprintf('\n--- MONETARY vs OBJECTIVE (representative run) ---\n');
fprintf('  Monetary cost (energy+degradation+demand charge): $%.4f\n', monetary_cost);
fprintf('  Objective value J (incl. penalties/regularisers):  $%.4f\n', bestCost);
fprintf('  Virtual share of J: %.2f%%  <-- compute savings on the MONETARY figure\n', ...
    100*max(0, bestCost - monetary_cost)/max(bestCost,1e-9));

finalCost = bestCost; % kept for naming consistency with downstream code

%% --------------------------
% 9b) DE comparison: SAME objective function, SAME bounds, SAME budget,
%     SAME matched seeds as the PSO multi-run protocol above. Only the
%     search algorithm differs, so PSO vs DE is a fair, paired comparison.
%     (Differential Evolution replaces the earlier GA comparison: DE's
%     vector-difference mutation is a more natural fit for this bounded,
%     continuous, real-valued problem than real-coded GA's hand-designed
%     crossover/mutation operators, and DE has built-in per-individual
%     elitism via its greedy selection rule.)
% --------------------------
DE_F  = 0.8;   % differential weight (scales the vector-difference mutation)
DE_CR = 0.9;   % crossover probability (binomial crossover)

fprintf('\n============================================================\n');
fprintf('Stage B2: Multi-run DE Optimization (BESS+uncontrolled-EV vs BESS+optimized-EV)\n');
fprintf('============================================================\n');

mrc_de = multirun_de_compare(PV_fore, Load_fore, Price_fore, BuyPrice, SellPrice, ...
    battery_params, EV_params, EV_params_base, EV_ch_seed, EV_dis_seed, EV_ch_uncontrolled, EV_dis_uncontrolled, ...
    PRED_HORIZON, SWARM_SIZE, PSO_MAXITER, DE_F, DE_CR, ...
    N_VALIDATION_RUNS, SEED_BASE, shared_init, ...
    struct('algo', ALGO_DE, 'run_s2', true, 'run_s3', true, 'expost', actual_day));

fprintf('\n--- DE Strategy 2: BESS Only (n=%d runs) ---\n', N_VALIDATION_RUNS);
fprintf('  Mean:   $%.4f +/- $%.4f (std)\n', mrc_de.s2_mean, mrc_de.s2_std);
fprintf('  Median: $%.4f   Best: $%.4f   Worst: $%.4f\n', mrc_de.s2_median, mrc_de.s2_min, mrc_de.s2_max);
fprintf('  CV:     %.2f%%\n', 100*mrc_de.s2_std/mrc_de.s2_mean);

fprintf('\n--- DE Strategy 3: BESS + EV (n=%d runs) ---\n', N_VALIDATION_RUNS);
fprintf('  Mean:   $%.4f +/- $%.4f (std)\n', mrc_de.s3_mean, mrc_de.s3_std);
fprintf('  Median: $%.4f   Best: $%.4f   Worst: $%.4f\n', mrc_de.s3_median, mrc_de.s3_min, mrc_de.s3_max);
fprintf('  CV:     %.2f%%\n', 100*mrc_de.s3_std/mrc_de.s3_mean);

fprintf('\n--- Local Polish Diagnostic (DE) ---\n');
fprintf('  BESS-only:  improved %d/%d runs, mean improvement $%.4f\n', ...
    mrc_de.s2_polish_n_improved, N_VALIDATION_RUNS, mrc_de.s2_polish_mean);
fprintf('  BESS+EV:    improved %d/%d runs, mean improvement $%.4f\n', ...
    mrc_de.s3_polish_n_improved, N_VALIDATION_RUNS, mrc_de.s3_polish_mean);

% --- PSO vs DE paired comparison (SAME seeds -> valid paired test) ---
try
    p_pso_vs_de_bess    = signrank(mrc.s2_all_costs, mrc_de.s2_all_costs);
    p_pso_vs_de_bessev  = signrank(mrc.s3_all_costs, mrc_de.s3_all_costs);
catch
    [~, p_pso_vs_de_bess]   = ttest(mrc.s2_all_costs, mrc_de.s2_all_costs);
    [~, p_pso_vs_de_bessev] = ttest(mrc.s3_all_costs, mrc_de.s3_all_costs);
end

fprintf('\n--- PSO vs DE (paired, matched seeds) ---\n');
fprintf('  BESS-only:   PSO $%.4f vs DE $%.4f   (p = %.4f)\n', mrc.s2_mean, mrc_de.s2_mean, p_pso_vs_de_bess);
fprintf('  BESS+EV:     PSO $%.4f vs DE $%.4f   (p = %.4f)\n', mrc.s3_mean, mrc_de.s3_mean, p_pso_vs_de_bessev);
if p_pso_vs_de_bessev < 0.05
    if mrc.s3_mean < mrc_de.s3_mean
        fprintf('    => PSO is significantly better than DE on the BESS+EV problem.\n');
    else
        fprintf('    => DE is significantly better than PSO on the BESS+EV problem.\n');
    end
else
    fprintf('    => No statistically significant difference between PSO and DE on this problem.\n');
end

fprintf('  DE evaluations per run (incl. polish): S2 %.0f, S3 %.0f; S3 pre-polish mean $%.4f (PSO $%.4f)\n', ...
    mean(mrc_de.s2_nfe), mean(mrc_de.s3_nfe), mean(mrc_de.s3_prepolish), mean(mrc.s3_prepolish));
fprintf('  DE monetary S3 $%.4f; ex-post $%.4f\n', mean(mrc_de.s3_monetary), mean(mrc_de.s3_ex_monetary));

%% --------------------------
% 10) Compare optimization strategies (now using mean-of-N as headline)
% --------------------------
fprintf('\n==============================\n');
fprintf('STRATEGY COMPARISON ANALYSIS\n');
fprintf('==============================\n');

baseline_grid = Load_fore + EV_ch_uncontrolled - EV_dis_uncontrolled - PV_fore;
baseline_peak_demand = max(max(0, baseline_grid));
baseline_demand_charge = demand_charge_rate * baseline_peak_demand;

proposed_peak_demand = max(max(0, hist.GridPower));
proposed_demand_charge = demand_charge_rate * proposed_peak_demand;

demand_charge_reduction = 100 * ...
    (baseline_demand_charge - proposed_demand_charge) / ...
     baseline_demand_charge;

fprintf('\n--- Strategy 1: Grid + Uncontrolled EV Charging ---\n');
fprintf('  Total Cost:     $%.4f\n', zeroCost);

fprintf('\n--- Strategy 2: BESS + Uncontrolled EV Charging ---\n');
fprintf('  Mean Cost (n=%d):  $%.4f +/- $%.4f\n', N_VALIDATION_RUNS, mrc.s2_mean, mrc.s2_std);
fprintf('  Mean Savings vs baseline: $%.4f (%.1f%%)\n', ...
    zeroCost - mrc.s2_mean, (zeroCost - mrc.s2_mean)/zeroCost*100);
fprintf('  Best observed:  $%.4f   Worst observed: $%.4f\n', mrc.s2_min, mrc.s2_max);

fprintf('\n--- DEMAND CHARGE ANALYSIS (representative run) ---\n');
fprintf('  Baseline Peak Demand:   %.2f kW\n', baseline_peak_demand);
fprintf('  Proposed Peak Demand:   %.2f kW\n', proposed_peak_demand);
fprintf('  Baseline Demand Charge: $%.2f\n', baseline_demand_charge);
fprintf('  Proposed Demand Charge: $%.2f\n', proposed_demand_charge);
fprintf('  Demand Charge Reduction: %.1f%%\n', demand_charge_reduction);

fprintf('\n--- Strategy 3: BESS + EV (Proposed) ---\n');
fprintf('  Mean Cost (n=%d):  $%.4f +/- $%.4f\n', N_VALIDATION_RUNS, mrc.s3_mean, mrc.s3_std);
fprintf('  Mean Savings vs baseline: $%.4f (%.1f%%)\n', ...
    zeroCost - mrc.s3_mean, (zeroCost - mrc.s3_mean)/zeroCost*100);
fprintf('  Best observed:  $%.4f   Worst observed: $%.4f\n', mrc.s3_min, mrc.s3_max);

% V2 (D3, D13): indicative single-day payback on MONETARY cost. BESS-only
% (S2 vs S1) is the primary figure; the combined figure (S3 vs S1) includes
% EV/V2G scheduling savings that need no BESS capital. Reported values come
% from analyze_rerun_results_V3.m over all test days.
bess_cost_total = Ecap * BESS_CAPEX_PER_KWH;
pb = @(sv) bess_cost_total ./ max(sv * 365, 0);
sav_bess_ea = s1_mon - mean(mrc.s2_monetary);          sav_comb_ea = s1_mon - mean(mrc.s3_monetary);
sav_bess_ep = s1_ex.monetary - mean(mrc.s2_ex_monetary); sav_comb_ep = s1_ex.monetary - mean(mrc.s3_ex_monetary);
fprintf('\n--- ECONOMIC ANALYSIS (single representative day, indicative) ---\n');
fprintf('  BESS cost: $%.0f (%.1f kWh @ $%.0f/kWh)\n', bess_cost_total, Ecap, BESS_CAPEX_PER_KWH);
fprintf('  BESS-only (S1-S2): ex-ante $%.4f/day -> payback %.2f yr | ex-post $%.4f/day -> %.2f yr\n', ...
    sav_bess_ea, pb(sav_bess_ea), sav_bess_ep, pb(sav_bess_ep));
fprintf('  Combined (S1-S3):  ex-ante $%.4f/day -> payback %.2f yr | ex-post $%.4f/day -> %.2f yr  [attribution caveat]\n', ...
    sav_comb_ea, pb(sav_comb_ea), sav_comb_ep, pb(sav_comb_ep));
fprintf('  *Single winter day x 365. Use analyze_rerun_results_V3.m for the reported values.\n');

%% ============================================================
% Forecast benchmark comparison: FCM-TSK, FFNN, and LSTM
% ============================================================

% --- Main benchmark diagnostic figure: Actual vs FCM-TSK vs FFNN vs LSTM ---
figure('Position', [120, 120, 1050, 340], 'Name', 'Forecast Benchmark Comparison', 'Color', 'w');

subplot(1,3,1);
plot(0:23, PV_actual, 'k-o', 'LineWidth', 1.6, 'MarkerSize', 4, 'DisplayName', 'Actual'); hold on;
plot(0:23, PV_fore, 'b-s', 'LineWidth', 1.5, 'MarkerSize', 4, 'DisplayName', 'HTSK');
if RUN_FFNN_BENCHMARK, plot(0:23, PV_ffnn_fore, 'r--^', 'LineWidth', 1.4, 'MarkerSize', 4, 'DisplayName', 'FFNN'); end
if RUN_LSTM_BENCHMARK, plot(0:23, PV_lstm_fore, 'm-.d', 'LineWidth', 1.4, 'MarkerSize', 4, 'DisplayName', 'LSTM'); end
xlabel({'Hour','(a)'}); ylabel('PV power (kW)'); title('PV forecast'); grid on; xlim([0 23]); xticks(0:4:23);
legend('Location','best','FontSize',8);

subplot(1,3,2);
plot(0:23, Load_actual, 'k-o', 'LineWidth', 1.6, 'MarkerSize', 4, 'DisplayName', 'Actual'); hold on;
plot(0:23, Load_fore, 'b-s', 'LineWidth', 1.5, 'MarkerSize', 4, 'DisplayName', 'HTSK');
if RUN_FFNN_BENCHMARK, plot(0:23, Load_ffnn_fore, 'r--^', 'LineWidth', 1.4, 'MarkerSize', 4, 'DisplayName', 'FFNN'); end
if RUN_LSTM_BENCHMARK, plot(0:23, Load_lstm_fore, 'm-.d', 'LineWidth', 1.4, 'MarkerSize', 4, 'DisplayName', 'LSTM'); end
xlabel({'Hour','(b)'}); ylabel('Load power (kW)'); title('Load forecast'); grid on; xlim([0 23]); xticks(0:4:23);
legend('Location','best','FontSize',8);

subplot(1,3,3);
plot(0:23, Price_actual, 'k-o', 'LineWidth', 1.6, 'MarkerSize', 4, 'DisplayName', 'Actual'); hold on;
plot(0:23, Price_fore, 'b-s', 'LineWidth', 1.5, 'MarkerSize', 4, 'DisplayName', 'HTSK');
if RUN_FFNN_BENCHMARK, plot(0:23, Price_ffnn_fore, 'r--^', 'LineWidth', 1.4, 'MarkerSize', 4, 'DisplayName', 'FFNN'); end
if RUN_LSTM_BENCHMARK, plot(0:23, Price_lstm_fore, 'm-.d', 'LineWidth', 1.4, 'MarkerSize', 4, 'DisplayName', 'LSTM'); end
xlabel({'Hour','(c)'}); ylabel('Price ($/kWh)'); title('Price forecast'); grid on; xlim([0 23]); xticks(0:4:23);
legend('Location','best','FontSize',8);
sgtitle('Forecast Benchmark Comparison');
exportgraphics(gcf, 'forecast_benchmark_comparison.eps', 'ContentType', 'vector');

%% ============================================================
% BASELINES: B1 (Persistence) and B2 (Seasonal Persistence)
% ============================================================
fprintf('\n=== Baseline Forecasts ===\n');

PV_B1 = zeros(PRED_HORIZON,1); Load_B1 = zeros(PRED_HORIZON,1); Price_B1 = zeros(PRED_HORIZON,1);
EV_ch_B1 = zeros(PRED_HORIZON,1); EV_dis_B1 = zeros(PRED_HORIZON,1);
PV_B2 = zeros(PRED_HORIZON,1); Load_B2 = zeros(PRED_HORIZON,1); Price_B2 = zeros(PRED_HORIZON,1);
EV_ch_B2 = zeros(PRED_HORIZON,1); EV_dis_B2 = zeros(PRED_HORIZON,1);

for h = 1:PRED_HORIZON
    PV_B1(h)    = PV_hist(t0-1);
    Load_B1(h)  = Load_hist(t0-1);
    Price_B1(h) = Price_hist(t0-1);
    EV_ch_B1(h) = EV_Charging_hist(t0-1);
    EV_dis_B1(h) = EV_Discharging_hist(t0-1);

    idx_season = t0 + h - 25;   % V2 FIX: same clock hour on the previous day (V1: t0+h-24)
    if idx_season > 0
        PV_B2(h)    = PV_hist(idx_season);
        Load_B2(h)  = Load_hist(idx_season);
        Price_B2(h) = Price_hist(idx_season);
        EV_ch_B2(h) = EV_Charging_hist(idx_season);
        EV_dis_B2(h) = EV_Discharging_hist(idx_season);
    else
        PV_B2(h)    = PV_B1(h);
        Load_B2(h)  = Load_B1(h);
        Price_B2(h) = Price_B1(h);
        EV_ch_B2(h) = EV_ch_B1(h);
        EV_dis_B2(h) = EV_dis_B1(h);
    end

    PV_B1(h) = min(max(PV_B1(h),0), PV_CAPACITY);
    PV_B2(h) = min(max(PV_B2(h),0), PV_CAPACITY);

    hour_h = mod(hour(ts(t0)) + h - 1, 24);
    if hour_h >= 20 || hour_h <= 5
        PV_B1(h) = 0;
        PV_B2(h) = 0;
    end
end

[EV_ch_B1, EV_dis_B1] = repair_ev_schedule(EV_ch_B1, EV_dis_B1, EV_params, dt);
[EV_ch_B2, EV_dis_B2] = repair_ev_schedule(EV_ch_B2, EV_dis_B2, EV_params, dt);

pv_mae_B1    = mean(abs(PV_actual - PV_B1));
load_mae_B1  = mean(abs(Load_actual - Load_B1));
price_mae_B1 = mean(abs(Price_actual - Price_B1));

pv_mae_B2    = mean(abs(PV_actual - PV_B2));
load_mae_B2  = mean(abs(Load_actual - Load_B2));
price_mae_B2 = mean(abs(Price_actual - Price_B2));

% Best forecasting baseline among persistence, seasonal persistence, FFNN, and LSTM.
% Build the arrays dynamically so disabled benchmarks do not introduce NaNs.
forecast_baseline_names = {'Persistence','Seasonal Persistence'};
pv_baseline_maes    = [pv_mae_B1, pv_mae_B2];
load_baseline_maes  = [load_mae_B1, load_mae_B2];
price_baseline_maes = [price_mae_B1, price_mae_B2];
if RUN_FFNN_BENCHMARK
    forecast_baseline_names{end+1} = 'FFNN';
    pv_baseline_maes(end+1) = pv_error_ffnn;
    load_baseline_maes(end+1) = load_error_ffnn;
    price_baseline_maes(end+1) = price_error_ffnn;
end
if RUN_LSTM_BENCHMARK
    forecast_baseline_names{end+1} = 'LSTM';
    pv_baseline_maes(end+1) = pv_error_lstm;
    load_baseline_maes(end+1) = load_error_lstm;
    price_baseline_maes(end+1) = price_error_lstm;
end
[best_baseline_pv, idx_best_pv]       = min(pv_baseline_maes);
[best_baseline_load, idx_best_load]   = min(load_baseline_maes);
[best_baseline_price, idx_best_price] = min(price_baseline_maes);
best_baseline_pv_name = forecast_baseline_names{idx_best_pv};
best_baseline_load_name = forecast_baseline_names{idx_best_load};
best_baseline_price_name = forecast_baseline_names{idx_best_price};

skill_score_pv = 1 - (pv_error / pv_mae_B2);
skill_score_load = 1 - (load_error / load_mae_B2);
skill_score_price = 1 - (price_error / price_mae_B2);
skill_score_EV_ch = NaN;
skill_score_EV_dis = NaN;

fprintf('\n=== Baseline Comparison ===\n');
fprintf('\n--- B1: Persistence ---\n');
fprintf('  PV MAE:    %.4f kW\n', pv_mae_B1);
fprintf('  Load MAE:  %.4f kW\n', load_mae_B1);
fprintf('  Price MAE: %.4f $/kWh\n', price_mae_B1);

fprintf('\n--- B2: Seasonal Persistence ---\n');
fprintf('  PV MAE:    %.4f kW\n', pv_mae_B2);
fprintf('  Load MAE:  %.4f kW\n', load_mae_B2);
fprintf('  Price MAE: %.4f $/kWh\n', price_mae_B2);

if RUN_FFNN_BENCHMARK
    fprintf('\n--- B3: Custom FFNN Benchmark ---\n');
    fprintf('  PV MAE:    %.4f kW\n', pv_error_ffnn);
    fprintf('  Load MAE:  %.4f kW\n', load_error_ffnn);
    fprintf('  Price MAE: %.4f $/kWh\n', price_error_ffnn);
end

if RUN_LSTM_BENCHMARK
    fprintf('\n--- B4: LSTM Benchmark ---\n');
    fprintf('  PV MAE:    %.4f kW\n', pv_error_lstm);
    fprintf('  Load MAE:  %.4f kW\n', load_error_lstm);
    fprintf('  Price MAE: %.4f $/kWh\n', price_error_lstm);
end

fprintf('\n--- Proposed FCM-TSK Model ---\n');
fprintf('  PV MAE:    %.4f kW\n', pv_error);
fprintf('  Load MAE:  %.4f kW\n', load_error);
fprintf('  Price MAE: %.4f $/kWh\n', price_error);

fprintf('\n--- Skill Score ---\n');
fprintf('  PV Skill Score:    %.4f\n', skill_score_pv);
fprintf('  Load Skill Score:  %.4f\n', skill_score_load);
fprintf('  Price Skill Score: %.4f\n', skill_score_price);
fprintf('  EV Charging/Discharging Skill Score: N/A (rule-based/optimization variable)\n');
fprintf('\n--- Best-Baseline Skill Score Including FFNN and LSTM ---\n');
fprintf('  PV:    best baseline = %s (MAE %.4f), FCM skill = %.4f\n', ...
    best_baseline_pv_name, best_baseline_pv, 1 - pv_error/max(best_baseline_pv,eps));
fprintf('  Load:  best baseline = %s (MAE %.4f), FCM skill = %.4f\n', ...
    best_baseline_load_name, best_baseline_load, 1 - load_error/max(best_baseline_load,eps));
fprintf('  Price: best baseline = %s (MAE %.4f), FCM skill = %.4f\n', ...
    best_baseline_price_name, best_baseline_price, 1 - price_error/max(best_baseline_price,eps));

%%
% V2 (D5): the single-day DM test (24 errors, no HAC/HLN) is not reported;
% per-horizon HLN/HAC DM over all test windows is in analyze_rerun_results_V3.m.
if RUN_SINGLE_DAY_DM
fprintf('\n=== Statistical Comparison (Diebold-Mariano Test) ===\n');

err_fcm_pv = PV_actual - PV_fore;  err_b1_pv  = PV_actual - PV_B1;  err_b2_pv  = PV_actual - PV_B2;
err_fcm_load = Load_actual - Load_fore;  err_b1_load  = Load_actual - Load_B1;  err_b2_load  = Load_actual - Load_B2;
err_fcm_price = Price_actual - Price_fore;  err_b1_price  = Price_actual - Price_B1;  err_b2_price  = Price_actual - Price_B2;
err_ffnn_pv = PV_actual - PV_ffnn_fore;
err_ffnn_load = Load_actual - Load_ffnn_fore;
err_ffnn_price = Price_actual - Price_ffnn_fore;

fprintf('\n--- PV Forecast ---\n');
[dm_pv_b1, p_pv_b1] = dm_test(err_fcm_pv, err_b1_pv, 'FCM vs B1');
[dm_pv_b2, p_pv_b2] = dm_test(err_fcm_pv, err_b2_pv, 'FCM vs B2');
[dm_pv_ffnn, p_pv_ffnn] = dm_test(err_fcm_pv, err_ffnn_pv, 'FCM vs FFNN');
if RUN_LSTM_BENCHMARK
    err_lstm_pv = PV_actual - PV_lstm_fore;
    [dm_pv_lstm, p_pv_lstm] = dm_test(err_fcm_pv, err_lstm_pv, 'FCM vs LSTM');
    fprintf('  PV    FCM vs LSTM: DM = %+.4f, p = %.4f\n', dm_pv_lstm, p_pv_lstm);
end

fprintf('\n--- Load Forecast ---\n');
[dm_ld_b1, p_ld_b1] = dm_test(err_fcm_load, err_b1_load, 'FCM vs B1');
[dm_ld_b2, p_ld_b2] = dm_test(err_fcm_load, err_b2_load, 'FCM vs B2');
[dm_ld_ffnn, p_ld_ffnn] = dm_test(err_fcm_load, err_ffnn_load, 'FCM vs FFNN');
if RUN_LSTM_BENCHMARK
    err_lstm_load = Load_actual - Load_lstm_fore;
    [dm_ld_lstm, p_ld_lstm] = dm_test(err_fcm_load, err_lstm_load, 'FCM vs LSTM');
    fprintf('  Load  FCM vs LSTM: DM = %+.4f, p = %.4f\n', dm_ld_lstm, p_ld_lstm);
end

fprintf('\n--- Price Forecast ---\n');
[dm_pr_b1, p_pr_b1] = dm_test(err_fcm_price, err_b1_price, 'FCM vs B1');
[dm_pr_b2, p_pr_b2] = dm_test(err_fcm_price, err_b2_price, 'FCM vs B2');
[dm_pr_ffnn, p_pr_ffnn] = dm_test(err_fcm_price, err_ffnn_price, 'FCM vs FFNN');
if RUN_LSTM_BENCHMARK
    err_lstm_price = Price_actual - Price_lstm_fore;
    [dm_pr_lstm, p_pr_lstm] = dm_test(err_fcm_price, err_lstm_price, 'FCM vs LSTM');
    fprintf('  Price FCM vs LSTM: DM = %+.4f, p = %.4f\n', dm_pr_lstm, p_pr_lstm);
end

fprintf('\n--- EV Charging/Discharging Forecast ---\n');
fprintf('EV charging/discharging are not claimed as FCM-TSK forecasts in this study.\n');
end

%% --------------------------
% 11) VISUALIZATION - PUBLICATION READY (unchanged figure structure;
%     now fed by the median-cost "representative" run instead of best-of-N)
% --------------------------

% ============================================================
% FIGURE 1: Forecast benchmark comparison (Actual, FCM-TSK, FFNN, LSTM)
% ============================================================
figure('Position', [100, 100, 1050, 340], 'Name', 'Forecast Quality', 'Color', 'w');

subplot(1,3,1);
plot(0:23, PV_actual, 'k-o', 'LineWidth', 1.6, 'MarkerSize', 4, 'DisplayName', 'Actual'); hold on;
plot(0:23, PV_fore, 'b-s', 'LineWidth', 1.5, 'MarkerSize', 4, 'DisplayName', 'HTSK');
if RUN_FFNN_BENCHMARK, plot(0:23, PV_ffnn_fore, 'r--^', 'LineWidth', 1.4, 'MarkerSize', 4, 'DisplayName', 'FFNN'); end
if RUN_LSTM_BENCHMARK, plot(0:23, PV_lstm_fore, 'm-.d', 'LineWidth', 1.4, 'MarkerSize', 4, 'DisplayName', 'LSTM'); end
xlabel({'Time (Hour)','(a)'}); ylabel('PV power (kW)'); grid on; xlim([0 23]); xticks(0:4:23); legend('Location','best','FontSize',8);

subplot(1,3,2);
plot(0:23, Load_actual, 'k-o', 'LineWidth', 1.6, 'MarkerSize', 4, 'DisplayName', 'Actual'); hold on;
plot(0:23, Load_fore, 'b-s', 'LineWidth', 1.5, 'MarkerSize', 4, 'DisplayName', 'HTSK');
if RUN_FFNN_BENCHMARK, plot(0:23, Load_ffnn_fore, 'r--^', 'LineWidth', 1.4, 'MarkerSize', 4, 'DisplayName', 'FFNN'); end
if RUN_LSTM_BENCHMARK, plot(0:23, Load_lstm_fore, 'm-.d', 'LineWidth', 1.4, 'MarkerSize', 4, 'DisplayName', 'LSTM'); end
xlabel({'Time (Hour)','(b)'}); ylabel('Load power (kW)'); grid on; xlim([0 23]); xticks(0:4:23); legend('Location','best','FontSize',8);

subplot(1,3,3);
plot(0:23, Price_actual, 'k-o', 'LineWidth', 1.6, 'MarkerSize', 4, 'DisplayName', 'Actual'); hold on;
plot(0:23, Price_fore, 'b-s', 'LineWidth', 1.5, 'MarkerSize', 4, 'DisplayName', 'HTSK');
if RUN_FFNN_BENCHMARK, plot(0:23, Price_ffnn_fore, 'r--^', 'LineWidth', 1.4, 'MarkerSize', 4, 'DisplayName', 'FFNN'); end
if RUN_LSTM_BENCHMARK, plot(0:23, Price_lstm_fore, 'm-.d', 'LineWidth', 1.4, 'MarkerSize', 4, 'DisplayName', 'LSTM'); end
xlabel({'Time (Hour)','(c)'}); ylabel('Price ($/kWh)'); grid on; xlim([0 23]); xticks(0:4:23); legend('Location','best','FontSize',8);

set(gcf, 'PaperPositionMode', 'auto');
exportgraphics(gcf, 'forecast.eps', 'ContentType', 'vector');

% ============================================================
% FIGURE 2: Power Dispatch Analysis (representative run)
% ============================================================
figure('Position', [100, 100, 900, 900], 'Name', 'Optimal Dispatch', 'Color', 'w');

subplot(3,2,1);
hold on;
area(0:23, PV_fore, 'FaceColor', [1, 0.8, 0.4], 'EdgeColor', 'none', 'DisplayName', 'PV Generation');
plot(0:23, Load_fore, 'k-', 'LineWidth', 2, 'DisplayName', 'Load Demand');
plot(0:23, Load_fore - PV_fore, 'b--', 'LineWidth', 1.5, 'DisplayName', 'Net Load');
xlabel('Time (Hour)', 'FontSize', 10); ylabel('Power (kW)', 'FontSize', 10);
legend('Location', 'northwest', 'FontSize', 8);
text(0.5, -0.3, '(a)', 'Units', 'normalized', 'HorizontalAlignment', 'center');
grid on; box on; xlim([0, 23.5]); xticks(0:4:23);

subplot(3,2,2);
bar(0:23, hist.Pbat, 'FaceColor', [0.2, 0.6, 0.8], 'EdgeColor', 'none', 'DisplayName', 'BESS Power');
ylabel('Power (kW)', 'FontSize', 10);
grid on; xlim([-0.5, 23.5]); ylim([-Pmax-0.3, Pmax+0.3]);
hold on;
plot(xlim, [0, 0], 'k--', 'LineWidth', 1, 'HandleVisibility', 'off');
xlabel('Time (Hour)', 'FontSize', 10); xticks(0:4:23);
text(1, Pmax*0.7, 'DISCHARGE ->', 'Color', 'm', 'FontSize', 8);
text(1, -Pmax*0.7, '<- CHARGE', 'Color', 'r', 'FontSize', 8);
legend('Location', 'best', 'FontSize', 8);
text(0.5, -0.3, '(b)', 'Units', 'normalized', 'HorizontalAlignment', 'center');

subplot(3,2,5);   % V2: panel order matches the published figure
hold on;
bar(0:23, -hist.P_ev_ch, 'FaceColor', [0.2, 0.8, 0.4], 'EdgeColor', 'none', 'DisplayName', 'EV Charging (-Ve)');
bar(0:23, hist.P_ev_dis, 'FaceColor', [0.8, 0.4, 0.2], 'EdgeColor', 'none', 'DisplayName', 'EV V2G Discharge(+Ve)');
ylabel('Power (kW)', 'FontSize', 10);
legend('Location', 'southwest', 'FontSize', 8);
text(0.5, -0.3, '(e)', 'Units', 'normalized', 'HorizontalAlignment', 'center');
grid on; box on; xlim([-0.5, 23.5]); xlabel('Time (Hour)', 'FontSize', 10); xticks(0:4:23);
hold on; plot(xlim, [0, 0], 'k--', 'LineWidth', 1, 'HandleVisibility', 'off');

subplot(3,2,4);
yyaxis left;
bar(0:23, hist.GridPower, 'FaceColor', [0.3, 0.5, 0.7], 'EdgeColor', 'none', 'DisplayName', 'Grid Power');
ylabel('Grid Power (kW)', 'FontSize', 10); ylim([-2, max(hist.GridPower)+1]);
yyaxis right;
plot(0:23, BuyPrice, 'r--', 'LineWidth', 2, 'DisplayName', 'Buy Price');
plot(0:23, SellPrice, 'g:', 'LineWidth', 2, 'DisplayName', 'Sell Price');
ylabel('Price ($/kWh)', 'FontSize', 10);
xlabel('Time (Hour)', 'FontSize', 10);
legend('Location', 'south', 'FontSize', 8);
text(0.5, -0.3, '(d)', 'Units', 'normalized', 'HorizontalAlignment', 'center');
grid on; xlim([0, 23]); xticks(0:4:23);

subplot(3,2,3);
SoC_plot = [SoC0; hist.SoC(:)];
plot(0:24, SoC_plot * 100, 'b-o', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'b', 'DisplayName', 'BESS SoC');
hold on;
yline(SoC_min * 100, 'r--', 'LineWidth', 1.5, ...
      'DisplayName', sprintf('BESS SoC Min (%.0f%%)', SoC_min*100));
yline(SoC_max * 100, 'r--', 'LineWidth', 1.5, ...
      'DisplayName', sprintf('BESS SoC Max (%.0f%%)', SoC_max*100));
xlabel('Time (Hour)', 'FontSize', 10); ylabel('State of Charge (%)', 'FontSize', 10);
legend('Location', 'best', 'FontSize', 8);
text(0.5, -0.3, '(c)', 'Units', 'normalized', 'HorizontalAlignment', 'center');
grid on; xlim([0, 24]); xticks(0:4:24); ylim([0, 100]);

subplot(3,2,6);
EVSoC_plot = [EV_params.EV_SoC0; hist.EV_SoC(:)];
plot(0:24, EVSoC_plot * 100, 'g-s', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'g', 'DisplayName', 'EV SoC');
hold on;
yline(EV_params.EV_SoC_min * 100, 'r--', 'LineWidth', 1.5,'Label', sprintf('EV SoC Min (%.0f%%)', EV_params.EV_SoC_min*100),'HandleVisibility', 'off');
yline(EV_params.EV_SoC_max * 100, 'r--', 'LineWidth', 1.5, 'Label', sprintf('EV SoC Max (%.0f%%)', EV_params.EV_SoC_max*100),'HandleVisibility', 'off');
yline(EV_params.EV_final_soc_req * 100, 'k:', 'LineWidth', 1.5, 'DisplayName', sprintf('Departure Requirement (%.0f%%)', EV_params.EV_final_soc_req*100));
xlabel('Time (Hour)', 'FontSize', 10); ylabel('State of Charge (%)', 'FontSize', 10);
legend('Location', 'best', 'FontSize', 8);
text(0.5, -0.3, '(f)', 'Units', 'normalized', 'HorizontalAlignment', 'center');
grid on; xlim([0, 24]); xticks(0:4:24); ylim([0, 100]);

% ============================================================
% FIGURE 3: PSO Convergence with Confidence Bounds (n=N_VALIDATION_RUNS)
% ============================================================
All_Histories = mrc.s3_all_histories;
valid_cols = sum(All_Histories > 0, 1) > 0;
All_Histories = All_Histories(:, valid_cols);

mean_history = mean(All_Histories, 1);
std_history  = std(All_Histories, 0, 1);
upper_bound = mean_history + std_history;
lower_bound = mean_history - std_history;
iters = 2:length(mean_history);

figure('Position', [100, 100, 500, 400], 'Name', 'PSO Convergence with CI', 'Color', 'w');
fill([iters, fliplr(iters)], [upper_bound(iters), fliplr(lower_bound(iters))], ...
     [0.85, 0.85, 0.95], 'EdgeColor', 'none', 'DisplayName', '\pm1 Std. Dev.');
hold on;
plot(iters, mean_history(iters), 'b-', 'LineWidth', 2, 'DisplayName', sprintf('Mean of %d runs', N_VALIDATION_RUNS));
% NOTE: pso_hist (the representative run's raw convergence trace) may be
% SHORTER than mean_history if that particular run triggered early
% stopping before reaching maxiter -- unlike mean_history, it is not
% padded. Index it with its own range to avoid an out-of-bounds error.
iters_repr = 2:length(pso_hist);
plot(iters_repr, pso_hist(iters_repr), '--', 'Color', [0.85 0.2 0.2], 'LineWidth', 1.2, 'DisplayName', 'Representative (median-cost) run');
xlabel('PSO Iteration', 'FontSize', 12); ylabel('Objective Cost ($)', 'FontSize', 12);
legend('Location', 'northeast'); grid on; box on;
ylim([min(lower_bound(iters))-0.5, max(upper_bound(iters))+0.5]);

final_mean = mean_history(end); final_std = std_history(end);
text(0.65*max(iters), min(lower_bound(iters))+0.3, ...
    sprintf('Final: $%.2f \\pm $%.2f\nCV = %.2f%%', final_mean, final_std, 100*final_std/final_mean), ...
    'FontSize', 10, 'BackgroundColor', 'w', 'EdgeColor', 'k');

% ============================================================
% FIGURE 4: PSO Validation (Multi-Run Consistency) — same content as
% the previous standalone validation figure, sourced from mrc.
% ============================================================
figure('Position', [100, 100, 300, 300], 'Name', 'PSO Convergence Validation: BESS + EV');
semilogy(1:length(pso_hist), pso_hist, 'b-', 'LineWidth', 1.5);
xlabel('Iteration'); ylabel('Best Cost ($) — representative run'); grid on;

% ============================================================
% FIGURE 5: Cost Breakdown Analysis (representative run)
% ============================================================
figure('Name', 'Cost Breakdown','Position', [200, 200, 900, 400], 'Color', 'w');

cost_categories = {'Grid Energy', 'Constraint', 'Degradation', 'Demand', 'Demand Shaping', 'Terminal SoC', 'SoC Smooth'};
cost_values = [hist.grid_energy_cost, hist.other_penalty_cost, ...
               hist.degradation_cost, hist.demand_charge, hist.demand_shaping_penalty, ...
               hist.terminal_soc_penalty, hist.soc_smoothing_penalty];

keep = abs(cost_values) > 1e-6;
cost_categories = cost_categories(keep);
cost_values = cost_values(keep);
cost_percent = 100 * cost_values / sum(cost_values);

subplot(2,1,1);
bar(cost_values, 'FaceColor', [0.3, 0.6, 0.8], 'EdgeColor', 'k', 'LineWidth', 1.2);
set(gca, 'XTickLabel', cost_categories, 'FontSize', 10);
ylabel('Cost ($)', 'FontSize', 11); grid on; box on;
for i = 1:numel(cost_values)
    text(i, cost_values(i) + 1.5, sprintf('$%.2f', cost_values(i)), 'HorizontalAlignment', 'center', 'FontSize', 10);
end
text(0.5, -0.1, '(a)', 'Units', 'normalized', 'HorizontalAlignment', 'center');

subplot(2,1,2);
bar(cost_percent, 'FaceColor', [0.3, 0.7, 0.4], 'EdgeColor', 'k', 'LineWidth', 1.2);
set(gca, 'XTickLabel', cost_categories, 'FontSize', 10);
ylabel('Cost Share (%)', 'FontSize', 11); ylim([0 100]); grid on; box on;
for i = 1:numel(cost_percent)
    text(i, cost_percent(i) + 5, sprintf('%.1f%%', cost_percent(i)), 'HorizontalAlignment', 'center', 'FontSize', 10);
end
text(0.5, -0.1, '(b)', 'Units', 'normalized', 'HorizontalAlignment', 'center');

% ============================================================
% FIGURE A: DE Convergence with Confidence Bounds (n=N_VALIDATION_RUNS)
% ============================================================
All_Histories_DE = mrc_de.s3_all_histories;
valid_cols_de = sum(All_Histories_DE > 0, 1) > 0;
All_Histories_DE = All_Histories_DE(:, valid_cols_de);
mean_hist_de = mean(All_Histories_DE, 1);
std_hist_de  = std(All_Histories_DE, 0, 1);
iters_de = 2:length(mean_hist_de);

figure('Position', [100, 100, 500, 400], 'Name', 'DE Convergence with +/-1 SD Band', 'Color', 'w');
fill([iters_de, fliplr(iters_de)], ...
     [mean_hist_de(iters_de)+std_hist_de(iters_de), fliplr(mean_hist_de(iters_de)-std_hist_de(iters_de))], ...
     [0.95, 0.85, 0.85], 'EdgeColor', 'none', 'DisplayName', '\pm1 Std. Dev.');
hold on;
plot(iters_de, mean_hist_de(iters_de), 'r-', 'LineWidth', 2, 'DisplayName', sprintf('DE mean of %d runs', N_VALIDATION_RUNS));
% NOTE: mrc_de.s3_repr_convergence (the representative run's raw trace)
% may be SHORTER than mean_hist_de if that run triggered early stopping
% before reaching maxgen -- unlike mean_hist_de, it is not padded. Index
% it with its own range to avoid an out-of-bounds error.
iters_de_repr = 2:length(mrc_de.s3_repr_convergence);
plot(iters_de_repr, mrc_de.s3_repr_convergence(iters_de_repr), '--', 'Color', [0.5 0 0], 'LineWidth', 1.2, 'DisplayName', 'DE representative run');
xlabel('DE Generation', 'FontSize', 12); ylabel('Objective Cost ($)', 'FontSize', 12);
legend('Location', 'northeast'); grid on; box on;
final_mean_de = mean_hist_de(end); final_std_de = std_hist_de(end);
text(0.65*max(iters_de), min(mean_hist_de(iters_de)-std_hist_de(iters_de))+0.3, ...
    sprintf('Final: $%.2f \\pm $%.2f\nCV = %.2f%%', final_mean_de, final_std_de, 100*final_std_de/final_mean_de), ...
    'FontSize', 10, 'BackgroundColor', 'w', 'EdgeColor', 'k');
% ============================================================
% FIGURE B: PSO vs DE Convergence Overlay (BESS+EV problem)
% ============================================================
% ---- PSO series ----
All_Histories = mrc.s3_all_histories;
valid_cols = sum(All_Histories > 0, 1) > 0;
All_Histories = All_Histories(:, valid_cols);
mean_history = mean(All_Histories, 1);
std_history  = std(All_Histories, 0, 1);
iters = 2:length(mean_history);

% ---- DE series ----
All_Histories_DE = mrc_de.s3_all_histories;
valid_cols_de = sum(All_Histories_DE > 0, 1) > 0;
All_Histories_DE = All_Histories_DE(:, valid_cols_de);
mean_hist_de = mean(All_Histories_DE, 1);
std_hist_de  = std(All_Histories_DE, 0, 1);
iters_de = 2:length(mean_hist_de);

figure('Position', [100, 100, 600, 450], 'Name', 'PSO vs DE Convergence with CI', 'Color', 'w');
hold on;

% PSO band + mean
fill([iters, fliplr(iters)], ...
     [mean_history(iters)+std_history(iters), fliplr(mean_history(iters)-std_history(iters))], ...
     [0.85, 0.85, 0.95], 'EdgeColor', 'none', 'FaceAlpha', 0.6, ...
     'DisplayName', 'PSO $\pm1$ Std. Dev.');
plot(iters, mean_history(iters), 'b-', 'LineWidth', 2, ...
     'DisplayName', sprintf('PSO mean of %d runs', N_VALIDATION_RUNS));

% DE band + mean
fill([iters_de, fliplr(iters_de)], ...
     [mean_hist_de(iters_de)+std_hist_de(iters_de), fliplr(mean_hist_de(iters_de)-std_hist_de(iters_de))], ...
     [0.95, 0.85, 0.85], 'EdgeColor', 'none', 'FaceAlpha', 0.6, ...
     'DisplayName', 'DE $\pm1$ Std. Dev.');
plot(iters_de, mean_hist_de(iters_de), 'r-', 'LineWidth', 2, ...
     'DisplayName', sprintf('DE mean of %d runs', N_VALIDATION_RUNS));

xlabel('Iteration / Generation', 'FontSize', 12);
ylabel('Objective Cost ($)', 'FontSize', 12);
legend('Location', 'northeast', 'Interpreter', 'latex');
grid on; box on;

y_lo = min([mean_history(iters)-std_history(iters), mean_hist_de(iters_de)-std_hist_de(iters_de)]);
y_hi = max([mean_history(iters)+std_history(iters), mean_hist_de(iters_de)+std_hist_de(iters_de)]);
ylim([y_lo - 0.5, y_hi + 0.5]);

final_mean = mrc.s3_mean;         final_std = mrc.s3_std;
final_mean_de = mrc_de.s3_mean;   final_std_de = mrc_de.s3_std;
text(0.47*max([iters, iters_de]), y_hi - 0.28*(y_hi-y_lo), ...
    sprintf('PSO final: $%.2f \\pm $%.2f (CV %.2f%%)\nDE final:  $%.2f \\pm $%.2f (CV %.2f%%)', ...
    final_mean, final_std, 100*final_std/final_mean, ...
    final_mean_de, final_std_de, 100*final_std_de/final_mean_de), ...
    'FontSize', 10, 'BackgroundColor', 'w', 'EdgeColor', 'k');


% ============================================================
% FIGURE C: Grouped Bar Chart, PSO vs DE, with error bars (headline figure)
% ============================================================
figure('Position', [100, 100, 600, 400], 'Name', 'PSO vs DE Cost Comparison', 'Color', 'w');
means_grouped = [mrc.s2_mean, mrc_de.s2_mean; mrc.s3_mean, mrc_de.s3_mean];
stds_grouped  = [mrc.s2_std,  mrc_de.s2_std;  mrc.s3_std,  mrc_de.s3_std];
b = bar(means_grouped, 'grouped');
b(1).FaceColor = [0.2 0.5 0.8]; b(2).FaceColor = [0.8 0.3 0.3];
hold on;
ngroups = size(means_grouped,1); nbars = size(means_grouped,2);
groupwidth = min(0.8, nbars/(nbars+1.5));
for i = 1:nbars
    x = (1:ngroups) - groupwidth/2 + (2*i-1)*groupwidth/(2*nbars);
    errorbar(x, means_grouped(:,i), stds_grouped(:,i), 'k.', 'LineWidth', 1.2);
end
set(gca, 'XTickLabel', {'BESS Only', 'BESS + EV'}, 'FontSize', 10);
ylabel('Mean Daily Cost ($) \pm 1 Std. Dev.', 'FontSize', 11);
legend({'PSO','DE'}, 'Location', 'best');
yline(zeroCost, 'k--', 'Grid+uncontrolled-EV baseline');
grid on; title(sprintf('PSO vs DE across %d matched-seed runs', N_VALIDATION_RUNS));

% ============================================================
% FIGURE D: Boxplot of Cost Distributions, PSO vs DE
% ============================================================
figure('Position', [100, 100, 600, 400], 'Name', 'Cost Distribution: PSO vs DE', 'Color', 'w');
all_costs_matrix = [mrc.s2_all_costs, mrc_de.s2_all_costs, mrc.s3_all_costs, mrc_de.s3_all_costs];
boxplot(all_costs_matrix, {'PSO-BESS','DE-BESS','PSO-BESS+EV','DE-BESS+EV'});
ylabel('Daily Cost ($)', 'FontSize', 11);
yline(zeroCost, 'r--', 'Grid+uncontrolled-EV baseline');
grid on; title(sprintf('Cost distribution across %d runs per algorithm/strategy', N_VALIDATION_RUNS));

fprintf('\n========================================\n');
fprintf('VISUALIZATION COMPLETE\n');
fprintf('========================================\n');
fprintf('Generated figures:\n');
fprintf('  Figure(s) 0a-0c: Actual-model MFs (FIX #4) + illustrative-only MFs (relabeled)\n');
fprintf('  Figure 1: Forecast Quality and SoC Trajectories\n');
fprintf('  Figure 2: Optimal Dispatch Results (representative/median run, PSO)\n');
fprintf('  Figure 3: PSO Convergence Analysis (mean +/- std over %d runs)\n', N_VALIDATION_RUNS);
fprintf('  Figure 4: PSO Validation (representative run trace)\n');
fprintf('  Figure 5: Cost Breakdown Analysis (representative run, PSO)\n');
fprintf('  Figure A: DE Convergence Analysis (mean +/- std over %d runs)\n', N_VALIDATION_RUNS);
fprintf('  Figure B: PSO vs DE Convergence Overlay (BESS+EV)\n');
fprintf('  Figure C: PSO vs DE Mean Cost Comparison (grouped bar, error bars)\n');
fprintf('  Figure D: PSO vs DE Cost Distribution (boxplot)\n');

%% Figure: Forecast Error Distribution Comparison
figure('Position', [100, 100, 1050, 700], 'Name', 'Forecast Error Distribution', 'Color', 'w');

subplot(2,3,1);
errors_fcm = abs(PV_actual - PV_fore); errors_b2 = abs(PV_actual - PV_B2); errors_b1 = abs(PV_actual - PV_B1);
boxplot([errors_fcm(:), errors_b2(:), errors_b1(:)], {'FCM-TSK', 'Seasonal', 'Persistence'});
ylabel('PV Forecast Error (kW)', 'FontSize', 11); grid on; hold on;
plot(1, mean(errors_fcm), 'r^', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
plot(2, mean(errors_b2), 'r^', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
plot(3, mean(errors_b1), 'r^', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
text(0.5, -0.2, '(a)', 'Units', 'normalized', 'HorizontalAlignment', 'center');

subplot(2,3,2);
errors_fcm = abs(Load_actual - Load_fore); errors_b2 = abs(Load_actual - Load_B2); errors_b1 = abs(Load_actual - Load_B1);
boxplot([errors_fcm(:), errors_b2(:), errors_b1(:)], {'FCM-TSK', 'Seasonal', 'Persistence'});
ylabel('Load Forecast Error (kW)', 'FontSize', 11); grid on; hold on;
plot(1, mean(errors_fcm), 'r^', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
plot(2, mean(errors_b2), 'r^', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
plot(3, mean(errors_b1), 'r^', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
text(0.5, -0.2, '(b)', 'Units', 'normalized', 'HorizontalAlignment', 'center');

subplot(2,3,3);
errors_fcm = abs(Price_actual - Price_fore); errors_b2 = abs(Price_actual - Price_B2); errors_b1 = abs(Price_actual - Price_B1);
boxplot([errors_fcm(:), errors_b2(:), errors_b1(:)], {'FCM-TSK', 'Seasonal', 'Persistence'});
ylabel('Price Forecast Error ($/kWh)', 'FontSize', 11); grid on; hold on;
plot(1, mean(errors_fcm), 'r^', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
plot(2, mean(errors_b2), 'r^', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
plot(3, mean(errors_b1), 'r^', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
text(0.5, -0.2, '(c)', 'Units', 'normalized', 'HorizontalAlignment', 'center');

% V2: single-day DM p-values removed (panel e of V1); per-horizon DM
% results are plotted by analyze_rerun_results_V3.m.
subplot(2,3,[4 5]);
improvements = 100 * [1 - pv_error/pv_mae_B2, 1 - load_error/load_mae_B2, 1 - price_error/price_mae_B2];
bar(improvements, 'FaceColor', [0.2, 0.6, 0.8]);
set(gca, 'XTickLabel', {'PV', 'Load', 'Price'}, 'FontSize', 10);
ylabel('MAE reduction vs seasonal persistence (%)', 'FontSize', 11); grid on;
yline(0, 'k-');
text(0.5, -0.2, '(d)', 'Units', 'normalized', 'HorizontalAlignment', 'center');

subplot(2,3,6);
avg_improvement = mean(improvements);
bar(avg_improvement, 'FaceColor', [0.3, 0.7, 0.4]);
ylabel('Average MAE reduction (%)', 'FontSize', 11);
set(gca, 'XTickLabel', {'Average'}, 'FontSize', 10); grid on;
text(1, avg_improvement, sprintf('%.1f%%', avg_improvement), 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontWeight', 'bold');
text(0.5, -0.2, '(e)', 'Units', 'normalized', 'HorizontalAlignment', 'center');

%% Generate Contribution Summary Table
fprintf('\n========================================\n');
fprintf('MAIN CONTRIBUTIONS SUMMARY TABLE\n');
fprintf('========================================\n');

fprintf('\n%-25s | %-15s | %-15s | %-15s\n', 'Metric', 'FCM-TSK', 'Best Baseline', 'Improvement');
fprintf('%-25s-+-%-15s-+-%-15s-+-%-15s\n', repmat('-',1,25), repmat('-',1,15), repmat('-',1,15), repmat('-',1,15));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'PV MAE (kW)', sprintf('%.4f', pv_error), sprintf('%.4f (%s)', best_baseline_pv, best_baseline_pv_name), sprintf('%.1f%%', 100*(1-pv_error/max(best_baseline_pv,eps))));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Load MAE (kW)', sprintf('%.4f', load_error), sprintf('%.4f (%s)', best_baseline_load, best_baseline_load_name), sprintf('%.1f%%', 100*(1-load_error/max(best_baseline_load,eps))));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Price MAE ($/kWh)', sprintf('%.4f', price_error), sprintf('%.4f (%s)', best_baseline_price, best_baseline_price_name), sprintf('%.1f%%', 100*(1-price_error/max(best_baseline_price,eps))));

fprintf('%-25s | %-15s | %-15s | %-15s\n', sprintf('Economic Metric (n=%d)', N_VALIDATION_RUNS), 'Mean Value', 'Baseline', 'Mean Improvement');
fprintf('%-25s-+-%-15s-+-%-15s-+-%-15s\n', repmat('-',1,25), repmat('-',1,15), repmat('-',1,15), repmat('-',1,15));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Daily Cost ($)', sprintf('%.2f', mrc.s3_mean), sprintf('%.2f', zeroCost), sprintf('%.1f%%', 100*(zeroCost-mrc.s3_mean)/abs(zeroCost)));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Daily Savings ($)', sprintf('%.2f', zeroCost-mrc.s3_mean), '-', '-');
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Best observed cost ($)', sprintf('%.2f', mrc.s3_min), '-', sprintf('(of %d runs)', N_VALIDATION_RUNS));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Worst observed cost ($)', sprintf('%.2f', mrc.s3_max), '-', sprintf('(of %d runs)', N_VALIDATION_RUNS));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Demand Charge ($)', sprintf('%.2f', proposed_demand_charge), sprintf('%.2f', baseline_demand_charge), sprintf('%.1f%%', demand_charge_reduction));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Peak Demand (kW)', sprintf('%.2f', proposed_peak_demand), sprintf('%.2f', baseline_peak_demand), sprintf('%.1f%%', 100*(baseline_peak_demand-proposed_peak_demand)/baseline_peak_demand));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'BESS Cycles (day)', sprintf('%.2f', hist.equivalent_cycles), '-', '-');
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Final EV SoC (%)', sprintf('%.1f', hist.EV_SoC(end)*100), '70% req.', 'OK');
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'DE Daily Cost ($)', sprintf('%.2f', mrc_de.s3_mean), sprintf('%.2f', zeroCost), sprintf('%.1f%%', 100*(zeroCost-mrc_de.s3_mean)/abs(zeroCost)));

if RUN_SINGLE_DAY_DM
fprintf('\n%-25s | %-15s | %-15s | %-15s\n', 'Statistical Test', 'DM Statistic', 'p-value', 'Significant');
fprintf('%-25s-+-%-15s-+-%-15s-+-%-15s\n', repmat('-',1,25), repmat('-',1,15), repmat('-',1,15), repmat('-',1,15));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'PV (FCM vs B1)', sprintf('%.4f', dm_pv_b1), sprintf('%.4f', p_pv_b1), sig_label(p_pv_b1));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'PV (FCM vs B2)', sprintf('%.4f', dm_pv_b2), sprintf('%.4f', p_pv_b2), sig_label(p_pv_b2));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'PV (FCM vs FFNN)', sprintf('%.4f', dm_pv_ffnn), sprintf('%.4f', p_pv_ffnn), sig_label(p_pv_ffnn));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Load (FCM vs B1)', sprintf('%.4f', dm_ld_b1), sprintf('%.4f', p_ld_b1), sig_label(p_ld_b1));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Load (FCM vs B2)', sprintf('%.4f', dm_ld_b2), sprintf('%.4f', p_ld_b2), sig_label(p_ld_b2));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Load (FCM vs FFNN)', sprintf('%.4f', dm_ld_ffnn), sprintf('%.4f', p_ld_ffnn), sig_label(p_ld_ffnn));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Price (FCM vs B1)', sprintf('%.4f', dm_pr_b1), sprintf('%.4f', p_pr_b1), sig_label(p_pr_b1));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Price (FCM vs B2)', sprintf('%.4f', dm_pr_b2), sprintf('%.4f', p_pr_b2), sig_label(p_pr_b2));
fprintf('%-25s | %-15s | %-15s | %-15s\n', 'Price (FCM vs FFNN)', sprintf('%.4f', dm_pr_ffnn), sprintf('%.4f', p_pr_ffnn), sig_label(p_pr_ffnn));
end

fprintf('\n%-25s | %-15s\n', 'Dispatch Test', 'p-value (paired signrank)');
fprintf('%-25s-+-%-15s\n', repmat('-',1,25), repmat('-',1,15));
fprintf('%-25s | %-15s\n', 'Strategy3 vs Strategy2', sprintf('%.4f', mrc.p_s3_vs_s2));
fprintf('%-25s | %-15s\n', 'PSO vs DE (BESS only)', sprintf('%.4f', p_pso_vs_de_bess));
fprintf('%-25s | %-15s\n', 'PSO vs DE (BESS+EV)', sprintf('%.4f', p_pso_vs_de_bessev));

fprintf('\nNote: economic headline figures are now MEAN of %d matched-seed PSO/DE runs, not a cherry-picked best run.\n', N_VALIDATION_RUNS);
fprintf('========================================\n');



%% ============================================================
% V2: TEST-WINDOW FORECAST ARCHIVE (every test window) -- D5, D12, D7
% ============================================================
% Forecasts of all models for every test window (one per forecast origin),
% with identical post-processing. Used by analyze_rerun_results_V3.m for the
% per-horizon HLN/HAC Diebold-Mariano tests and for MAE/RMSE/nMAE.
fprintf('\n============================================================\n');
fprintf('Forecasting all %d test windows (identical post-processing)\n', numel(idx_test));
fprintf('============================================================\n');
TW = forecast_all_test_windows(t_target(idx_test), D, M);
tw_vars = {'PV', 'Load', 'Price'};
tw_mods = {'fcm', 'fcm_raw', 'ffnn', 'lstm', 'b1', 'b2', 'ridge'};
for j = 1:numel(tw_vars)
    for i = 1:numel(tw_mods)
        st = err_stats(TW.actual.(tw_vars{j}), TW.(tw_mods{i}).(tw_vars{j}));
        fprintf('  %-5s %-8s MAE %.4f  RMSE %.4f  nMAE %6.2f%%\n', tw_vars{j}, tw_mods{i}, st.mae, st.rmse, st.nmae);
    end
end
fprintf('  Plausibility screen over %d windows: soft load flags %d, soft price flags %d, clipped FCM load/price hours %d/%d, clipped FFNN hours %d, clipped LSTM hours %d\n', ...
    numel(TW.t0), sum(TW.soft_load), sum(TW.soft_price), sum(TW.clip_load), sum(TW.clip_price), sum(TW.clip_ffnn), sum(TW.clip_lstm));

%% ============================================================
% V2: MULTI-DAY EVALUATION (all midnight-start test days)
% ============================================================
T_multiday = table();
dayResults = {};
selected_t0 = [];
if RUN_MULTIDAY_EVALUATION
    test_start_indices_all = t_target(idx_test);
    md_mask = hod_all(test_start_indices_all) == 0;
    candidate_t0 = test_start_indices_all(md_mask);
    candidate_t0 = candidate_t0(candidate_t0 + PRED_HORIZON - 1 <= numel(PV_hist));
    nAvailable = numel(candidate_t0);
    if MULTIDAY_USE_ALL_DAYS
        sel_idx = 1:nAvailable;
    elseif strcmpi(MULTIDAY_DAY_SELECTION, "first")
        sel_idx = 1:min(MULTIDAY_N_DAYS, nAvailable);
    else
        sel_idx = unique(round(linspace(1, nAvailable, min(MULTIDAY_N_DAYS, nAvailable))));
    end
    selected_t0 = candidate_t0(sel_idx);
    nDays = numel(selected_t0);

    cfg = struct();
    cfg.battery_params = battery_params;
    cfg.EV_params = EV_params;
    cfg.swarm_size = SWARM_SIZE;  cfg.maxiter = PSO_MAXITER;
    cfg.w_inertia = W_INERTIA;    cfg.c1 = C1;  cfg.c2 = C2;
    cfg.vel_clamp_factor = VEL_CLAMP_FACTOR;
    cfg.n_runs = MULTIDAY_N_RUNS; cfg.warm_start_frac = WARM_START_FRAC;
    cfg.de_F = DE_F;  cfg.de_CR = DE_CR;  cfg.de_std_F = DE_STD_F;
    cfg.include_de = MULTIDAY_INCLUDE_DE;
    cfg.run_de_standard = RUN_DE_STANDARD;
    cfg.run_s3a = RUN_S3A_NO_V2G;
    cfg.run_repair_off = RUN_REPAIR_OFF;
    cfg.run_oracle = RUN_ORACLE_DISPATCH;
    cfg.run_persistence = RUN_PERSIST_DISPATCH;
    cfg.run_ridge_dispatch = RUN_RIDGE_DISPATCH;
    cfg.run_rho_sweep = RUN_RHO_SWEEP;
    cfg.rho_sweep = RHO_SWEEP;
    cfg.sweep_n_runs = SWEEP_N_RUNS;
    cfg.pso_algo = ALGO_PSO;  cfg.de_algo = ALGO_DE;  cfg.de_std_algo = ALGO_DE_STD;
    cfg.seed_base = SEED_BASE;

    fprintf('\n############################################################\n');
    fprintf('## MULTI-DAY EVALUATION (%d of %d available days, %d runs/day)\n', nDays, nAvailable, MULTIDAY_N_RUNS);
    fprintf('############################################################\n');

    dayResults = cell(nDays, 1);
    parfor (d = 1:nDays, MULTIDAY_PARFOR_WORKERS)
        cfg_d = cfg;
        cfg_d.seed_base = SEED_BASE + 10000*d;   % independent, reproducible per day
        dayResults{d} = evaluate_one_multiday_dispatch(selected_t0(d), D, M, cfg_d);
    end

    % ---- Per-day summary table (one row per day) ----
    cols = { ...
        'FCM_PV_MAE',   @(r) r.err.fcm.PV.mae;    'FCM_Load_MAE',  @(r) r.err.fcm.Load.mae;   'FCM_Price_MAE',  @(r) r.err.fcm.Price.mae; ...
        'FCM_PV_RMSE',  @(r) r.err.fcm.PV.rmse;   'FCM_Load_RMSE', @(r) r.err.fcm.Load.rmse;  'FCM_Price_RMSE', @(r) r.err.fcm.Price.rmse; ...
        'FCM_RawPrice_MAE', @(r) r.err.fcm_raw.Price.mae; ...
        'FFNN_PV_MAE',  @(r) r.err.ffnn.PV.mae;   'FFNN_Load_MAE', @(r) r.err.ffnn.Load.mae;  'FFNN_Price_MAE', @(r) r.err.ffnn.Price.mae; ...
        'LSTM_PV_MAE',  @(r) r.err.lstm.PV.mae;   'LSTM_Load_MAE', @(r) r.err.lstm.Load.mae;  'LSTM_Price_MAE', @(r) r.err.lstm.Price.mae; ...
        'B2_PV_MAE',    @(r) r.err.b2.PV.mae;     'B2_Load_MAE',   @(r) r.err.b2.Load.mae;    'B2_Price_MAE',   @(r) r.err.b2.Price.mae; ...
        'Ridge_PV_MAE', @(r) r.err.ridge.PV.mae;  'Ridge_Load_MAE', @(r) r.err.ridge.Load.mae; 'Ridge_Price_MAE', @(r) r.err.ridge.Price.mae; ...
        'S1_J', @(r) r.s1.J;  'S1_Monetary', @(r) r.s1.monetary;  'S1_ExPost_Monetary', @(r) r.s1_ex.monetary; ...
        'S2_PSO_J_Mean', @(r) fmean(r.pso, 's2_all_costs');  'S2_PSO_Monetary', @(r) fmean(r.pso, 's2_monetary'); ...
        'S2_PSO_ExPost_Monetary', @(r) fmean(r.pso, 's2_ex_monetary'); ...
        'S3_PSO_J_Mean', @(r) fmean(r.pso, 's3_all_costs');  'S3_PSO_J_Std', @(r) r.s3_std; ...
        'S3_PSO_Monetary', @(r) fmean(r.pso, 's3_monetary');  'S3_PSO_ExPost_Monetary', @(r) fmean(r.pso, 's3_ex_monetary'); ...
        'S3_PSO_SavingsPct_J', @(r) r.s3_savings_pct; ...
        'S3_PSO_SavingsPct_Monetary', @(r) 100*(r.s1.monetary - fmean(r.pso, 's3_monetary'))/r.s1.monetary; ...
        'S3_PSO_SavingsPct_ExPost', @(r) 100*(r.s1_ex.monetary - fmean(r.pso, 's3_ex_monetary'))/r.s1_ex.monetary; ...
        'P_S3_vs_S2', @(r) r.p_s3_vs_s2; ...
        'EV_Charge_kWh', @(r) r.ev_ch_mean;  'EV_Discharge_kWh', @(r) r.ev_dis_mean;  'EV_FinalSoC_pct', @(r) 100*r.ev_final_soc_mean; ...
        'V2G_Service_kWh_Mean', @(r) r.v2g_mean; ...
        'BaselinePeak_kW', @(r) r.baseline_peak;  'ProposedPeak_kW_Mean', @(r) r.proposed_peak_mean;  'PeakReduction_pct', @(r) r.peak_reduction_pct; ...
        'DE_S3_J_Mean', @(r) fmean(r.de, 's3_all_costs');  'DE_S3_Monetary', @(r) fmean(r.de, 's3_monetary'); ...
        'DE_S3_ExPost_Monetary', @(r) fmean(r.de, 's3_ex_monetary'); ...
        'DEstd_S3_J_Mean', @(r) fmean(r.de_std, 's3_all_costs'); ...
        'S3a_NoV2G_Monetary', @(r) fmean(r.s3a, 's3_monetary');  'S3a_NoV2G_ExPost_Monetary', @(r) fmean(r.s3a, 's3_ex_monetary'); ...
        'RepairOff_Repaired_Monetary', @(r) fmean(r.repair_off, 's3_rep_monetary'); ...
        'RepairOff_InfeasibleRuns', @(r) sum(r.repair_off.s3_soc_viol > 1e-6); ...
        'Oracle_S2_Monetary', @(r) fmean(r.oracle, 's2_monetary');  'Oracle_S3_Monetary', @(r) fmean(r.oracle, 's3_monetary'); ...
        'Persist_S3_ExPost_Monetary', @(r) fmean(r.persist, 's3_ex_monetary'); ...
        'Ridge_S3_ExPost_Monetary', @(r) fmean(r.ridge_disp, 's3_ex_monetary'); ...
        'PSO_NFE_S3', @(r) fmean(r.pso, 's3_nfe');  'DE_NFE_S3', @(r) fmean(r.de, 's3_nfe'); ...
        'Screen_Triggers', @(r) sum(r.screen)};
    nC = size(cols, 1);
    vals = nan(nDays, nC);
    md_date = NaT(nDays, 1);
    for d = 1:nDays
        md_date(d) = dayResults{d}.date;
        for k = 1:nC
            vals(d, k) = safe_eval(cols{k, 2}, dayResults{d});
        end
    end
    T_multiday = array2table(vals, 'VariableNames', cols(:, 1)');
    T_multiday = addvars(T_multiday, md_date, 'Before', 1, 'NewVariableNames', 'Date');
    if MULTIDAY_SAVE_CSV
        out_csv = fullfile(script_dir, sprintf('multiday_results_%ddays_%druns_V3.csv', nDays, MULTIDAY_N_RUNS));
        writetable(T_multiday, out_csv);
        fprintf('\nSaved multi-day table: %s\n', out_csv);
    end

    fprintf('\n============================================================\n');
    fprintf('MULTI-DAY SUMMARY (%d days, %d runs/day) -- full statistics: analyze_rerun_results_V3.m\n', nDays, MULTIDAY_N_RUNS);
    fprintf('============================================================\n');
    show = {'FCM_PV_MAE','FCM_Load_MAE','FCM_Price_MAE','FFNN_PV_MAE','FFNN_Load_MAE','FFNN_Price_MAE', ...
            'LSTM_PV_MAE','LSTM_Load_MAE','LSTM_Price_MAE','B2_PV_MAE','B2_Load_MAE','B2_Price_MAE', ...
            'S1_Monetary','S2_PSO_Monetary','S3_PSO_Monetary','S1_ExPost_Monetary','S2_PSO_ExPost_Monetary', ...
            'S3_PSO_ExPost_Monetary','S3_PSO_SavingsPct_Monetary','S3_PSO_SavingsPct_ExPost','DE_S3_Monetary', ...
            'S3a_NoV2G_Monetary','Oracle_S3_Monetary','Persist_S3_ExPost_Monetary','Ridge_S3_ExPost_Monetary', ...
            'Ridge_PV_MAE','Ridge_Load_MAE','Ridge_Price_MAE','V2G_Service_kWh_Mean', ...
            'PeakReduction_pct','PSO_NFE_S3','DE_NFE_S3','Screen_Triggers'};
    for k = 1:numel(show)
        v = T_multiday.(show{k});
        fprintf('  %-28s mean %10.4f  std %9.4f  [%9.4f, %9.4f]\n', show{k}, mean(v, 'omitnan'), std(v, 'omitnan'), min(v), max(v));
    end
end

%% ============================================================
% V2: SAVE EVERYTHING NEEDED BY analyze_rerun_results_V3.m
% ============================================================
R = struct();
R.version = 'V3';
R.created = char(datetime('now'));
R.settings = struct('DEMAND_RATE_MONTH', DEMAND_RATE_MONTH, 'demand_charge_rate', demand_charge_rate, ...
    'RHO_SWEEP', RHO_SWEEP, 'BESS_CAPEX_PER_KWH', BESS_CAPEX_PER_KWH, 'Ecap', Ecap, ...
    'BESS_CYCLE_LIFE', BESS_CYCLE_LIFE, 'EV_PACK_COST_PER_KWH', EV_PACK_COST_PER_KWH, 'EV_CYCLE_LIFE', EV_CYCLE_LIFE, ...
    'BESS_DEG_PER_CYCLE', BESS_DEG_PER_CYCLE, 'EV_DEG_PER_CYCLE', EV_params.ev_degradation_cost, ...
    'SWARM_SIZE', SWARM_SIZE, 'PSO_MAXITER', PSO_MAXITER, 'PSO_PATIENCE', PSO_PATIENCE, 'DE_PATIENCE', DE_PATIENCE, ...
    'DE_STD_F', DE_STD_F, 'N_VALIDATION_RUNS', N_VALIDATION_RUNS, 'MULTIDAY_N_RUNS', MULTIDAY_N_RUNS, ...
    'SWEEP_N_RUNS', SWEEP_N_RUNS, 'LSTM_EXEC_ENV', LSTM_EXEC_ENV, 'PRED_HORIZON', PRED_HORIZON);
R.stageA = struct('pv_k', pv_k_selected, 'load_k', load_k_selected, 'price_k', price_k_selected, ...
    'pv_keff', pv_keff, 'load_keff', load_keff, 'price_keff', price_keff, ...
    'pv_nmerged', pv_nmerged, 'load_nmerged', load_nmerged, 'price_nmerged', price_nmerged, ...
    'pv_lambda', pv_lambda_selected, 'load_lambda', load_lambda_selected, 'price_lambda', price_lambda_selected, ...
    'ffnn_best_epoch', ffnn_best_epoch, 'lstm_best_epoch', lstm_best_epoch, ...
    'firing', 'htsk', 'htsk_valmse', htsk_valmse, 'ridge_valmse', ridge_valmse, ...
    'pv_ridge_lambda', pv_ridge_lambda, 'load_ridge_lambda', load_ridge_lambda, 'price_ridge_lambda', price_ridge_lambda);
[R.firing, R.rule_hour] = htsk_firing_report({pv_final_all, load_final_all, price_final_all}, ...
    X_all_n(idx_test,:), mod(D.hod(t_target(idx_test)) + (0:PRED_HORIZON-1), 24));
R.models = struct('htsk', {{pv_final_all, load_final_all, price_final_all}}, ...
    'ridge', {{pv_ridge_all, load_ridge_all, price_ridge_all}});
R.pe = struct('selected', PE, 'grid', PE_GRID, 'val_mae_raw', pe_val_mae_raw, ...
    'val_mae_v1', pe_val_mae_v1, 'val_mae_selected', pe_val_mae_sel);
R.pe_table = pe_table;
R.TW = TW;
R.single = struct('date', char(datetime(ts(t0), 'Format', 'yyyy-MM-dd')), 't0', t0, ...
    's1_J', zeroCost, 's1_monetary', s1_mon, 's1_ex_monetary', s1_ex.monetary, 's1_peak', hist_s1.peak_import);
R.single_pso = strip_mrc(mrc);
R.single_de  = strip_mrc(mrc_de);
R.single_repr_hist = hist;
R.days = dayResults;
R.selected_t0 = selected_t0;
R.T_multiday = T_multiday;
save(RESULTS_MAT, 'R', '-v7');
fprintf('\nSaved results archive: %s\n', RESULTS_MAT);
diary off;

%% ==========================
% LOCAL FUNCTIONS
% ==========================





function Xseq = flat_inputs_to_lstm_sequences(Xflat, LAGS, n_cal_feat)
% Converts [N x (5*LAGS+nCal)] block-ordered inputs into N cell sequences.
% Sequence channels: PV, Load, Price, EV SoC, vehicle count, then calendar.
    if isvector(Xflat), Xflat = reshape(Xflat,1,[]); end
    N = size(Xflat,1);
    expected = 5*LAGS+n_cal_feat;
    if size(Xflat,2) ~= expected
        error('LSTM input conversion expected %d features, received %d.',expected,size(Xflat,2));
    end
    Xseq = cell(N,1);
    for i=1:N
        seq = zeros(5+n_cal_feat,LAGS);
        for v=1:5
            cols=(v-1)*LAGS+(1:LAGS);
            seq(v,:)=Xflat(i,cols);
        end
        cal=Xflat(i,5*LAGS+(1:n_cal_feat)).';
        seq(6:end,:)=repmat(cal,1,LAGS);
        % The first two calendar channels are target-hour sin/cos. Rebuild
        % their historical values over the 24 lag positions instead of
        % repeating one constant value at every time step.
        if n_cal_feat >= 2
            theta_target = atan2(cal(1),cal(2));
            lag_from_target = LAGS:-1:1;
            theta_hist = theta_target - 2*pi*lag_from_target/24;
            seq(6,:) = sin(theta_hist);
            seq(7,:) = cos(theta_hist);
        end
        Xseq{i}=seq;
    end
end


function Yhat = lstm_predict_batch(Xseq,model)
    Yhat_n=predict(model.net,Xseq,'MiniBatchSize',256);
    if isvector(Yhat_n), Yhat_n=reshape(Yhat_n,1,[]); end
    Yhat = Yhat_n .* model.y_sd + model.y_mu;
end


function Yhat = ffnn_predict_batch(X, model)
% Predict in original target units.
    Yhat_n = ffnn_forward_raw(double(X), model.W, model.b);
    Yhat = Yhat_n .* model.y_sd + model.y_mu;
end

function Yhat = ffnn_forward_raw(X, W, b)
% Forward pass returning normalized output units.
    A = double(X);
    nLayers = numel(W);
    for l = 1:nLayers
        Z = A * W{l} + b{l};
        if l < nLayers
            A = max(0, Z);
        else
            A = Z;
        end
    end
    Yhat = A;
end


function label = sig_label(p_value)
    if p_value < 0.05
        label = 'Yes';
    elseif p_value < 0.10
        label = 'Borderline';
    else
        label = 'No';
    end
end

function col = detect_col(cols, candidates, T)
    col = "";
    for c = candidates
        idx = find(lower(cols) == lower(string(c)), 1);
        if ~isempty(idx)
            col = cols(idx);
            return;
        end
    end
    for k = 1:numel(cols)
        x = T.(cols(k));
        if isnumeric(x)
            col = cols(k);
            return;
        end
    end
    error("Couldn't detect columns among candidates: %s", strjoin(candidates,","));
end

function cal = enhanced_calendar_features(ts)
    if ~isdatetime(ts)
        ts = datetime(ts, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
    end
    hour_of_day = hour(ts);
    dow = weekday(ts);
    dow0 = mod(dow + 5, 7);
    day_of_year = day(ts, 'dayofyear');

    hour_sin = sin(2*pi*hour_of_day/24);
    hour_cos = cos(2*pi*hour_of_day/24);
    dow_sin  = sin(2*pi*dow0/7);
    dow_cos  = cos(2*pi*dow0/7);
    doy_sin  = sin(2*pi*day_of_year/365.25);
    doy_cos  = cos(2*pi*day_of_year/365.25);

    cal = [hour_sin(:), hour_cos(:), dow_sin(:), dow_cos(:), doy_sin(:), doy_cos(:)];
    if size(cal, 2) ~= 6
        error('Calendar features should be 6, but got %d', size(cal, 2));
    end
end

% ----------------------------------------------------------------------
% FIX #4: Plot the membership functions of the ACTUAL trained model,
% denormalized into physical units for a chosen input dimension.
% ----------------------------------------------------------------------
function plot_actual_model_mfs(model, feature_idx, mu, sd, x_label_str, title_str, clip_nonneg, x_cap)
    numClusters = size(model.center, 2);
    center_norm = model.center(feature_idx, :);
    sigma_norm  = model.sigma(feature_idx, :);

    % Denormalize: x_phys = x_norm * sd + mu  (per-dimension linear map)
    center_phys = center_norm * sd(feature_idx) + mu(feature_idx);
    sigma_phys  = abs(sigma_norm * sd(feature_idx));

    [center_phys, sidx] = sort(center_phys);
    sigma_phys = sigma_phys(sidx);

    % ----------------------------------------------------------------------
    % FIX (reject/collapse near-duplicate-center rules in the plot): when
    % two or more rules' antecedent centers land within a small fraction
    % of the plotted range of each other -- a real phenomenon for
    % zero-inflated/skewed inputs such as PV's many exact-zero night-time
    % lags, where FCM crowds several clusters into the dominant region --
    % the resulting Gaussian curves are visually indistinguishable and
    % simply hide one another (the earlier-plotted colour is completely
    % overdrawn). Rather than silently overplotting, detect such groups
    % and draw ONE representative curve per group, with the legend and
    % title reporting how many rules collapsed into it.
    % ----------------------------------------------------------------------
    DUPLICATE_REL_TOL = 0.01;  % rules within 1% of the plotted centre range are treated as duplicates
    range_phys = max(center_phys) - min(center_phys);
    if range_phys < 1e-9
        range_phys = max(abs(center_phys(1)), 1);  % avoid divide-by-zero if ALL centres coincide
    end
    abs_tol = DUPLICATE_REL_TOL * range_phys;

    keep_idx = true(1, numClusters);
    group_label = arrayfun(@(c) sprintf('%d', c), 1:numClusters, 'UniformOutput', false);
    for c = 2:numClusters
        prev = c - 1;
        while prev > 1 && ~keep_idx(prev)
            prev = prev - 1;
        end
        if keep_idx(prev) && abs(center_phys(c) - center_phys(prev)) < abs_tol
            group_label{prev} = [group_label{prev}, ',', group_label{c}];
            keep_idx(c) = false;
        end
    end

    x_min = min(center_phys) - max(sigma_phys)*2;
    x_max = max(center_phys) + max(sigma_phys)*2;
    if clip_nonneg
        x_min = max(0, x_min);
    end
    if ~isempty(x_cap)
        x_max = min(x_max, x_cap*1.2);
    end
    xv = linspace(x_min, x_max, 300);

    colors = {'b', 'r', 'g', 'm', 'c', [0.5 0.3 0.1], [0.3 0.7 0.7]};

    figure('Name', title_str, 'Position', [100, 100, 550, 400], 'Color', 'w');
    hold on;
    plot_count = 0;
    for c = 1:numClusters
        if ~keep_idx(c)
            continue;  % collapsed into an earlier rule's curve -- not separately plotted
        end
        plot_count = plot_count + 1;
        mf = exp(-(xv - center_phys(c)).^2 ./ (2 * sigma_phys(c)^2 + 1e-12));
        col = colors{mod(plot_count-1, numel(colors))+1};
        if contains(group_label{c}, ',')
            disp_name = sprintf('Rules %s (center=%.3f) [collapsed]', group_label{c}, center_phys(c));
        else
            disp_name = sprintf('Rule %s (center=%.3f)', group_label{c}, center_phys(c));
        end
        plot(xv, mf, 'Color', col, 'LineWidth', 2, 'DisplayName', disp_name);
    end
    n_collapsed = numClusters - plot_count;
    if n_collapsed > 0
        title_str = sprintf('%s  [%d/%d rules collapsed: near-duplicate centres]', title_str, numClusters - plot_count, numClusters);
        fprintf('  [MF plot] %s: %d of %d rules had near-duplicate centres (tol=%.4g) and were collapsed in the plot.\n', ...
            x_label_str, n_collapsed, numClusters, abs_tol);
    end
    title(title_str, 'FontSize', 12, 'FontWeight', 'bold');
    xlabel(x_label_str, 'FontSize', 11);
    ylabel('\mu (membership)', 'FontSize', 11);
    legend('Location', 'best', 'FontSize', 9);
    grid on;
    ylim([0 1.1]);
    hold off;
end


function [P_ev_ch, P_ev_dis] = uncontrolled_ev_charging_schedule(EV_params, H, dt, ts0)
% UNCONTROLLED_EV_CHARGING_SCHEDULE
% Baseline EV mobility load: charge immediately from arrival until the
% required departure SoC is met. No V2G is allowed in this uncontrolled
% baseline. This schedule is included in Strategy 1 and Strategy 2 so all
% strategies serve the same EV energy requirement.
%
% IMPORTANT FIX:
% Use the actual charging limit P_ev_ch_max when constructing the schedule.
% The earlier version used P_ev_max=7.2 kW and then repair_ev_schedule()
% clipped it to P_ev_ch_max=3.6 kW without redistributing the lost energy,
% so the uncontrolled baseline charged only about 8 kWh instead of the
% required ~15.2 kWh for 35% -> 70% SoC.

    if nargin < 4 || isempty(ts0)
        start_hour = getfield_default(EV_params, 'horizon_start_hour', 0);
    else
        start_hour = hour(ts0);
    end
    EV_params.horizon_start_hour = start_hour;

    P_ev_ch  = zeros(H,1);
    P_ev_dis = zeros(H,1);

    soc0    = EV_params.EV_SoC0;
    soc_req = getfield_default(EV_params, 'EV_final_soc_req', soc0);
    Eev     = EV_params.EV_capacity_total;
    eta_ch  = EV_params.eta_ev_ch;

    max_ev_power = EV_params.P_ev_max * EV_params.vehicle_count;
    Pmax_ch = getfield_default(EV_params, 'P_ev_ch_max', max_ev_power);

    required_grid_kWh = max(0, (soc_req - soc0) * Eev / max(eta_ch,1e-12));

    % Uncontrolled charger: starts charging immediately at the available
    % charger limit until the mobility energy requirement is met.
    for h = 1:H
        if required_grid_kWh <= 1e-9
            break;
        end
        P_ev_ch(h) = min(Pmax_ch, required_grid_kWh / dt);
        required_grid_kWh = required_grid_kWh - P_ev_ch(h) * dt;
    end

    % Repair for numerical safety and SoC bounds. Baseline EV params should
    % have no V2G service/no-charge windows, so repair will not suppress the
    % required charging energy.
    [P_ev_ch, P_ev_dis] = repair_ev_schedule(P_ev_ch, P_ev_dis, EV_params, dt);
end

function [EV_ch, EV_dis] = rule_based_ev_schedule(Price_fore, Load_fore, PV_fore, EV_params, t0)
    H = length(Price_fore);
    EV_ch  = zeros(H,1);
    EV_dis = zeros(H,1);
    EV_soc = zeros(H+1,1);
    EV_soc(1) = EV_params.EV_SoC0;

    P_ev_max = EV_params.P_ev_max;
    E_ev     = EV_params.EV_capacity_total;
    eta_ch   = EV_params.eta_ev_ch;
    eta_dis  = EV_params.eta_ev_dis;
    SoC_min = EV_params.EV_SoC_min;
    SoC_max = EV_params.EV_SoC_max;
    SoC_driver = 0.50;

    low_th  = prctile(Price_fore, 30);
    high_th = prctile(Price_fore, 70);

    fprintf('\n=== EV RULE-BASED SCHEDULE ===\n');

    for h = 1:H
        hr = mod(hour(t0) + h - 1, 24);
        available_capacity = max(0, (SoC_max - EV_soc(h)) * E_ev);
        available_energy   = max(0, (EV_soc(h) - SoC_driver) * E_ev);
        pv_surplus = max(0, PV_fore(h) - Load_fore(h));

        EV_ch(h)  = 0;
        EV_dis(h) = 0;

        if Price_fore(h) <= low_th && available_capacity > 0
            EV_ch(h) = min([P_ev_max, available_capacity, 3.6]);
        end
        if pv_surplus > 0.2 && available_capacity > 0 && EV_ch(h) == 0
            EV_ch(h) = min([P_ev_max, pv_surplus, available_capacity]);
        end
        if Price_fore(h) >= high_th && available_energy > 0 && EV_ch(h) == 0
            if hr >= 17 && hr <= 21
                EV_dis(h) = min([P_ev_max, available_energy, 3.6]);
            end
        end

        delta_soc = (EV_ch(h) * eta_ch - EV_dis(h) / eta_dis) / E_ev;
        EV_soc(h+1) = EV_soc(h) + delta_soc;
        EV_soc(h+1) = max(SoC_min, min(SoC_max, EV_soc(h+1)));
    end

    total_ch  = sum(EV_ch);
    total_dis = sum(EV_dis);
    if total_dis > total_ch
        scale = total_ch / (total_dis + 1e-9);
        EV_dis = EV_dis * scale;
    end

    EV_soc(:) = 0;
    EV_soc(1) = EV_params.EV_SoC0;
    for h = 1:H
        delta_soc = (EV_ch(h) * eta_ch - EV_dis(h) / eta_dis) / E_ev;
        EV_soc(h+1) = max(SoC_min, min(SoC_max, EV_soc(h) + delta_soc));
    end

    fprintf('Total charging scheduled: %.2f kWh\n', sum(EV_ch));
    fprintf('Total discharging scheduled: %.2f kWh\n', sum(EV_dis));
    fprintf('Final EV SoC: %.1f%%\n', EV_soc(end)*100);
end

function [C, U] = fcm_custom(X, num_clusters, m, maxiter, tol)
    [N, d] = size(X);
    idx = randperm(N, min(num_clusters, N));
    C = X(idx, :);
    U = zeros(N, num_clusters);

    for it = 1:maxiter
        for i = 1:N
            for j = 1:num_clusters
                denom = 0;
                num = norm(X(i,:) - C(j,:)) + 1e-12;
                for k = 1:num_clusters
                    denom = denom + (num / (norm(X(i,:) - C(k,:)) + 1e-12))^(2/(m-1));
                end
                U(i,j) = 1 / denom;
            end
        end
        C_old = C;
        for j = 1:num_clusters
            w = U(:,j).^m;
            wsum = sum(w);
            if wsum > 1e-12
                C(j,:) = (w' * X) / wsum;
            end
        end
        if max(abs(C(:) - C_old(:))) < tol
            break;
        end
    end
end

% ----------------------------------------------------------------------
% FIX (target-informed antecedent clustering): fcm_custom above clusters
% ONLY the input matrix X. Because the lagged input vector x_t does not
% itself depend on which target y_{t+h} is being predicted, X is
% IDENTICAL across every one of the 24 forecast horizons and across all
% three forecast variables (PV, Load, Price) -- so calling fcm_custom on
% the same X with the same seed (rng(1000+k), seeded only by cluster
% count k) produces the literal same cluster centres every single time,
% for every horizon and every variable. This was discovered by inspecting
% the "Selected MF parameters" diagnostic, where centres/sigmas were
% identical to 4-5 decimal places across all 5 rules and all 3 models.
%
% This wrapper implements standard output-augmented (Sugeno-Yasukawa
% style) FCM identification: clustering is performed in the JOINT
% [input, target] space, so the resulting antecedent partition is shaped
% by how the input relates to THIS SPECIFIC target/horizon, rather than
% by input density alone. The target column is z-scored and weighted so
% its contribution to the clustering distance is comparable in magnitude
% to the COMBINED contribution of the entire (already z-scored) input
% block -- y_weight = sqrt(d) makes the single weighted target dimension
% contribute, in expectation, as much squared distance as the d input
% dimensions together, rather than being negligible in a 126-dimensional
% Euclidean distance. Only the INPUT portion of each resulting cluster
% centre is returned and used downstream (as the antecedent centre/sigma
% fed to build_gaussian_mfs), since at prediction time the target is
% exactly what is being forecast and is therefore unavailable as a
% clustering coordinate. The membership matrix U (computed from the full
% augmented distance) is still used downstream for sigma estimation and
% WLS rule weighting, which is desirable: training-time rule assignment
% legitimately benefits from knowing the true output.
% ----------------------------------------------------------------------
function [C_x, U] = fcm_custom_augmented(Xtr, ytr, num_clusters, m, maxiter, tol, y_weight)
    if nargin < 7 || isempty(y_weight)
        y_weight = sqrt(size(Xtr, 2));
    end
    ytr = ytr(:);
    y_mu = mean(ytr);
    y_sd = std(ytr) + 1e-12;
    y_norm = (ytr - y_mu) / y_sd;

    Xy = [Xtr, y_weight * y_norm];
    [C_aug, U] = fcm_custom(Xy, num_clusters, m, maxiter, tol);
    C_x = C_aug(:, 1:end-1);
end

function [center, sigma] = build_gaussian_mfs(X, C, U, m)
    [N, d] = size(X);
    numClusters = size(C, 1);
    center = zeros(d, numClusters);
    sigma = zeros(d, numClusters);

    for in_idx = 1:d
        for c = 1:numClusters
            center(in_idx, c) = C(c, in_idx);
            w = U(:,c).^m;
            diff_sq = (X(:,in_idx) - center(in_idx,c)).^2;
            numer = sum(w .* diff_sq);
            denom = sum(w) + 1e-12;
            sigma(in_idx,c) = sqrt(numer / denom);
            if sigma(in_idx,c) < 1e-3
                sigma(in_idx,c) = 1e-3;
            end
        end
    end
end

function [a, W_all] = estimate_tsk_parameters(X, Y, center, sigma, lambda)
% Ridge-regularized global weighted least-squares estimation of the
% first-order TSK consequents. Normalized fuzzy firing strengths weight the
% local affine terms in the global design matrix. Rule intercepts are not
% penalized.
    if nargin < 5 || isempty(lambda)
        lambda = 1e-6;
    end
    [N, d] = size(X);
    numRules = size(center, 2);

    W_all = compute_rule_firing(X, center, sigma);
    W_norm = W_all ./ (sum(W_all, 2) + 1e-12);

    Phi = zeros(N, numRules*(d+1));
    Phi_r = [ones(N,1), X];
    for r = 1:numRules
        cols = (r-1)*(d+1)+1 : r*(d+1);
        Phi(:, cols) = W_norm(:,r) .* Phi_r;
    end

    R = eye(size(Phi,2));
    intercept_idx = 1:(d+1):size(Phi,2);
    R(intercept_idx, intercept_idx) = 0;  % do not shrink rule biases

    theta = (Phi' * Phi + lambda * R) \ (Phi' * Y);
    a = reshape(theta, [d+1, numRules])';
end

function W_all = compute_rule_firing(X, center, sigma)
    [N, d] = size(X);
    numRules = size(center, 2);
    W_all = ones(N, numRules);
    for r = 1:numRules
        for in_idx = 1:d
            mu_in = exp(-(X(:,in_idx) - center(in_idx,r)).^2 ./ ...
                (2*sigma(in_idx,r)^2 + 1e-12));
            W_all(:,r) = W_all(:,r) .* mu_in;
        end
    end
    W_all = W_all + 1e-12;
end

function Ypred = fuzzy_predict_batch(X, center, sigma, a)
    if isvector(X)
        X = X(:).';
    end
    [N, ~] = size(X);
    W = firing_htsk(X, center, sigma);      % V3: dimension-normalised firing
    X1 = [ones(N,1), X];
    Yrules = X1 * a';
    Ypred = sum(W .* Yrules, 2);
end

function [C, U, n_merged] = merge_duplicate_fcm_rules(X, C, U, m)
% Conservatively merge genuinely redundant antecedent rules. A pair is
% merged only when its full normalized centre vectors are close AND its
% firing-strength patterns over the training set are almost identical.
% This avoids merging rules merely because one plotted input has a similar
% centre while other antecedent dimensions remain distinct.
    CENTER_TOL = 0.08;   % RMS distance per normalized input dimension
    FIRING_CORR_TOL = 0.995;
    n_merged = 0;

    while size(C,1) > 2
        [center, sigma] = build_gaussian_mfs(X, C, U, m);
        W = compute_rule_firing(X, center, sigma);
        K = size(C,1);
        found = false;
        best_pair = [];
        best_dist = inf;

        for i = 1:K-1
            for j = i+1:K
                dist_ij = norm(C(i,:) - C(j,:)) / sqrt(size(C,2));
                wi = W(:,i); wj = W(:,j);
                if std(wi) < 1e-14 || std(wj) < 1e-14
                    corr_ij = double(norm(wi-wj) / (norm(wi)+norm(wj)+1e-12) < 1e-3);
                else
                    cc = corrcoef(wi, wj);
                    corr_ij = cc(1,2);
                end
                if dist_ij <= CENTER_TOL && corr_ij >= FIRING_CORR_TOL && dist_ij < best_dist
                    best_pair = [i j];
                    best_dist = dist_ij;
                    found = true;
                end
            end
        end

        if ~found
            break;
        end

        i = best_pair(1); j = best_pair(2);
        mass_i = sum(U(:,i).^m);
        mass_j = sum(U(:,j).^m);
        C(i,:) = (mass_i*C(i,:) + mass_j*C(j,:)) / (mass_i + mass_j + 1e-12);
        U(:,i) = U(:,i) + U(:,j);
        C(j,:) = [];
        U(:,j) = [];
        U = U ./ (sum(U,2) + 1e-12);
        n_merged = n_merged + 1;
    end
end

function [best_model, best_mse] = train_fcm_tsk_with_k_search(Xtr, Ytr, Xva, Yva, candidate_clusters, m, maxiter, tol, fixed_lambda)
% Data-adaptive FCM-TSK identification. The requested cluster count is
% selected from candidate_clusters by validation MSE. Redundant rules are
% merged before fitting ridge-regularized weighted TSK consequents.
    if nargin < 9
        fixed_lambda = [];
    end
    ridge_candidates = [1e-6 1e-5 1e-4 1e-3 1e-2 1e-1];
    if ~isempty(fixed_lambda)
        ridge_candidates = fixed_lambda;
    end

    best_mse = inf;
    best_model = struct();
    y_weight = sqrt(size(Xtr, 2));

    for k = candidate_clusters
        rng(1000 + k);
        [C, U] = fcm_custom_augmented(Xtr, Ytr, k, m, maxiter, tol, y_weight);
        [C, U, n_merged] = merge_duplicate_fcm_rules(Xtr, C, U, m);
        [center, sigma] = build_gaussian_mfs(Xtr, C, U, m);

        for lambda = ridge_candidates
            [a, ~] = estimate_tsk_parameters(Xtr, Ytr, center, sigma, lambda);
            Yva_pred = fuzzy_predict_batch(Xva, center, sigma, a);
            mse = mean((Yva - Yva_pred).^2);

            if mse < best_mse
                best_mse = mse;
                best_model.k_requested = k;
                best_model.k = size(C,1);       % effective rules after merging
                best_model.n_merged = n_merged;
                best_model.lambda = lambda;
                best_model.C = C;
                best_model.U = U;
                best_model.center = center;
                best_model.sigma = sigma;
                best_model.a = a;
            end
        end
    end
end

function model_all = train_multi_horizon_fcm(Xtr, Ytr, Xva, Yva, clusters, m, maxiter, tol, per_horizon_k, per_horizon_lambda)
% During model selection, each horizon searches k in the supplied candidate
% set and lambda in the ridge grid. During final train+validation retraining,
% the validation-selected requested k and lambda are reused exactly.
    if nargin < 9, per_horizon_k = []; end
    if nargin < 10, per_horizon_lambda = []; end
    H = size(Ytr, 2);
    model_all = cell(H,1);
    for h = 1:H
        ytr_h = Ytr(:,h);
        yva_h = Yva(:,h);
        if isempty(per_horizon_k)
            clusters_h = clusters;
        else
            clusters_h = per_horizon_k(h);
        end
        if isempty(per_horizon_lambda)
            lambda_h = [];
        else
            lambda_h = per_horizon_lambda(h);
        end
        [model_h, ~] = train_fcm_tsk_with_k_search( ...
            Xtr, ytr_h, Xva, yva_h, clusters_h, m, maxiter, tol, lambda_h);
        model_all{h} = model_h;
    end
end

function P = clamp_power_to_soc(P, soc, SoC_min, SoC_max, Ecap, Pmax, eta_ch, eta_dis, dt)
    P = min(max(P, -Pmax), Pmax);

    max_dis_E = max(0, (soc - SoC_min) * Ecap);
    max_dis_P = (max_dis_E * eta_dis) / (dt + 1e-12);

    max_ch_E = max(0, (SoC_max - soc) * Ecap);
    max_ch_P = max_ch_E / (dt * eta_ch + 1e-12);

    P = min(max(P, -max_ch_P), max_dis_P);
    if soc <= SoC_min + 1e-4 && P > 0
        P = 0;
    end
    if soc >= SoC_max - 1e-4 && P < 0
        P = 0;
    end
end

function [DM_stat, p_value] = dm_test(e1, e2, label)
    e1 = e1(:); e2 = e2(:);
    d = e1.^2 - e2.^2;
    T = length(d);
    d_mean = mean(d);
    d_var = var(d);
    DM_stat = d_mean / sqrt(d_var / T);
    p_value = 2 * (1 - normcdf(abs(DM_stat), 0, 1));

    fprintf('%s:\n', label);
    fprintf('  DM stat = %.4f, p-value = %.4f\n', DM_stat, p_value);
    if p_value < 0.05
        fprintf('  => Statistically significant difference (reject H0)\n');
    else
        fprintf('  => No significant difference (fail to reject H0)\n');
    end
end

% ----------------------------------------------------------------------

function validation = simple_pso_validation_EV(PV_fore, Load_fore, Price_fore, ...
    battery_params, EV_params, PSO_MAXITER, mainBestCost, n_runs, seed_base, swarm_size)
% Retained for completeness / backward compatibility. The main script now
% uses multirun_pso_compare() for the paired BESS+uncontrolled-EV vs BESS+optimized-EV protocol;
% this function is no longer called directly in the main flow but is kept
% available for ad-hoc single-strategy validation.

    if nargin < 8, n_runs = 20; end
    if nargin < 9, seed_base = 1000; end
    if nargin < 10, swarm_size = 80; end

    H = length(PV_fore);
    dim = 3 * H;
    max_ev_power = EV_params.P_ev_max * EV_params.vehicle_count;
    max_ev_ch_power = getfield_default(EV_params, 'P_ev_ch_max', max_ev_power);
    max_ev_dis_power = getfield_default(EV_params, 'P_ev_dis_max', max_ev_power);

    lb_bess = -battery_params.Pmax * ones(H, 1);
    ub_bess =  battery_params.Pmax * ones(H, 1);
    lb_ev = zeros(2*H, 1);
    ub_ev = [max_ev_ch_power * ones(H, 1); max_ev_dis_power * ones(H, 1)];
    lb = [lb_bess; lb_ev];
    ub = [ub_bess; ub_ev];
    vel_clamp = 0.5 * max([battery_params.Pmax, max_ev_ch_power, max_ev_dis_power]);

    objfun = @(x) total_cost_withGrid_and_soc_repair_EV( ...
        x(1:H), x(H+1:2*H), x(2*H+1:3*H), ...
        PV_fore, Load_fore, Price_fore, 0.85*Price_fore, ...
        H, battery_params.SoC0, battery_params.SoC_min, battery_params.SoC_max, ...
        battery_params.Ecap, battery_params.Pmax, battery_params.eta_ch, ...
        battery_params.eta_dis, battery_params.dt, EV_params, battery_params);

    costs = zeros(n_runs, 1);
    all_histories = zeros(n_runs, PSO_MAXITER);
    best_all_cost = inf; best_all_x = []; best_all_history = [];

    for run = 1:n_runs
        rng(seed_base + run);  % FIX #3
        [best_x, best_cost, history] = custom_pso(objfun, dim, lb, ub, ...
            swarm_size, PSO_MAXITER, 0.9, 1.5, 1.5, vel_clamp);
        costs(run) = best_cost;
        hist_len = length(history);
        all_histories(run, 1:hist_len) = history(:)';
        if hist_len < PSO_MAXITER
            all_histories(run, hist_len+1:end) = history(end);
        end
        if best_cost < best_all_cost
            best_all_cost = best_cost; best_all_x = best_x; best_all_history = history;
        end
    end

    validation.mean_cost = mean(costs);
    validation.std_cost = std(costs);
    validation.min_cost = min(costs);
    validation.max_cost = max(costs);
    validation.cv = 100 * validation.std_cost / validation.mean_cost;
    validation.all_costs = costs;
    validation.all_histories = all_histories;
    validation.best_cost = best_all_cost;
    validation.best_x = best_all_x;
    validation.best_history = best_all_history;
end

function [totalCost, history] = total_cost_withGrid_and_soc_repair(Pbat, PV_fore, Load_fore, BuyPrice, SellPrice, ...
    H, SoC0, SoC_min, SoC_max, Ecap, Pmax, eta_ch, eta_dis, dt, battery_params)

    Pbat = double(Pbat(:));
    SoC = SoC0;
    soc_smoothing_weight = getfield_default(battery_params, 'soc_smoothing_weight', 0.0);
    soc_smoothing_penalty = 0;
    penalty_reserve = 0;   % FIX: initialize BESS-only reserve penalty accumulator

    totalCost = 0;
    history.GridPower = zeros(H, 1);
    history.SoC = zeros(H, 1);
    history.gridCost = zeros(H, 1);
    history.Pbat = zeros(H, 1);

    degradation_cost_per_cycle = 0.05;
    cycle_depth_penalty = 0.02;
    demand_charge_rate = battery_params.demand_charge_rate;

    for h = 1:H
        P = clamp_power_to_soc(Pbat(h), SoC, SoC_min, SoC_max, Ecap, Pmax, eta_ch, eta_dis, dt);
        history.Pbat(h) = P;

        if P >= 0
            dSoC = -(P * dt) / (eta_dis * Ecap + 1e-12);
        else
            dSoC = ((-P) * dt * eta_ch) / (Ecap + 1e-12);
        end
        SoC = SoC + dSoC;
        history.SoC(h) = SoC;
        if h > 1
            soc_smoothing_penalty = soc_smoothing_penalty + ...
            soc_smoothing_weight * (history.SoC(h) - history.SoC(h-1))^2;
        end
        SoC_reserve = getfield_default(battery_params, 'SoC_reserve', 0.35);
        reserve_weight = getfield_default(battery_params, 'reserve_soc_weight', 50.0);
        reserve_violation = max(0, SoC_reserve - SoC);
        reserve_pen = reserve_weight * reserve_violation^2;
        penalty_reserve = penalty_reserve + reserve_pen;
        totalCost = totalCost + reserve_pen;

        Grid = Load_fore(h) - PV_fore(h) - P;
        history.GridPower(h) = Grid;
        if Grid >= 0
            gridCost = Grid * BuyPrice(h) * dt;
        else
            gridCost = Grid * SellPrice(h) * dt;
        end
        history.gridCost(h) = gridCost;
        totalCost = totalCost + gridCost;
    end

    total_energy_throughput = sum(abs(history.Pbat)) * dt;
    equivalent_cycles = total_energy_throughput / (2 * Ecap);
    max_dod = max(abs(history.SoC - SoC0));
    dod_penalty = cycle_depth_penalty * max_dod * equivalent_cycles;
    degradation_cost = degradation_cost_per_cycle * equivalent_cycles + dod_penalty;

    peak_demand = max(history.GridPower);
    demand_charge = demand_charge_rate * peak_demand;

    % ----------------------------------------------------------------------
    % FIX (demand-charge shaping): the TRUE demand charge above is based on
    % max(GridPower), which gives nonzero cost sensitivity to only whichever
    % SINGLE hour happens to be the peak -- every other hour, including ones
    % close behind it, shows ZERO fitness gradient for demand charge. This
    % creates a flat, uninformative landscape for derivative-free search
    % (PSO/GA) and the coordinate-wise local_polish step, and is a likely
    % structural contributor to the repeatedly observed "reasonable EV/BESS
    % solution, but unexpectedly high peak demand" failure mode.
    %
    % A p-norm of the (non-negative) import profile is a smooth upper bound
    % on the true peak: for any finite p, ||x||_p >= ||x||_infinity = max(x).
    % It gives EVERY high-import hour a continuous, nonzero incentive to
    % reduce import, weighted toward the largest ones -- not just the single
    % literal peak hour. It is added as a SEPARATE shaping term on top of
    % the TRUE max()-based demand charge; it never replaces or approximates
    % the true charge used in cost accounting, so the cost-residual identity
    % (component sum == total cost) still holds exactly. demand_shaping_weight
    % defaults to 0 (no effect) unless explicitly set in battery_params, so
    % this is fully backward-compatible.
    % ----------------------------------------------------------------------
    demand_shaping_weight = getfield_default(battery_params, 'demand_shaping_weight', 0.0);
    demand_shaping_p = getfield_default(battery_params, 'demand_shaping_p', 8);
    gp_pos = max(0, history.GridPower);
    p_norm_demand = (sum(gp_pos.^demand_shaping_p) + 1e-12)^(1/demand_shaping_p);
    demand_shaping_penalty = demand_shaping_weight * demand_charge_rate * ...
        max(0, p_norm_demand - max(0, peak_demand));

    terminal_soc_weight = getfield_default(battery_params, 'terminal_soc_weight', 0.0);
    terminal_soc_target = getfield_default(battery_params, 'terminal_soc_target', SoC0);
    terminal_soc_penalty = terminal_soc_weight *(history.SoC(end) - terminal_soc_target)^2;

    grid_energy_cost = sum(history.gridCost);
    pre_component_cost = totalCost;
    other_penalty_cost = pre_component_cost - grid_energy_cost;

    totalCost = grid_energy_cost + other_penalty_cost + degradation_cost + ...
                demand_charge + terminal_soc_penalty + soc_smoothing_penalty + demand_shaping_penalty;

    history.grid_energy_cost = grid_energy_cost;
    history.other_penalty_cost = other_penalty_cost;
    history.soc_smoothing_penalty = soc_smoothing_penalty;
    history.equivalent_cycles = equivalent_cycles;
    history.degradation_cost = degradation_cost;
    history.peak_demand = peak_demand;
    history.demand_charge = demand_charge;
    history.demand_shaping_penalty = demand_shaping_penalty;
    history.terminal_soc_penalty = terminal_soc_penalty;
    history.energy_cost = grid_energy_cost;
    history.grid_energy_cost = sum(history.gridCost);
    history.penalty_reserve = penalty_reserve;
end


function value = getfield_default(s, fieldname, default_value)
    if isstruct(s) && isfield(s, fieldname)
        value = s.(fieldname);
    else
        value = default_value;
    end
end

function [Pch_rep, Pdis_rep, EV_SoC_hist_rep] = repair_ev_schedule(Pch, Pdis, EV_params, dt)
    Pch = double(Pch(:));
    Pdis = double(Pdis(:));
    H = numel(Pch);

    max_ev_power = EV_params.P_ev_max * EV_params.vehicle_count;
    max_ch_power = getfield_default(EV_params, 'P_ev_ch_max', max_ev_power);
    max_dis_power = getfield_default(EV_params, 'P_ev_dis_max', max_ev_power);
    start_hour = getfield_default(EV_params, 'horizon_start_hour', 0);
    no_charge_hours = getfield_default(EV_params, 'no_charge_hours', []);
    v2g_allowed_hours = getfield_default(EV_params, 'v2g_allowed_hours', []);
    EV_SoC = EV_params.EV_SoC0;
    Pch_rep = zeros(H,1);
    Pdis_rep = zeros(H,1);
    EV_SoC_hist_rep = zeros(H,1);

    for h = 1:H
        ch = min(max(Pch(h), 0), max_ch_power);
        dis = min(max(Pdis(h), 0), max_dis_power);

        hr = mod(start_hour + h - 1, 24);
        if ~isempty(no_charge_hours) && ismember(hr, no_charge_hours)
            ch = 0;
        end
        if ~isempty(v2g_allowed_hours) && ~ismember(hr, v2g_allowed_hours)
            dis = 0;
        end

        if ch > 0.01 && dis > 0.01
            if ch >= dis
                dis = 0;
            else
                ch = 0;
            end
        end

        available_energy = max(0, (EV_SoC - EV_params.EV_SoC_min) * EV_params.EV_capacity_total);
        max_dis = available_energy * EV_params.eta_ev_dis / max(dt, 1e-12);
        dis = min(dis, max_dis);

        available_capacity = max(0, (EV_params.EV_SoC_max - EV_SoC) * EV_params.EV_capacity_total);
        max_ch = available_capacity / max(EV_params.eta_ev_ch * dt, 1e-12);
        ch = min(ch, max_ch);

        dEV = (ch * dt * EV_params.eta_ev_ch - dis * dt / EV_params.eta_ev_dis) / EV_params.EV_capacity_total;
        EV_SoC = min(max(EV_SoC + dEV, EV_params.EV_SoC_min), EV_params.EV_SoC_max);

        Pch_rep(h) = ch;
        Pdis_rep(h) = dis;
        EV_SoC_hist_rep(h) = EV_SoC;
    end
end

% ----------------------------------------------------------------------
% ----------------------------------------------------------------------
% FIX (shared init): single population-generation formula used to seed
% BOTH PSO and GA identically. Prevents either algorithm from getting an
% accidental head start (or handicap) purely from how its initial
% population happens to be drawn -- the root cause of the earlier
% PSO-vs-GA result, where PSO's own init formula clamped many EV-power
% genes to exactly 0 (avoiding the mutual-exclusivity/cycling penalties
% from the very first generation) while GA's uniform-over-full-range
% formula started a large fraction of individuals deep in penalty
% territory on the EV variables.
% ----------------------------------------------------------------------
function Pop0 = generate_shared_initial_population(pop_size, dim, lb, ub, warm_start, warm_frac, warm_jitter_frac)
% GENERATE_SHARED_INITIAL_POPULATION
%   One population, uniformly sampled across the FULL bounds [lb, ub] for
%   every gene. If warm_start is supplied, warm_frac (0 to 1) controls
%   what fraction of the population is seeded NEAR that warm-start
%   individual instead of being purely random:
%     - Row 1 is always the EXACT warm-start individual (unperturbed).
%     - The next round(warm_frac*pop_size)-1 rows are PERTURBED copies
%       of it (jittered by +/- warm_jitter_frac of each dimension's
%       range, then clipped to bounds).
%     - The remaining rows are uniform random, exactly as before.
%   Seeding only one individual (warm_frac ~ 1/pop_size, the old default)
%   gives the search a single, easily-lost foothold in a known-reasonable
%   region. A larger warm_frac (e.g. 0.15) gives it many footholds,
%   without forcing the whole population there -- most of the population
%   is still free to explore broadly.
%   Both custom_pso and custom_ga consume this SAME matrix when shared
%   init is enabled, instead of generating their own.
    if nargin < 6 || isempty(warm_frac)
        warm_frac = 0;
    end
    if nargin < 7 || isempty(warm_jitter_frac)
        warm_jitter_frac = 0.05;
    end

    lb = lb(:)'; ub = ub(:)';
    Pop0 = lb + rand(pop_size, dim) .* (ub - lb);

    if ~isempty(warm_start)
        warm_start = min(max(warm_start(:)', lb), ub);
        n_warm = max(1, min(pop_size, round(warm_frac * pop_size)));
        range = ub - lb;

        Pop0(1,:) = warm_start;  % always keep one exact, unperturbed copy
        for i = 2:n_warm
            jitter = (rand(1,dim)*2 - 1) .* (warm_jitter_frac * range);
            Pop0(i,:) = min(max(warm_start + jitter, lb), ub);
        end
    end
end

function shared_init = generate_shared_init_populations(H, battery_params, EV_params, ...
    EV_ch_warm, EV_dis_warm, pop_size, n_runs, seed_base, warm_frac)
% GENERATE_SHARED_INIT_POPULATIONS
%   Builds, ONCE, the per-run initial populations for both the BESS-only
%   (dim = H) and BESS+EV (dim = 3H) problems, using the SAME seeds that
%   multirun_pso_compare and multirun_ga_compare use for their own search
%   iterations. Returns a 1 x n_runs cell array; shared_init{run}.bess and
%   shared_init{run}.bessev are then passed identically into both the PSO
%   and GA call for that run, so neither algorithm's reported performance
%   reflects an initialization artifact.
%
%   warm_frac (0 to 1, default 0.15): fraction of the BESS+EV population
%   seeded near the rule-based EV warm-start schedule (see
%   generate_shared_initial_population), rather than just a single
%   individual. The BESS-only problem has no EV warm-start, so this only
%   affects the .bessev population.

    if nargin < 9 || isempty(warm_frac)
        warm_frac = 0.15;
    end

    lb_bess = -battery_params.Pmax * ones(H, 1);
    ub_bess =  battery_params.Pmax * ones(H, 1);

    max_ev_power = EV_params.P_ev_max * EV_params.vehicle_count;
    max_ev_ch_power = getfield_default(EV_params, 'P_ev_ch_max', max_ev_power);
    max_ev_dis_power = getfield_default(EV_params, 'P_ev_dis_max', max_ev_power);
    lb_ev = zeros(2*H, 1);
    ub_ev = [max_ev_ch_power * ones(H, 1); max_ev_dis_power * ones(H, 1)];
    lb_bessev = [lb_bess; lb_ev];
    ub_bessev = [ub_bess; ub_ev];

    warm_start_bess = zeros(1, H);

    if ~isempty(EV_ch_warm) && ~isempty(EV_dis_warm)
        warm_start_bessev = [zeros(1,H), EV_ch_warm(:)', EV_dis_warm(:)'];
    else
        warm_start_bessev = [];
    end

    shared_init = cell(n_runs, 1);
    for run = 1:n_runs
        seed = seed_base + run;  % IDENTICAL seed convention used downstream
        rng(seed);
        Pop0_bess   = generate_shared_initial_population(pop_size, H,    lb_bess,   ub_bess,   warm_start_bess, warm_frac);
        Pop0_bessev = generate_shared_initial_population(pop_size, 3*H,  lb_bessev, ub_bessev, warm_start_bessev, warm_frac);
        shared_init{run} = struct('bess', Pop0_bess, 'bessev', Pop0_bessev);
    end
end

% ----------------------------------------------------------------------
% FIX (local polish): deterministic coordinate-wise pattern search
% ("Hooke-Jeeves" style), applied identically after BOTH custom_pso and
% custom_ga finish their main loop. Population-based metaheuristics often
% land NEAR a good solution but not exactly on it, especially in a
% landscape with several narrow, nearby local optima (as repeatedly
% observed here: best-of-N reaches a much better cost than the typical
% run). This step lets every run exploit its own final region more
% thoroughly, one dimension at a time, rather than relying on luck to
% have landed precisely in the best basin. It is fully deterministic
% given its starting point and the objective function -- no randomness,
% no new bias between PSO and GA, since both are polished by the exact
% same routine; only the starting point each algorithm hands it differs.
% ----------------------------------------------------------------------

% FIX #1/#3: custom_pso now (a) decays inertia weight linearly from w to
% 0.4*w across iterations for better late-stage exploitation, and
% (b) optionally accepts a warm-start row vector so a known-reasonable
% point (e.g. the rule-based EV schedule) seeds one particle.
% ----------------------------------------------------------------------


% ----------------------------------------------------------------------
% FIX #1/#2/#3: unified, paired multi-run comparison between
% Strategy 2 (BESS only) and Strategy 3 (BESS + EV), with matched seeds
% so the comparison is fair, and with a "representative" (median-cost)
% Strategy-3 run selected for downstream figures instead of best-of-N.
%
% FIX (shared init): now accepts shared_init, a 1 x n_runs cell array
% (see generate_shared_init_populations) giving the SAME initial
% population per run that multirun_ga_compare also consumes -- this
% removes any PSO-vs-GA comparison bias caused by the two algorithms
% using different initialization formulas.
% ----------------------------------------------------------------------

function [EV_ch_fore, EV_dis_fore] = persistence_ev_forecast(EV_Charging_hist, EV_Discharging_hist, t0, H)
    EV_ch_fore = zeros(H, 1);
    EV_dis_fore = zeros(H, 1);
    for h = 1:H
        idx = t0 + h - 24;
        if idx > 0 && idx <= length(EV_Charging_hist)
            EV_ch_fore(h) = EV_Charging_hist(idx);
            EV_dis_fore(h) = EV_Discharging_hist(idx);
        else
            EV_ch_fore(h) = EV_Charging_hist(t0-1);
            EV_dis_fore(h) = EV_Discharging_hist(t0-1);
        end
    end
    EV_ch_fore = max(0, EV_ch_fore);
    EV_dis_fore = max(0, EV_dis_fore);
end

function [EV_ch_fore, EV_dis_fore] = persistence_ev_forecast_enhanced(EV_Charging_hist, EV_Discharging_hist, ts, t0, H, method)
    EV_ch_fore = zeros(H, 1);
    EV_dis_fore = zeros(H, 1);

    switch method
        case 'daily'
            for h = 1:H
                idx = t0 + h - 24;
                if idx > 0 && idx <= length(EV_Charging_hist)
                    EV_ch_fore(h) = EV_Charging_hist(idx);
                    EV_dis_fore(h) = EV_Discharging_hist(idx);
                else
                    EV_ch_fore(h) = EV_Charging_hist(t0-1);
                    EV_dis_fore(h) = EV_Discharging_hist(t0-1);
                end
            end
        case 'weekly'
            for h = 1:H
                idx = t0 + h - 168;
                if idx > 0 && idx <= length(EV_Charging_hist)
                    EV_ch_fore(h) = EV_Charging_hist(idx);
                    EV_dis_fore(h) = EV_Discharging_hist(idx);
                else
                    EV_ch_fore(h) = EV_Charging_hist(t0-1);
                    EV_dis_fore(h) = EV_Discharging_hist(t0-1);
                end
            end
        case 'hourly'
            hour_of_day = hour(ts);
            start_hour = hour(ts(t0));
            for h = 1:H
                target_hour = mod(start_hour + h - 1, 24);
                idx = hour_of_day == target_hour;
                if sum(idx) > 0
                    EV_ch_fore(h) = mean(EV_Charging_hist(idx));
                    EV_dis_fore(h) = mean(EV_Discharging_hist(idx));
                else
                    EV_ch_fore(h) = 0;
                    EV_dis_fore(h) = 0;
                end
            end
    end

    EV_ch_fore = min(max(0, EV_ch_fore), 7.2);
    EV_dis_fore = min(max(0, EV_dis_fore), 7.2);
end

% ----------------------------------------------------------------------
% GA COMPARISON: real-coded Genetic Algorithm (SBX crossover + polynomial
% mutation), mirroring custom_pso's interface and computational budget
% (population size, generation count, early-stopping rule) so PSO vs GA
% comparisons are made on equal footing. Uses the SAME objective function
% as PSO -- only the search algorithm differs.
% ----------------------------------------------------------------------
function [gbestX, gbestF, history, polish_delta] = custom_ga(objfun, dim, lb, ub, pop_size, maxgen, pc, pm, eta_c, eta_m, warm_start, init_pop, polish)
% CUSTOM_GA Real-coded Genetic Algorithm (SBX crossover + polynomial mutation)
%
% Inputs:
%   objfun     : function handle, objfun(x) -> scalar cost (minimize), x is dim x 1
%   dim        : number of decision variables
%   lb, ub     : dim x 1 (or 1 x dim) lower/upper bounds
%   pop_size   : population size (use the SAME value as PSO's SWARM_SIZE)
%   maxgen     : max generations (use the SAME value as PSO's PSO_MAXITER)
%   pc         : crossover probability (default 0.9)
%   pm         : mutation probability per gene (default 1/dim)
%   eta_c      : SBX distribution index (default 15)
%   eta_m      : polynomial mutation distribution index (default 20)
%   warm_start : optional 1 x dim row vector to seed one individual
%   init_pop   : optional pop_size x dim shared initial population (see
%                generate_shared_init_populations). If supplied, GA starts
%                from the IDENTICAL population PSO used for the same run,
%                removing any bias from the two algorithms using different
%                initialization formulas.
%   polish     : if true (default), the best individual found is refined
%                with a deterministic coordinate-wise pattern search (see
%                local_polish) before returning. Applied identically
%                inside custom_pso, so this does not reintroduce any
%                PSO-vs-GA asymmetry -- only the starting point each
%                algorithm hands to the polish step differs.
%
% Outputs:
%   gbestX  : dim x 1 best solution found
%   gbestF  : best cost found
%   history : best-cost-so-far trace (one entry per generation)

    if nargin < 7  || isempty(pc),     pc = 0.9;      end
    if nargin < 8  || isempty(pm),     pm = 1/dim;    end
    if nargin < 9  || isempty(eta_c),  eta_c = 15;    end
    if nargin < 10 || isempty(eta_m),  eta_m = 20;    end
    if nargin < 11, warm_start = [];                  end
    if nargin < 12, init_pop = [];                     end
    if nargin < 13 || isempty(polish), polish = true;  end

    lb = lb(:)'; ub = ub(:)';

    % ---- Initialize population ----
    if ~isempty(init_pop)
        Pop = min(max(init_pop, lb), ub);
    else
        Pop = lb + rand(pop_size, dim) .* (ub - lb);
        if ~isempty(warm_start)
            Pop(1,:) = min(max(warm_start(:)', lb), ub);
        end
    end

    Fit = zeros(pop_size, 1);
    for i = 1:pop_size
        Fit(i) = objfun(Pop(i,:)');
    end


    [gbestF, idx] = min(Fit);
    gbestX = Pop(idx,:)';

    history = [];
    no_improve = 0;
    best_prev = gbestF;

    for gen = 1:maxgen
        NewPop = zeros(pop_size, dim);

        % ---- Elitism: best individual survives unchanged ----
        [~, elite_idx] = min(Fit);
        NewPop(1,:) = Pop(elite_idx,:);

        child_count = 1;
        while child_count < pop_size
            p1 = tournament_select(Pop, Fit, 3);
            p2 = tournament_select(Pop, Fit, 3);

            if rand < pc
                [c1, c2] = sbx_crossover(p1, p2, lb, ub, eta_c);
            else
                c1 = p1; c2 = p2;
            end

            c1 = poly_mutate(c1, lb, ub, pm, eta_m);
            c2 = poly_mutate(c2, lb, ub, pm, eta_m);

            child_count = child_count + 1;
            NewPop(child_count,:) = c1;
            if child_count < pop_size
                child_count = child_count + 1;
                NewPop(child_count,:) = c2;
            end
        end

        Pop = NewPop;
        for i = 1:pop_size
            Fit(i) = objfun(Pop(i,:)');
        end

        [minF, idx] = min(Fit);
        if minF < gbestF
            gbestF = minF;
            gbestX = Pop(idx,:)';
        end

        history = [history; gbestF];

        if gbestF < best_prev - 1e-9
            best_prev = gbestF;
            no_improve = 0;
        else
            no_improve = no_improve + 1;
        end

        if no_improve > 60
            disp("  GA early stopping (no improvement)");
            break;
        end
    end

    if polish
        f_before_polish = gbestF;
        [gbestX, gbestF] = local_polish(objfun, gbestX, lb, ub);
        polish_delta = f_before_polish - gbestF;  % >= 0; how much polish improved cost
    else
        polish_delta = 0;
    end
end

function winner = tournament_select(Pop, Fit, k)
    n = size(Pop, 1);
    contestants = randi(n, k, 1);
    [~, best_local] = min(Fit(contestants));
    winner = Pop(contestants(best_local), :);
end

function [c1, c2] = sbx_crossover(p1, p2, lb, ub, eta_c)
    dim = numel(p1);
    c1 = p1; c2 = p2;
    for j = 1:dim
        if abs(p1(j) - p2(j)) > 1e-12
            x1 = min(p1(j), p2(j));
            x2 = max(p1(j), p2(j));
            xl = lb(j); xu = ub(j);
            u = rand;

            beta = 1 + (2*(x1 - xl) / max(x2 - x1, 1e-12));
            alpha = 2 - beta^(-(eta_c+1));
            if u <= 1/alpha
                betaq = (u*alpha)^(1/(eta_c+1));
            else
                betaq = (1/(2 - u*alpha))^(1/(eta_c+1));
            end
            child1 = 0.5*((x1+x2) - betaq*(x2-x1));

            beta2 = 1 + (2*(xu - x2) / max(x2 - x1, 1e-12));
            alpha2 = 2 - beta2^(-(eta_c+1));
            if u <= 1/alpha2
                betaq2 = (u*alpha2)^(1/(eta_c+1));
            else
                betaq2 = (1/(2 - u*alpha2))^(1/(eta_c+1));
            end
            child2 = 0.5*((x1+x2) + betaq2*(x2-x1));

            c1(j) = min(max(child1, xl), xu);
            c2(j) = min(max(child2, xl), xu);
        end
    end
end

function c = poly_mutate(x, lb, ub, pm, eta_m)
    dim = numel(x);
    c = x;
    for j = 1:dim
        if rand < pm
            xl = lb(j); xu = ub(j);
            if xu > xl
                delta1 = (x(j) - xl) / (xu - xl);
                delta2 = (xu - x(j)) / (xu - xl);
                u = rand;
                if u < 0.5
                    deltaq = (2*u + (1-2*u)*(1-delta1)^(eta_m+1))^(1/(eta_m+1)) - 1;
                else
                    deltaq = 1 - (2*(1-u) + 2*(u-0.5)*(1-delta2)^(eta_m+1))^(1/(eta_m+1));
                end
                c(j) = x(j) + deltaq*(xu-xl);
                c(j) = min(max(c(j), xl), xu);
            end
        end
    end
end

function [bestPbat, bestP_ev_ch, bestP_ev_dis, bestCost, history, polish_delta] = ga_optimization(...
    PV_fore, Load_fore, Price_fore, battery_params, EV_params, ...
    EV_ch_warm, EV_dis_warm, pop_size, maxgen, pc, pm, eta_c, eta_m, seed, init_pop)
% Mirrors pso_optimization's interface: uses the SAME objective function,
% bounds, and EV warm-start convention -- only the search algorithm (GA
% instead of PSO) differs, so PSO vs GA results are directly comparable.
% FIX (shared init): also accepts an optional init_pop, forwarded directly
% to custom_ga, so PSO and GA can be compared from an IDENTICAL initial
% population (see generate_shared_init_populations).

    if nargin < 15
        init_pop = [];
    end

    H = length(PV_fore);
    dim = 3 * H;

    lb_bess = -battery_params.Pmax * ones(H, 1);
    ub_bess =  battery_params.Pmax * ones(H, 1);
    max_ev_power = EV_params.P_ev_max * EV_params.vehicle_count;
    max_ev_ch_power = getfield_default(EV_params, 'P_ev_ch_max', max_ev_power);
    max_ev_dis_power = getfield_default(EV_params, 'P_ev_dis_max', max_ev_power);
    lb_ev = zeros(2*H, 1);
    ub_ev = [max_ev_ch_power * ones(H, 1); max_ev_dis_power * ones(H, 1)];
    lb = [lb_bess; lb_ev];
    ub = [ub_bess; ub_ev];

    objfun = @(x) total_cost_withGrid_and_soc_repair_EV(...
        x(1:H), x(H+1:2*H), x(2*H+1:3*H), ...
        PV_fore, Load_fore, Price_fore, 0.85*Price_fore, ...
        H, battery_params.SoC0, battery_params.SoC_min, battery_params.SoC_max, ...
        battery_params.Ecap, battery_params.Pmax, battery_params.eta_ch, ...
        battery_params.eta_dis, battery_params.dt, EV_params, battery_params);

    if nargin >= 6 && ~isempty(EV_ch_warm) && ~isempty(EV_dis_warm)
        warm_start = [zeros(1,H), EV_ch_warm(:)', EV_dis_warm(:)'];
    else
        warm_start = [];
    end

    rng(seed);   % explicit, matched seed -- same convention as pso_optimization
    [best_x, bestCost, history, polish_delta] = custom_ga(objfun, dim, lb, ub, ...
        pop_size, maxgen, pc, pm, eta_c, eta_m, warm_start, init_pop);

    bestPbat = best_x(1:H);
    bestP_ev_ch = best_x(H+1:2*H);
    bestP_ev_dis = best_x(2*H+1:3*H);
end

% ----------------------------------------------------------------------
% Unified, paired multi-run comparison for GA: Strategy 2 (BESS only) and
% Strategy 3 (BESS + EV), with the SAME matched seeds used by
% multirun_pso_compare, so PSO-run-k can be directly paired against
% GA-run-k. Selects a "representative" (median-cost) Strategy-3 run for
% downstream figures, exactly as multirun_pso_compare does for PSO.
% ----------------------------------------------------------------------
function mrc_ga = multirun_ga_compare(PV_fore, Load_fore, Price_fore, BuyPrice, SellPrice, ...
    battery_params, EV_params, EV_params_base, EV_ch_warm, EV_dis_warm, EV_ch_uncontrolled, EV_dis_uncontrolled, ...
    H, pop_size, maxgen, pc, pm, eta_c, eta_m, n_runs, seed_base, shared_init)

    if nargin < 22
        shared_init = [];
    end

    s2_costs = zeros(n_runs,1);
    s3_costs = zeros(n_runs,1);
    s3_all_histories = zeros(n_runs, maxgen);
    s3_runs = cell(n_runs,1);
    s2_polish_deltas = zeros(n_runs,1);  % FIX (polish diagnostic)
    s3_polish_deltas = zeros(n_runs,1);

    lb_bess = -battery_params.Pmax * ones(H, 1);
    ub_bess =  battery_params.Pmax * ones(H, 1);

    % Strategy 2: BESS optimizes only stationary storage while EV charging
    % remains uncontrolled but mandatory. This is the fair BESS-only baseline
    % for an EV paper, because the same EV mobility demand is served.
    objfun_bess_only = @(Pbat) total_cost_withGrid_and_soc_repair_EV(Pbat, ...
        EV_ch_uncontrolled, EV_dis_uncontrolled, ...
        PV_fore, Load_fore, Price_fore, SellPrice, H, battery_params.SoC0, ...
        battery_params.SoC_min, battery_params.SoC_max, battery_params.Ecap, ...
        battery_params.Pmax, battery_params.eta_ch, battery_params.eta_dis, ...
        battery_params.dt, EV_params_base, battery_params);

    for run = 1:n_runs
        seed = seed_base + run;   % IDENTICAL seeds to multirun_pso_compare -> paired comparison

        if ~isempty(shared_init)
            Pop0_bess = shared_init{run}.bess;
            Pop0_bessev = shared_init{run}.bessev;
        else
            Pop0_bess = [];
            Pop0_bessev = [];
        end

        % --- Strategy 2: BESS only (GA) ---
        rng(seed);
        [bestPbat_s2, s2_cost_run, ~, s2_polish_run] = custom_ga(objfun_bess_only, H, lb_bess, ub_bess, ...
            pop_size, maxgen, pc, pm, eta_c, eta_m, [], Pop0_bess);
        s2_costs(run) = s2_cost_run;
        s2_polish_deltas(run) = s2_polish_run;

        % Safe elite: GA BESS+EV population also contains the
        % BESS+uncontrolled-EV Strategy-2 solution.
        %if ~isempty(Pop0_bessev)
        %    Pop0_bessev(2,:) = [bestPbat_s2(:)', EV_ch_uncontrolled(:)', EV_dis_uncontrolled(:)'];
        %end

        % --- Strategy 3: BESS + EV (GA, re-seeded identically) ---
        [bestPbat, bestP_ev_ch, bestP_ev_dis, bestCost, history3, s3_polish_run] = ga_optimization(...
            PV_fore, Load_fore, Price_fore, battery_params, EV_params, ...
            EV_ch_warm, EV_dis_warm, pop_size, maxgen, pc, pm, eta_c, eta_m, seed, Pop0_bessev);

        s3_costs(run) = bestCost;
        s3_polish_deltas(run) = s3_polish_run;
        hist_len = length(history3);
        s3_all_histories(run, 1:hist_len) = history3(:)';
        if hist_len < maxgen
            s3_all_histories(run, hist_len+1:end) = history3(end);
        end

        s3_runs{run} = struct('Pbat', bestPbat, 'P_ev_ch', bestP_ev_ch, ...
            'P_ev_dis', bestP_ev_dis, 'cost', bestCost, 'convergence', history3);
    end

    % --- Polish diagnostic summary ---
    mrc_ga.s2_polish_deltas = s2_polish_deltas;
    mrc_ga.s3_polish_deltas = s3_polish_deltas;
    mrc_ga.s2_polish_mean = mean(s2_polish_deltas);
    mrc_ga.s3_polish_mean = mean(s3_polish_deltas);
    mrc_ga.s2_polish_n_improved = sum(s2_polish_deltas > 1e-6);
    mrc_ga.s3_polish_n_improved = sum(s3_polish_deltas > 1e-6);

    mrc_ga.s2_mean = mean(s2_costs); mrc_ga.s2_std = std(s2_costs);
    mrc_ga.s2_median = median(s2_costs); mrc_ga.s2_min = min(s2_costs); mrc_ga.s2_max = max(s2_costs);
    mrc_ga.s3_mean = mean(s3_costs); mrc_ga.s3_std = std(s3_costs);
    mrc_ga.s3_median = median(s3_costs); mrc_ga.s3_min = min(s3_costs); mrc_ga.s3_max = max(s3_costs);
    mrc_ga.s2_all_costs = s2_costs;
    mrc_ga.s3_all_costs = s3_costs;
    mrc_ga.s3_all_histories = s3_all_histories;

    [~, repr_idx] = min(abs(s3_costs - mrc_ga.s3_median));
    mrc_ga.s3_repr_Pbat = s3_runs{repr_idx}.Pbat;
    mrc_ga.s3_repr_P_ev_ch = s3_runs{repr_idx}.P_ev_ch;
    mrc_ga.s3_repr_P_ev_dis = s3_runs{repr_idx}.P_ev_dis;
    mrc_ga.s3_repr_convergence = s3_runs{repr_idx}.convergence;

    [mrc_ga.s3_repr_cost, mrc_ga.s3_repr_hist] = total_cost_withGrid_and_soc_repair_EV(...
        mrc_ga.s3_repr_Pbat, mrc_ga.s3_repr_P_ev_ch, mrc_ga.s3_repr_P_ev_dis, ...
        PV_fore, Load_fore, Price_fore, SellPrice, H, battery_params.SoC0, ...
        battery_params.SoC_min, battery_params.SoC_max, battery_params.Ecap, ...
        battery_params.Pmax, battery_params.eta_ch, battery_params.eta_dis, ...
        battery_params.dt, EV_params, battery_params);
end

% ----------------------------------------------------------------------
% DIFFERENTIAL EVOLUTION: classic DE/rand/1/bin, mirroring custom_pso's
% and custom_ga's interface and computational budget (population size,
% generation count, early-stopping rule) so PSO vs DE comparisons are
% made on equal footing. Uses the SAME objective function as PSO/GA --
% only the search algorithm differs. DE is a natural fit for this kind
% of bounded, continuous, real-valued problem: its mutation operator
% (scaled vector differences between existing population members)
% requires no hand-designed crossover/mutation scheme the way real-coded
% GA does, and its per-individual greedy selection (trial replaces target
% only if strictly better-or-equal) gives it built-in elitism at the
% individual level.
% ----------------------------------------------------------------------


% ----------------------------------------------------------------------
% Unified, paired multi-run comparison for DE: Strategy 2 (BESS only) and
% Strategy 3 (BESS + EV), with the SAME matched seeds used by
% multirun_pso_compare and multirun_ga_compare, so PSO-run-k, GA-run-k,
% and DE-run-k can all be directly paired against each other. Selects a
% "representative" (median-cost) Strategy-3 run for downstream figures,
% exactly as multirun_pso_compare/multirun_ga_compare do.
% ----------------------------------------------------------------------

%% ==========================
% V2 LOCAL FUNCTIONS (replace the V1 versions of the same names)
% ==========================

function o = merge_opts(o, defaults)
% Fill missing or empty fields of o from defaults.
    if isempty(o), o = struct(); end
    f = fieldnames(defaults);
    for k = 1:numel(f)
        if ~isfield(o, f{k})
            o.(f{k}) = defaults.(f{k});
        end
    end
end

function pe = default_price_enhancement()
% V1 rule: x1.05 if load > 3.5 kW; x1.03 / x0.97 for load ramps of +/-0.3 kW.
    pe = struct('load_thr', 3.5, 'lvl_mult', 1.05, 'ramp_thr', 0.3, ...
                'up_mult', 1.03, 'dn_mult', 0.97);
end

function P = apply_load_adaptive_price_enhancement(P0, L, pe)
% Deterministic load-adaptive price correction, applied identically to
% FCM-TSK, FFNN and LSTM. Works on an H x 1 vector or an N x H matrix
% (rows = forecast origins, columns = horizons). pe holds the parameters
% (default = V1 rule; V2 selects them on the validation set).
    if nargin < 3 || isempty(pe), pe = default_price_enhancement(); end
    was_col = iscolumn(P0);
    if was_col, P0 = P0.'; end
    L = reshape(L, size(P0));
    dL = [zeros(size(L,1),1), diff(L, 1, 2)];
    g_lvl = ones(size(P0));
    g_lvl(L > pe.load_thr) = pe.lvl_mult;
    g_rmp = ones(size(P0));
    g_rmp(dL >  pe.ramp_thr) = pe.up_mult;
    g_rmp(dL < -pe.ramp_thr) = pe.dn_mult;
    P = max(0, P0 .* g_lvl .* g_rmp);
    if was_col, P = P.'; end
end

function [pe_best, tbl] = select_price_enhancement(Pr_hat, Ld_hat, Pr_act, grid)
% Grid search of the price-enhancement parameters on VALIDATION data,
% using forecasts from the train-only (selection-stage) models.
% tbl columns: load_thr lvl_mult ramp_thr up_mult dn_mult val_MAE
    n = numel(grid.load_thr)*numel(grid.lvl_mult)*numel(grid.ramp_thr)* ...
        numel(grid.up_mult)*numel(grid.dn_mult);
    tbl = zeros(n, 6); r = 0;
    best = inf; pe_best = default_price_enhancement();
    for a = grid.load_thr
        for b = grid.lvl_mult
            for c = grid.ramp_thr
                for d = grid.up_mult
                    for e = grid.dn_mult
                        pe = struct('load_thr',a,'lvl_mult',b,'ramp_thr',c,'up_mult',d,'dn_mult',e);
                        P = apply_load_adaptive_price_enhancement(Pr_hat, Ld_hat, pe);
                        mae = mean(abs(P(:) - Pr_act(:)));
                        r = r + 1; tbl(r,:) = [a b c d e mae];
                        if mae < best - 1e-12
                            best = mae; pe_best = pe;
                        end
                    end
                end
            end
        end
    end
end

function s = err_stats(y, yhat)
% MAE, RMSE and nMAE (= MAE / mean(|y|), in %) over all entries.
    e = y(:) - yhat(:);
    s.mae  = mean(abs(e));
    s.rmse = sqrt(mean(e.^2));
    s.nmae = 100 * s.mae / max(mean(abs(y(:))), eps);
end

function fc = forecast_one_origin(t0, D, M, tag, verbose)
% Single source of truth for the 24-h forecasts issued for hours
% t0..t0+H-1 (inputs = hours t0-L..t0-1). Used for the representative
% day, every multi-day day and every test window, so post-processing is
% identical everywhere.
%   D: data struct (PV_hist, Load_hist, Price_hist, EV_SoC_hist,
%      Vehicle_Count_hist, cal_all, hod, mu, sd, LAGS, H, PV_CAPACITY,
%      LOAD_MAX, PRICE_MAX, LOAD_SOFT, PRICE_SOFT)
%   M: model struct (pv, load, price cell arrays; ffnn, lstm structs or
%      []; n_cal_feat; pe; use_pe)
    if nargin < 4, tag = ''; end
    if nargin < 5, verbose = false; end
    H = D.H; L = D.LAGS;
    idx = (t0-L):(t0-1);
    x = [D.PV_hist(idx)', D.Load_hist(idx)', D.Price_hist(idx)', ...
         D.EV_SoC_hist(idx)', D.Vehicle_Count_hist(idx)', D.cal_all(t0,:)];
    x_n = (x - D.mu) ./ D.sd;
    hours = mod(D.hod(t0) + (0:H-1)', 24);
    night = hours >= 20 | hours <= 5;

    PV = zeros(H,1); Ld = zeros(H,1); Pr = zeros(H,1);
    for h = 1:H
        mdl = M.pv{h};
        PV(h) = min(max(0, exp(fuzzy_predict_batch(x_n, mdl.center, mdl.sigma, mdl.a)) - 0.05), D.PV_CAPACITY);
        mdl = M.load{h};
        Ld(h) = max(0, fuzzy_predict_batch(x_n, mdl.center, mdl.sigma, mdl.a));
        mdl = M.price{h};
        Pr(h) = max(0, fuzzy_predict_batch(x_n, mdl.center, mdl.sigma, mdl.a));
    end
    PV(night) = 0;

    % Plausibility screen (soft flag 1.5x, hard clip 3x historical max)
    fc.soft_load  = max(Ld) > D.LOAD_SOFT;
    fc.soft_price = max(Pr) > D.PRICE_SOFT;
    fc.n_clip_load  = sum(Ld > D.LOAD_MAX);
    fc.n_clip_price = sum(Pr > D.PRICE_MAX);
    if verbose && (fc.soft_load || fc.soft_price || fc.n_clip_load || fc.n_clip_price)
        fprintf('  NOTE/WARNING (%s): soft load %d, soft price %d, clipped load hours %d, clipped price hours %d\n', ...
            tag, fc.soft_load, fc.soft_price, fc.n_clip_load, fc.n_clip_price);
    end
    Ld = min(Ld, D.LOAD_MAX);
    Pr = min(Pr, D.PRICE_MAX);

    fc.x_n = x_n; fc.hours = hours;
    fc.PV = PV; fc.Load = Ld; fc.Price_raw = Pr;
    fc.Price_enh = apply_load_adaptive_price_enhancement(Pr, Ld, M.pe);
    if M.use_pe, fc.Price = fc.Price_enh; else, fc.Price = Pr; end

    % ---- B5 ridge benchmark (same inputs and post-processing as HTSK) ----
    fc.ridge = nan_fore(H);
    if isfield(M, 'ridge') && ~isempty(fieldnames(M.ridge))
        rp = zeros(H,1); rl = zeros(H,1); rr = zeros(H,1);
        for h = 1:H
            rp(h) = min(max(0, exp(ridge_predict(x_n, M.ridge.pv{h})) - 0.05), D.PV_CAPACITY);
            rl(h) = ridge_predict(x_n, M.ridge.load{h});
            rr(h) = ridge_predict(x_n, M.ridge.price{h});
        end
        rp(night) = 0;
        fc.ridge.n_clip = sum(rl > D.LOAD_MAX) + sum(rr > D.PRICE_MAX);
        fc.ridge.PV = rp; fc.ridge.Load = min(max(0, rl), D.LOAD_MAX);
        fc.ridge.Price_raw = min(max(0, rr), D.PRICE_MAX); fc.ridge.Price = fc.ridge.Price_raw;
    end

    % ---- FFNN benchmark ----
    fc.ffnn = nan_fore(H);
    if ~isempty(M.ffnn)
        p = min(max(ffnn_predict_batch(x_n, M.ffnn.pv).', 0), D.PV_CAPACITY); p(night) = 0;
        l = ffnn_predict_batch(x_n, M.ffnn.load).';
        r = ffnn_predict_batch(x_n, M.ffnn.price).';
        fc.ffnn.n_clip = sum(l > D.LOAD_MAX) + sum(r > D.PRICE_MAX);
        l = min(max(0, l), D.LOAD_MAX); r = min(max(0, r), D.PRICE_MAX);
        fc.ffnn.PV = p(:); fc.ffnn.Load = l(:); fc.ffnn.Price_raw = r(:);
        fc.ffnn.Price_enh = apply_load_adaptive_price_enhancement(r(:), l(:), M.pe);
        if M.use_pe, fc.ffnn.Price = fc.ffnn.Price_enh; else, fc.ffnn.Price = r(:); end
    end

    % ---- LSTM benchmark ----
    fc.lstm = nan_fore(H);
    if ~isempty(M.lstm)
        xs = flat_inputs_to_lstm_sequences(x_n, L, M.n_cal_feat);
        p = min(max(lstm_predict_batch(xs, M.lstm.pv).', 0), D.PV_CAPACITY); p(night) = 0;
        l = lstm_predict_batch(xs, M.lstm.load).';
        r = lstm_predict_batch(xs, M.lstm.price).';
        fc.lstm.n_clip = sum(l > D.LOAD_MAX) + sum(r > D.PRICE_MAX);
        l = min(max(0, l), D.LOAD_MAX); r = min(max(0, r), D.PRICE_MAX);
        fc.lstm.PV = p(:); fc.lstm.Load = l(:); fc.lstm.Price_raw = r(:);
        fc.lstm.Price_enh = apply_load_adaptive_price_enhancement(r(:), l(:), M.pe);
        if M.use_pe, fc.lstm.Price = fc.lstm.Price_enh; else, fc.lstm.Price = r(:); end
    end

    % ---- B1 persistence (last observed hour) ----
    fc.b1 = nan_fore(H);
    fc.b1.PV = repmat(min(max(D.PV_hist(t0-1),0),D.PV_CAPACITY), H, 1); fc.b1.PV(night) = 0;
    fc.b1.Load = repmat(D.Load_hist(t0-1), H, 1);
    fc.b1.Price = repmat(D.Price_hist(t0-1), H, 1); fc.b1.Price_raw = fc.b1.Price;

    % ---- B2 seasonal persistence: same clock hour on the previous day ----
    % V2 FIX: target hour of horizon h is t0+h-1, so same-hour-yesterday is
    % t0+h-25. V1 used t0+h-24 (one hour late; h=24 used the unobserved
    % actual at t0).
    js = t0 + (1:H)' - 25;
    fc.b2 = nan_fore(H);
    fc.b2.PV = min(max(D.PV_hist(js),0),D.PV_CAPACITY); fc.b2.PV = fc.b2.PV(:); fc.b2.PV(night) = 0;
    fc.b2.Load = D.Load_hist(js); fc.b2.Load = fc.b2.Load(:);
    fc.b2.Price = D.Price_hist(js); fc.b2.Price = fc.b2.Price(:); fc.b2.Price_raw = fc.b2.Price;

    % ---- actuals ----
    ja = t0:(t0+H-1);
    fc.actual.PV = D.PV_hist(ja); fc.actual.PV = fc.actual.PV(:);
    fc.actual.Load = D.Load_hist(ja); fc.actual.Load = fc.actual.Load(:);
    fc.actual.Price = D.Price_hist(ja); fc.actual.Price = fc.actual.Price(:);
end

function s = nan_fore(H)
    s = struct('PV', nan(H,1), 'Load', nan(H,1), 'Price', nan(H,1), ...
               'Price_raw', nan(H,1), 'Price_enh', nan(H,1), 'n_clip', 0);
end

function TW = forecast_all_test_windows(t0_list, D, M)
% Forecasts for every test window (all forecast origins), with identical
% post-processing. Output matrices are N x H (row = origin, col = horizon).
    N = numel(t0_list); H = D.H;
    mods = {'fcm','fcm_raw','ffnn','lstm','b1','b2','ridge'};
    vars = {'PV','Load','Price'};
    for i = 1:numel(mods)
        for j = 1:numel(vars)
            TW.(mods{i}).(vars{j}) = nan(N, H);
        end
    end
    for j = 1:numel(vars), TW.actual.(vars{j}) = nan(N, H); end
    TW.t0 = t0_list(:); TW.hod0 = D.hod(t0_list(:));
    TW.soft_load = false(N,1); TW.soft_price = false(N,1);
    TW.clip_load = zeros(N,1); TW.clip_price = zeros(N,1);
    TW.clip_ffnn = zeros(N,1); TW.clip_lstm = zeros(N,1);
    for n = 1:N
        fc = forecast_one_origin(t0_list(n), D, M, '', false);
        TW.fcm.PV(n,:) = fc.PV; TW.fcm.Load(n,:) = fc.Load; TW.fcm.Price(n,:) = fc.Price;
        TW.fcm_raw.PV(n,:) = fc.PV; TW.fcm_raw.Load(n,:) = fc.Load; TW.fcm_raw.Price(n,:) = fc.Price_raw;
        TW.ffnn.PV(n,:) = fc.ffnn.PV; TW.ffnn.Load(n,:) = fc.ffnn.Load; TW.ffnn.Price(n,:) = fc.ffnn.Price;
        TW.lstm.PV(n,:) = fc.lstm.PV; TW.lstm.Load(n,:) = fc.lstm.Load; TW.lstm.Price(n,:) = fc.lstm.Price;
        TW.b1.PV(n,:) = fc.b1.PV; TW.b1.Load(n,:) = fc.b1.Load; TW.b1.Price(n,:) = fc.b1.Price;
        TW.b2.PV(n,:) = fc.b2.PV; TW.b2.Load(n,:) = fc.b2.Load; TW.b2.Price(n,:) = fc.b2.Price;
        TW.ridge.PV(n,:) = fc.ridge.PV; TW.ridge.Load(n,:) = fc.ridge.Load; TW.ridge.Price(n,:) = fc.ridge.Price;
        TW.actual.PV(n,:) = fc.actual.PV; TW.actual.Load(n,:) = fc.actual.Load; TW.actual.Price(n,:) = fc.actual.Price;
        TW.soft_load(n) = fc.soft_load; TW.soft_price(n) = fc.soft_price;
        TW.clip_load(n) = fc.n_clip_load; TW.clip_price(n) = fc.n_clip_price;
        TW.clip_ffnn(n) = fc.ffnn.n_clip; TW.clip_lstm(n) = fc.lstm.n_clip;
        TW.ffnn_raw_price(n,:) = fc.ffnn.Price_raw; TW.lstm_raw_price(n,:) = fc.lstm.Price_raw;
    end
end

function s = settle_schedule(Pbat, ch, dis, PV, Load, Price, bp, evp)
% Re-cost a FIXED schedule (BESS power, EV charge, EV discharge) against
% the given PV/load/price series (ex-post settlement when the series are
% the actuals). The SoC repair does not depend on PV/load/price, so the
% schedule is identical to the one evaluated ex ante; only grid power and
% cost change.
    H = numel(PV);
    [J, hs] = total_cost_withGrid_and_soc_repair_EV(Pbat, ch, dis, PV(:), Load(:), Price(:), ...
        0.85*Price(:), H, bp.SoC0, bp.SoC_min, bp.SoC_max, bp.Ecap, bp.Pmax, ...
        bp.eta_ch, bp.eta_dis, bp.dt, evp, bp);
    s.J = J; s.monetary = hs.monetary_cost; s.energy = hs.grid_energy_cost;
    s.dc = hs.demand_charge; s.deg = hs.degradation_cost; s.peak = hs.peak_import;
    s.v2g = hs.v2g_service_energy; s.import_kWh = hs.import_kWh; s.export_kWh = hs.export_kWh;
    s.hist = hs;
end

function [totalCost, history] = total_cost_withGrid_and_soc_repair_EV(Pbat, P_ev_ch, P_ev_dis, ...
    PV_fore, Load_fore, Price_fore, SellPrice, H, SoC0, SoC_min, SoC_max, ...
    Ecap, Pmax, eta_ch, eta_dis, dt, EV_params, battery_params)
% V2 changes relative to V1 (repair_mode = 'repair' reproduces V1 logic):
%  (1) battery_params.repair_mode = 'penalty' switches off every SoC/window
%      repair and replaces it by penalties (repair-off ablation);
%  (2) BESS degradation constants read from battery_params
%      (deg_cost_per_cycle, dod_cost) instead of hard-coded 0.05/0.02;
%  (3) every penalty component logged separately (V1 never accumulated
%      penalty_reserve in this function);
%  (4) inner EV discharge clamp uses avail*eta/dt, as repair_ev_schedule;
%  (5) monetary cost, peak import, import/export energy and derating counts
%      are returned in history.
    Pbat = double(Pbat(:)); P_ev_ch = double(P_ev_ch(:)); P_ev_dis = double(P_ev_dis(:));

    EV_capacity_total = EV_params.EV_capacity_total;
    EV_SoC0 = EV_params.EV_SoC0;
    EV_SoC_min = EV_params.EV_SoC_min;
    EV_SoC_max = EV_params.EV_SoC_max;
    eta_ev_ch = EV_params.eta_ev_ch;
    eta_ev_dis = EV_params.eta_ev_dis;
    max_ev_power = EV_params.P_ev_max * EV_params.vehicle_count;
    max_ch_power = getfield_default(EV_params, 'P_ev_ch_max', max_ev_power);
    max_dis_power = getfield_default(EV_params, 'P_ev_dis_max', max_ev_power);
    ev_degradation_cost = EV_params.ev_degradation_cost;

    repair_mode = getfield_default(battery_params, 'repair_mode', 'repair');
    use_repair = ~strcmpi(repair_mode, 'penalty');
    w_soc_pen = getfield_default(battery_params, 'repair_off_penalty', 100.0);
    start_hour = getfield_default(EV_params, 'horizon_start_hour', 0);
    no_charge_hours = getfield_default(EV_params, 'no_charge_hours', []);
    v2g_allowed_hours = getfield_default(EV_params, 'v2g_allowed_hours', []);

    if use_repair
        [P_ev_ch, P_ev_dis] = repair_ev_schedule(P_ev_ch, P_ev_dis, EV_params, dt);
    end

    SoC = SoC0;
    soc_smoothing_weight = getfield_default(battery_params, 'soc_smoothing_weight', 0.0);
    SoC_reserve = getfield_default(battery_params, 'SoC_reserve', 0.35);
    reserve_weight = getfield_default(battery_params, 'reserve_soc_weight', 50.0);
    soc_smoothing_penalty = 0;
    EV_SoC = EV_SoC0;

    totalCost = 0;
    history.GridPower = zeros(H, 1);
    history.SoC = zeros(H, 1);
    history.EV_SoC = zeros(H, 1);
    history.Pbat = zeros(H, 1);
    history.P_ev_ch = zeros(H, 1);
    history.P_ev_dis = zeros(H, 1);
    history.gridCost = zeros(H, 1);

    degradation_cost_per_cycle = getfield_default(battery_params, 'deg_cost_per_cycle', 0.05);
    cycle_depth_penalty = getfield_default(battery_params, 'dod_cost', 0.02);
    demand_charge_rate = battery_params.demand_charge_rate;

    total_ev_charged = 0;
    total_ev_discharged = 0;
    prev_ev_mode = 0;
    mode_changes = 0;
    ev_soc_violations = 0;
    n_derate_ch = 0; n_derate_dis = 0;

    penalty_mode_change = 0;
    penalty_reserve = 0;
    penalty_mutex = 0;
    penalty_window = 0;
    penalty_energy_mismatch = 0;
    penalty_net_discharge = 0;
    penalty_charge_ratio = 0;
    penalty_excess_ev_cycle = 0;
    penalty_ev_soc = 0;
    penalty_daily_discharge = 0;
    penalty_bess_cycles = 0;
    penalty_soc_violation = 0;
    soc_violation_kWh = 0;
    ev_terminal_soc_penalty = 0;
    v2g_service_penalty = 0;
    mode_change_cost = getfield_default(EV_params, 'mode_change_cost', 0.20);

    for h = 1:H
        P_ev_ch(h) = min(max(P_ev_ch(h), 0), max_ch_power);
        P_ev_dis(h) = min(max(P_ev_dis(h), 0), max_dis_power);

        if use_repair
            if P_ev_ch(h) > 0.01 && P_ev_dis(h) > 0.01
                pm = 100 * (P_ev_ch(h) + P_ev_dis(h));
                penalty_mutex = penalty_mutex + pm;
                totalCost = totalCost + pm;
                if P_ev_ch(h) > P_ev_dis(h)
                    P_ev_dis(h) = 0;
                else
                    P_ev_ch(h) = 0;
                end
            end
            max_discharge_power = max(0, (EV_SoC - EV_SoC_min) * EV_capacity_total) * eta_ev_dis / max(dt, 1e-12);
            P_ev_dis(h) = min(P_ev_dis(h), max_discharge_power);
            available_capacity = (EV_SoC_max - EV_SoC) * EV_capacity_total;
            max_charge_power = available_capacity / (dt * eta_ev_ch + 1e-6);
            P_ev_ch(h) = min(P_ev_ch(h), max_charge_power);
        else
            if P_ev_ch(h) > 0.01 && P_ev_dis(h) > 0.01
                pm = 100 * (P_ev_ch(h) + P_ev_dis(h));
                penalty_mutex = penalty_mutex + pm;
                totalCost = totalCost + pm;
            end
            hr = mod(start_hour + h - 1, 24);
            if ~isempty(no_charge_hours) && ismember(hr, no_charge_hours) && P_ev_ch(h) > 0
                penalty_window = penalty_window + w_soc_pen * P_ev_ch(h) * dt;
            end
            if ~isempty(v2g_allowed_hours) && ~ismember(hr, v2g_allowed_hours) && P_ev_dis(h) > 0
                penalty_window = penalty_window + w_soc_pen * P_ev_dis(h) * dt;
            end
        end

        if EV_SoC > 0.80 && P_ev_ch(h) > 0
            P_ev_ch(h) = P_ev_ch(h) * 0.5;
            n_derate_ch = n_derate_ch + 1;
        end
        if EV_SoC < 0.30 && P_ev_dis(h) > 0
            P_ev_dis(h) = P_ev_dis(h) * 0.3;
            n_derate_dis = n_derate_dis + 1;
        end

        history.P_ev_ch(h) = P_ev_ch(h);
        history.P_ev_dis(h) = P_ev_dis(h);
        total_ev_charged = total_ev_charged + P_ev_ch(h) * dt;
        total_ev_discharged = total_ev_discharged + P_ev_dis(h) * dt;

        current_mode = 0;
        if P_ev_ch(h) > 0.1
            current_mode = 1;
        elseif P_ev_dis(h) > 0.1
            current_mode = -1;
        end
        if current_mode ~= 0 && current_mode ~= prev_ev_mode && prev_ev_mode ~= 0
            mode_changes = mode_changes + 1;
            penalty_mode_change = penalty_mode_change + mode_change_cost;
            totalCost = totalCost + mode_change_cost;
        end
        prev_ev_mode = current_mode;

        if use_repair
            P_bess = clamp_power_to_soc(Pbat(h), SoC, SoC_min, SoC_max, Ecap, Pmax, eta_ch, eta_dis, dt);
        else
            P_bess = min(max(Pbat(h), -Pmax), Pmax);
        end
        history.Pbat(h) = P_bess;
        if P_bess >= 0
            dSoC = -(P_bess * dt) / (eta_dis * Ecap + 1e-12);
        else
            dSoC = ((-P_bess) * dt * eta_ch) / (Ecap + 1e-12);
        end
        SoC = SoC + dSoC;
        if use_repair
            SoC = max(SoC_min, min(SoC_max, SoC));
        else
            soc_violation_kWh = soc_violation_kWh + ...
                (max(0, SoC_min - SoC) + max(0, SoC - SoC_max)) * Ecap;
        end
        history.SoC(h) = SoC;
        if h > 1
            soc_smoothing_penalty = soc_smoothing_penalty + ...
                soc_smoothing_weight * (history.SoC(h) - history.SoC(h-1))^2;
        end
        rp = reserve_weight * max(0, SoC_reserve - SoC)^2;
        penalty_reserve = penalty_reserve + rp;
        totalCost = totalCost + rp;

        dEV_SoC = (P_ev_ch(h) * dt * eta_ev_ch - P_ev_dis(h) * dt / eta_ev_dis) / EV_capacity_total;
        EV_SoC = EV_SoC + dEV_SoC;
        if use_repair
            if EV_SoC < EV_SoC_min
                ev_soc_violations = ev_soc_violations + 1;
                EV_SoC = EV_SoC_min;
            elseif EV_SoC > EV_SoC_max
                ev_soc_violations = ev_soc_violations + 1;
                EV_SoC = EV_SoC_max;
            end
        else
            soc_violation_kWh = soc_violation_kWh + ...
                (max(0, EV_SoC_min - EV_SoC) + max(0, EV_SoC - EV_SoC_max)) * EV_capacity_total;
        end
        history.EV_SoC(h) = EV_SoC;

        Grid = Load_fore(h) - PV_fore(h) - P_bess - P_ev_dis(h) + P_ev_ch(h);
        history.GridPower(h) = Grid;
        if Grid >= 0
            gridCost = Grid * Price_fore(h) * dt;
        else
            gridCost = Grid * SellPrice(h) * dt;
        end
        history.gridCost(h) = gridCost;
        totalCost = totalCost + gridCost;
    end

    actual_soc_change = (EV_SoC - EV_SoC0) * EV_capacity_total;
    expected_soc_change = total_ev_charged * eta_ev_ch - total_ev_discharged / eta_ev_dis;
    energy_mismatch = abs(actual_soc_change - expected_soc_change);
    if energy_mismatch > 0.1
        penalty_energy_mismatch = energy_mismatch * 100;
        totalCost = totalCost + penalty_energy_mismatch;
    end

    net_ev_energy = total_ev_discharged - total_ev_charged;
    max_net_discharge_frac = getfield_default(EV_params, 'max_net_discharge_frac', 0.05);
    if net_ev_energy > EV_capacity_total * max_net_discharge_frac
        penalty_net_discharge = (net_ev_energy - EV_capacity_total * max_net_discharge_frac) * 10;
        totalCost = totalCost + penalty_net_discharge;
    end

    if total_ev_discharged > 0.5
        charge_ratio = total_ev_charged / total_ev_discharged;
        if charge_ratio < 0.7
            penalty_charge_ratio = (0.7 - charge_ratio) * total_ev_discharged * 8;
            totalCost = totalCost + penalty_charge_ratio;
        end
    end

    total_ev_cycled = total_ev_charged + total_ev_discharged;
    if total_ev_cycled > EV_capacity_total * 1.2
        penalty_excess_ev_cycle = (total_ev_cycled - EV_capacity_total * 1.2) * 0.20;
        totalCost = totalCost + penalty_excess_ev_cycle;
    end

    EV_final_soc_req = getfield_default(EV_params, 'EV_final_soc_req', 0.50);
    ev_terminal_shortage_cost = getfield_default(EV_params, 'ev_terminal_shortage_cost', 50.0);
    if history.EV_SoC(end) < EV_final_soc_req
        ev_terminal_soc_penalty = (EV_final_soc_req - history.EV_SoC(end)) * EV_capacity_total * ev_terminal_shortage_cost;
        totalCost = totalCost + ev_terminal_soc_penalty;
    end

    v2g_required_energy = getfield_default(EV_params, 'v2g_required_energy', 0.0);
    v2g_requirement_weight = getfield_default(EV_params, 'v2g_requirement_weight', 0.0);
    if ~isempty(v2g_allowed_hours)
        hrs = mod(start_hour + (0:H-1), 24);
        idx_v2g = ismember(hrs, v2g_allowed_hours);
        v2g_service_energy = sum(history.P_ev_dis(idx_v2g)) * dt;
    else
        v2g_service_energy = sum(history.P_ev_dis) * dt;
    end
    if v2g_required_energy > 0 && v2g_requirement_weight > 0
        v2g_overdelivery_weight = getfield_default(EV_params, 'v2g_overdelivery_weight', 0.0);
        v2g_overdelivery_margin = getfield_default(EV_params, 'v2g_overdelivery_margin', 1.25);
        v2g_short = max(0, v2g_required_energy - v2g_service_energy);
        v2g_over  = max(0, v2g_service_energy - v2g_overdelivery_margin * v2g_required_energy);
        v2g_service_penalty = v2g_requirement_weight * v2g_short^2 + v2g_overdelivery_weight * v2g_over^2;
        totalCost = totalCost + v2g_service_penalty;
    end

    if ev_soc_violations > 0
        penalty_ev_soc = ev_soc_violations * 10;
        totalCost = totalCost + penalty_ev_soc;
    end

    max_daily_discharge = EV_capacity_total * 0.25;
    if total_ev_discharged > max_daily_discharge
        penalty_daily_discharge = (total_ev_discharged - max_daily_discharge) * 2;
        totalCost = totalCost + penalty_daily_discharge;
    end

    if ~use_repair
        penalty_soc_violation = w_soc_pen * soc_violation_kWh;
        totalCost = totalCost + penalty_soc_violation + penalty_window;
    end

    bess_throughput = sum(abs(history.Pbat)) * dt;
    bess_cycles = bess_throughput / (2 * Ecap);
    if bess_cycles > 1.0
        penalty_bess_cycles = (bess_cycles - 1.0) * 10;
        totalCost = totalCost + penalty_bess_cycles;
    end

    max_dod = max(abs(history.SoC - SoC0));
    dod_penalty = cycle_depth_penalty * max_dod * bess_cycles;
    bess_degradation = degradation_cost_per_cycle * bess_cycles + dod_penalty;

    ev_throughput = sum(history.P_ev_ch + history.P_ev_dis) * dt;
    ev_cycles = ev_throughput / (2 * EV_capacity_total);
    ev_degradation = ev_degradation_cost * ev_cycles;

    peak_demand = max(history.GridPower);
    demand_charge = demand_charge_rate * max(0, peak_demand);

    demand_shaping_weight = getfield_default(battery_params, 'demand_shaping_weight', 0.0);
    demand_shaping_p = getfield_default(battery_params, 'demand_shaping_p', 8);
    gp_pos = max(0, history.GridPower);
    p_norm_demand = (sum(gp_pos.^demand_shaping_p) + 1e-12)^(1/demand_shaping_p);
    demand_shaping_penalty = demand_shaping_weight * demand_charge_rate * ...
        max(0, p_norm_demand - max(0, peak_demand));

    terminal_soc_weight = getfield_default(battery_params, 'terminal_soc_weight', 0.0);
    terminal_soc_target = getfield_default(battery_params, 'terminal_soc_target', SoC0);
    terminal_soc_penalty = terminal_soc_weight * (history.SoC(end) - terminal_soc_target)^2;

    grid_energy_cost = sum(history.gridCost);
    other_penalty_cost = totalCost - grid_energy_cost;
    degradation_cost = bess_degradation + ev_degradation;

    totalCost = grid_energy_cost + other_penalty_cost + degradation_cost + ...
                demand_charge + terminal_soc_penalty + soc_smoothing_penalty + demand_shaping_penalty;

    history.grid_energy_cost = grid_energy_cost;
    history.other_penalty_cost = other_penalty_cost;
    history.soc_smoothing_penalty = soc_smoothing_penalty;
    history.equivalent_cycles = bess_cycles;
    history.max_dod = max_dod;
    history.degradation_cost = degradation_cost;
    history.bess_degradation = bess_degradation;
    history.ev_degradation = ev_degradation;
    history.peak_demand = peak_demand;
    history.peak_import = max(0, peak_demand);
    history.demand_charge = demand_charge;
    history.demand_shaping_penalty = demand_shaping_penalty;
    history.terminal_soc_penalty = terminal_soc_penalty;
    history.energy_cost = grid_energy_cost;
    history.monetary_cost = grid_energy_cost + degradation_cost + demand_charge;
    history.import_kWh = sum(max(0, history.GridPower)) * dt;
    history.export_kWh = -sum(min(0, history.GridPower)) * dt;
    history.ev_cycles = ev_cycles;
    history.ev_throughput = ev_throughput;
    history.total_ev_charged = total_ev_charged;
    history.total_ev_discharged = total_ev_discharged;
    history.mode_changes = mode_changes;
    history.n_derate_ch = n_derate_ch;
    history.n_derate_dis = n_derate_dis;
    history.repair_mode = repair_mode;

    history.penalty_mode_change = penalty_mode_change;
    history.penalty_reserve = penalty_reserve;
    history.penalty_mutex = penalty_mutex;
    history.penalty_window = penalty_window;
    history.penalty_energy_mismatch = penalty_energy_mismatch;
    history.penalty_net_discharge = penalty_net_discharge;
    history.penalty_charge_ratio = penalty_charge_ratio;
    history.penalty_excess_ev_cycle = penalty_excess_ev_cycle;
    history.penalty_ev_soc = penalty_ev_soc;
    history.penalty_daily_discharge = penalty_daily_discharge;
    history.penalty_bess_cycles = penalty_bess_cycles;
    history.penalty_soc_violation = penalty_soc_violation;
    history.soc_violation_kWh = soc_violation_kWh;
    history.ev_terminal_soc_penalty = ev_terminal_soc_penalty;
    history.v2g_service_penalty = v2g_service_penalty;
    history.v2g_service_energy = v2g_service_energy;
end

function [x_polished, f_polished, n_evals] = local_polish(objfun, x0, lb, ub, max_passes, init_step_frac, shrink_factor, min_step_frac)
% Deterministic coordinate (compass) search, applied identically after PSO
% and DE. V2: dimensions with zero range (e.g. EV discharge in the no-V2G
% ablation) are skipped; otherwise identical to V1.
    if nargin < 5  || isempty(max_passes),     max_passes = 20;     end
    if nargin < 6  || isempty(init_step_frac), init_step_frac = 0.05; end
    if nargin < 7  || isempty(shrink_factor),  shrink_factor = 0.5;  end
    if nargin < 8  || isempty(min_step_frac),  min_step_frac = 1e-3; end

    lb = lb(:); ub = ub(:); x = x0(:);
    dim = numel(x);
    active = (ub - lb) > 0;
    range = max(ub - lb, 1e-12);
    step = init_step_frac * range;
    min_step = min_step_frac * range;

    f_best = objfun(x);
    n_evals = 1;

    for pass = 1:max_passes
        improved_this_pass = false;
        for i = 1:dim
            if ~active(i) || step(i) <= min_step(i)
                continue;
            end
            x_plus = x;  x_plus(i) = min(x(i) + step(i), ub(i));
            f_plus = objfun(x_plus);  n_evals = n_evals + 1;
            x_minus = x; x_minus(i) = max(x(i) - step(i), lb(i));
            f_minus = objfun(x_minus); n_evals = n_evals + 1;
            if f_plus < f_best && f_plus <= f_minus
                x = x_plus; f_best = f_plus; improved_this_pass = true;
            elseif f_minus < f_best
                x = x_minus; f_best = f_minus; improved_this_pass = true;
            end
        end
        if ~improved_this_pass
            step = step * shrink_factor;
            if all(step(active) <= min_step(active))
                break;
            end
        end
    end
    x_polished = x;
    f_polished = f_best;
end

function [gbestX, gbestF, history, polish_delta, info] = custom_pso(objfun, dim, lb, ub, swarm_size, maxiter, w, c1, c2, vel_clamp, warm_start, init_pop, polish, opts)
% PSO with linearly decaying inertia (w -> 0.4w), per-dimension velocity
% clamp, optional shared initial population and identical local polish.
% V2: opts.patience (default 60 = V1; Inf = no early stopping, used for the
% equal-evaluation-budget study) and an info output with evaluation counts.
    if nargin < 11, warm_start = []; end
    if nargin < 12, init_pop = []; end
    if nargin < 13 || isempty(polish), polish = true; end
    if nargin < 14, opts = struct(); end
    opts = merge_opts(opts, struct('patience', 60));
    lb = lb(:); ub = ub(:);
    if isscalar(vel_clamp)
        vel_clamp = vel_clamp * ones(1, dim);
    else
        vel_clamp = vel_clamp(:)';
    end
    if ~isempty(init_pop)
        X = min(max(init_pop, lb'), ub');
    else
        X = (rand(swarm_size, dim) * 0.4 - 0.2) .* (ub' - lb') + 0;
        X = min(max(X, lb'), ub');
        if ~isempty(warm_start)
            X(1,:) = min(max(warm_start(:)', lb'), ub');
        end
    end
    V = zeros(size(X));
    pbestX = X;
    pbestF = zeros(swarm_size, 1);
    for i = 1:swarm_size
        pbestF(i) = objfun(X(i,:)');
    end
    nfe = swarm_size;
    [gbestF, idx] = min(pbestF);
    gbestX = pbestX(idx,:)';
    history = [];
    no_improve = 0;
    best_prev = gbestF;
    w_max = w; w_min = 0.4 * w;
    it_done = 0;
    for it = 1:maxiter
        if maxiter > 1
            w_it = w_max - (w_max - w_min) * (it-1) / (maxiter-1);
        else
            w_it = w_max;
        end
        for i = 1:swarm_size
            r1 = rand(dim, 1);
            r2 = rand(dim, 1);
            V(i,:) = (w_it * V(i,:))' + c1*r1.*(pbestX(i,:)' - X(i,:)') + c2*r2.*(gbestX - X(i,:)');
            V(i,:) = min(max(V(i,:), -vel_clamp), vel_clamp);
            X(i,:) = X(i,:) + V(i,:);
            X(i,:) = min(max(X(i,:), lb'), ub');
            val = objfun(X(i,:)');
            nfe = nfe + 1;
            if val < pbestF(i)
                pbestF(i) = val;
                pbestX(i,:) = X(i,:);
            end
        end
        [minF, idx] = min(pbestF);
        if minF < gbestF
            gbestF = minF;
            gbestX = pbestX(idx,:)';
        end
        history = [history; gbestF]; %#ok<AGROW>
        it_done = it;
        if gbestF < best_prev - 1e-9
            best_prev = gbestF; no_improve = 0;
        else
            no_improve = no_improve + 1;
        end
        if no_improve > opts.patience
            disp("  PSO early stopping (no improvement)");
            break;
        end
    end
    info.f_prepolish = gbestF;
    info.nfe_main = nfe;
    info.iters = it_done;
    info.nfe_polish = 0;
    if polish
        [gbestX, gbestF, npol] = local_polish(objfun, gbestX, lb, ub);
        polish_delta = info.f_prepolish - gbestF;
        info.nfe_polish = npol;
    else
        polish_delta = 0;
    end
    info.nfe_total = info.nfe_main + info.nfe_polish;
end

function [gbestX, gbestF, history, polish_delta, info] = custom_de(objfun, dim, lb, ub, pop_size, maxgen, F, CR, warm_start, init_pop, polish, opts)
% DE/rand/1/bin. V2 options:
%   opts.patience (default 150 = V1; Inf = no early stopping)
%   opts.F_mode   'dither' (V1: F ~ U(0.5,1) per generation) or 'fixed'
%   opts.F_fixed  value used when F_mode = 'fixed' (default = F argument)
%   opts.update   'async' (V1: in-place replacement) or 'sync' (classic
%                 generational replacement, Storn & Price)
% With default options the random-number stream and results equal V1.
    if nargin < 7  || isempty(F),      F = 0.8;     end
    if nargin < 8  || isempty(CR),     CR = 0.9;    end
    if nargin < 9,  warm_start = [];                end
    if nargin < 10, init_pop = [];                   end
    if nargin < 11 || isempty(polish), polish = true; end
    if nargin < 12, opts = struct(); end
    opts = merge_opts(opts, struct('patience', 150, 'F_mode', 'dither', 'F_fixed', F, 'update', 'async'));
    lb = lb(:)'; ub = ub(:)';
    if ~isempty(init_pop)
        Pop = min(max(init_pop, lb), ub);
    else
        Pop = lb + rand(pop_size, dim) .* (ub - lb);
        if ~isempty(warm_start)
            Pop(1,:) = min(max(warm_start(:)', lb), ub);
        end
    end
    Fit = zeros(pop_size, 1);
    for i = 1:pop_size
        Fit(i) = objfun(Pop(i,:)');
    end
    nfe = pop_size;
    [gbestF, idx] = min(Fit);
    gbestX = Pop(idx,:)';
    history = [];
    no_improve = 0;
    best_prev = gbestF;
    sync = strcmpi(opts.update, 'sync');
    gen_done = 0;
    for gen = 1:maxgen
        if strcmpi(opts.F_mode, 'dither')
            F_g = 0.5 + 0.5*rand;
        else
            F_g = opts.F_fixed;
        end
        if sync
            PopOld = Pop; NewPop = Pop; NewFit = Fit;
        end
        for i = 1:pop_size
            candidates = setdiff(1:pop_size, i);
            r = candidates(randperm(numel(candidates), 3));
            if sync
                mutant = PopOld(r(1),:) + F_g * (PopOld(r(2),:) - PopOld(r(3),:));
                trial = PopOld(i,:);
            else
                mutant = Pop(r(1),:) + F_g * (Pop(r(2),:) - Pop(r(3),:));
                trial = Pop(i,:);
            end
            mutant = min(max(mutant, lb), ub);
            j_rand = randi(dim);
            mask = rand(1,dim) < CR;
            mask(j_rand) = true;
            trial(mask) = mutant(mask);
            f_trial = objfun(trial');
            nfe = nfe + 1;
            if sync
                if f_trial <= Fit(i)
                    NewPop(i,:) = trial; NewFit(i) = f_trial;
                end
            else
                if f_trial <= Fit(i)
                    Pop(i,:) = trial; Fit(i) = f_trial;
                end
            end
        end
        if sync
            Pop = NewPop; Fit = NewFit;
        end
        [minF, idx] = min(Fit);
        if minF < gbestF
            gbestF = minF;
            gbestX = Pop(idx,:)';
        end
        history = [history; gbestF]; %#ok<AGROW>
        gen_done = gen;
        if gbestF < best_prev - 1e-9
            best_prev = gbestF; no_improve = 0;
        else
            no_improve = no_improve + 1;
        end
        if no_improve > opts.patience
            disp("  DE early stopping (no improvement)");
            break;
        end
    end
    info.f_prepolish = gbestF;
    info.nfe_main = nfe;
    info.iters = gen_done;
    info.nfe_polish = 0;
    if polish
        [gbestX, gbestF, npol] = local_polish(objfun, gbestX, lb, ub);
        polish_delta = info.f_prepolish - gbestF;
        info.nfe_polish = npol;
    else
        polish_delta = 0;
    end
    info.nfe_total = info.nfe_main + info.nfe_polish;
end

function [lb, ub] = bessev_bounds(H, battery_params, EV_params)
    max_ev_power = EV_params.P_ev_max * EV_params.vehicle_count;
    max_ev_ch_power = getfield_default(EV_params, 'P_ev_ch_max', max_ev_power);
    max_ev_dis_power = getfield_default(EV_params, 'P_ev_dis_max', max_ev_power);
    lb = [-battery_params.Pmax * ones(H, 1); zeros(2*H, 1)];
    ub = [ battery_params.Pmax * ones(H, 1); max_ev_ch_power * ones(H, 1); max_ev_dis_power * ones(H, 1)];
end

function f = bessev_objective(x, H, PV_fore, Load_fore, Price_fore, battery_params, EV_params)
    f = total_cost_withGrid_and_soc_repair_EV(x(1:H), x(H+1:2*H), x(2*H+1:3*H), ...
        PV_fore, Load_fore, Price_fore, 0.85*Price_fore, H, battery_params.SoC0, ...
        battery_params.SoC_min, battery_params.SoC_max, battery_params.Ecap, ...
        battery_params.Pmax, battery_params.eta_ch, battery_params.eta_dis, ...
        battery_params.dt, EV_params, battery_params);
end

function [bestPbat, bestP_ev_ch, bestP_ev_dis, bestCost, history, polish_delta, info] = pso_optimization(...
    PV_fore, Load_fore, Price_fore, battery_params, EV_params, ...
    EV_ch_warm, EV_dis_warm, swarm_size, maxiter, w_inertia, c1, c2, vel_clamp_factor, seed, init_pop, algo_opts)
    if nargin < 15, init_pop = []; end
    if nargin < 16, algo_opts = struct(); end
    H = length(PV_fore);
    [lb, ub] = bessev_bounds(H, battery_params, EV_params);
    vel_clamp = (vel_clamp_factor * (ub - lb))';
    objfun = @(x) bessev_objective(x, H, PV_fore, Load_fore, Price_fore, battery_params, EV_params);
    if ~isempty(EV_ch_warm) && ~isempty(EV_dis_warm)
        warm_start = [zeros(1,H), EV_ch_warm(:)', EV_dis_warm(:)'];
    else
        warm_start = [];
    end
    rng(seed);
    [best_x, bestCost, history, polish_delta, info] = custom_pso(objfun, 3*H, lb, ub, ...
        swarm_size, maxiter, w_inertia, c1, c2, vel_clamp, warm_start, init_pop, true, algo_opts);
    bestPbat = best_x(1:H);
    bestP_ev_ch = best_x(H+1:2*H);
    bestP_ev_dis = best_x(2*H+1:3*H);
end

function [bestPbat, bestP_ev_ch, bestP_ev_dis, bestCost, history, polish_delta, info] = de_optimization(...
    PV_fore, Load_fore, Price_fore, battery_params, EV_params, ...
    EV_ch_warm, EV_dis_warm, pop_size, maxgen, F, CR, seed, init_pop, algo_opts)
    if nargin < 13, init_pop = []; end
    if nargin < 14, algo_opts = struct(); end
    H = length(PV_fore);
    [lb, ub] = bessev_bounds(H, battery_params, EV_params);
    objfun = @(x) bessev_objective(x, H, PV_fore, Load_fore, Price_fore, battery_params, EV_params);
    if ~isempty(EV_ch_warm) && ~isempty(EV_dis_warm)
        warm_start = [zeros(1,H), EV_ch_warm(:)', EV_dis_warm(:)'];
    else
        warm_start = [];
    end
    rng(seed);
    [best_x, bestCost, history, polish_delta, info] = custom_de(objfun, 3*H, lb, ub, ...
        pop_size, maxgen, F, CR, warm_start, init_pop, true, algo_opts);
    bestPbat = best_x(1:H);
    bestP_ev_ch = best_x(H+1:2*H);
    bestP_ev_dis = best_x(2*H+1:3*H);
end

function mrc = multirun_pso_compare(PV_fore, Load_fore, Price_fore, BuyPrice, SellPrice, ...
    battery_params, EV_params, EV_params_base, EV_ch_warm, EV_dis_warm, EV_ch_uncontrolled, EV_dis_uncontrolled, ...
    H, swarm_size, maxiter, w_inertia, c1, c2, vel_clamp_factor, n_runs, seed_base, shared_init, opts)
% Paired multi-run PSO for Strategy 2 (BESS + uncontrolled EV) and
% Strategy 3 (BESS + optimised EV/V2G). V2 additions (opts):
%   opts.algo    options passed to custom_pso (patience)
%   opts.run_s2  run Strategy 2 (default true); opts.run_s3 (default true)
%   opts.expost  [] or struct(PV,Load,Price) of ACTUALS for ex-post settlement
% Per run it stores raw schedules, objective J, monetary cost, peak import,
% V2G energy, evaluation counts and pre-polish cost. D11 fix: the Strategy-2
% velocity clamp is 0.25 x range (was 0.25 x Pmax = 0.125 x range).
    if nargin < 22, shared_init = []; end
    if nargin < 23, opts = struct(); end
    opts = merge_opts(opts, struct('algo', struct(), 'run_s2', true, 'run_s3', true, 'expost', []));
    dt = battery_params.dt;
    is_penalty = strcmpi(getfield_default(battery_params, 'repair_mode', 'repair'), 'penalty');
    has_ex = ~isempty(opts.expost);

    nanv = nan(n_runs,1);
    s2_costs = nanv; s2_monetary = nanv; s2_peak = nanv; s2_polish_deltas = nanv;
    s2_nfe = nanv; s2_prepolish = nanv; s2_ex_monetary = nanv; s2_ex_J = nanv; s2_ex_peak = nanv;
    s2_Pbat = nan(H, n_runs);
    s3_costs = nanv; s3_monetary = nanv; s3_peak = nanv; s3_polish_deltas = nanv;
    s3_nfe = nanv; s3_prepolish = nanv; s3_v2g = nanv; s3_soc_viol = nanv;
    s3_ex_monetary = nanv; s3_ex_J = nanv; s3_ex_peak = nanv;
    s3_rep_monetary = nanv; s3_rep_ex_monetary = nanv;
    s3_ev_ch_energy = nanv; s3_ev_dis_energy = nanv; s3_ev_final_soc = nanv;
    s3_dc = nanv; s3_energy = nanv; s3_deg = nanv;
    s3_x = nan(3*H, n_runs);
    s3_all_histories = zeros(n_runs, maxiter);
    s3_runs = cell(n_runs,1);

    lb_bess = -battery_params.Pmax * ones(H, 1);
    ub_bess =  battery_params.Pmax * ones(H, 1);
    vel_clamp_bess = vel_clamp_factor * (ub_bess - lb_bess)';

    objfun_bess_only = @(Pbat) total_cost_withGrid_and_soc_repair_EV(Pbat, ...
        EV_ch_uncontrolled, EV_dis_uncontrolled, ...
        PV_fore, Load_fore, Price_fore, SellPrice, H, battery_params.SoC0, ...
        battery_params.SoC_min, battery_params.SoC_max, battery_params.Ecap, ...
        battery_params.Pmax, battery_params.eta_ch, battery_params.eta_dis, ...
        dt, EV_params_base, battery_params);

    for run = 1:n_runs
        seed = seed_base + run;
        if ~isempty(shared_init)
            Pop0_bess = shared_init{run}.bess;
            Pop0_bessev = shared_init{run}.bessev;
        else
            Pop0_bess = []; Pop0_bessev = [];
        end

        if opts.run_s2
            rng(seed);
            [bestPbat_s2, s2_cost_run, ~, s2_polish_run, inf2] = custom_pso(objfun_bess_only, H, lb_bess, ub_bess, ...
                swarm_size, maxiter, w_inertia, c1, c2, vel_clamp_bess, [], Pop0_bess, true, opts.algo);
            s2_costs(run) = s2_cost_run;
            s2_polish_deltas(run) = s2_polish_run;
            s2_nfe(run) = inf2.nfe_total; s2_prepolish(run) = inf2.f_prepolish;
            s2_Pbat(:, run) = bestPbat_s2(:);
            r2 = settle_schedule(bestPbat_s2, EV_ch_uncontrolled, EV_dis_uncontrolled, ...
                PV_fore, Load_fore, Price_fore, battery_params, EV_params_base);
            s2_monetary(run) = r2.monetary; s2_peak(run) = r2.peak;
            if has_ex
                e2 = settle_schedule(bestPbat_s2, EV_ch_uncontrolled, EV_dis_uncontrolled, ...
                    opts.expost.PV, opts.expost.Load, opts.expost.Price, battery_params, EV_params_base);
                s2_ex_monetary(run) = e2.monetary; s2_ex_J(run) = e2.J; s2_ex_peak(run) = e2.peak;
            end
        end

        if opts.run_s3
            [bestPbat, bestP_ev_ch, bestP_ev_dis, bestCost, history3, s3_polish_run, inf3] = pso_optimization(...
                PV_fore, Load_fore, Price_fore, battery_params, EV_params, ...
                EV_ch_warm, EV_dis_warm, swarm_size, maxiter, w_inertia, c1, c2, vel_clamp_factor, seed, Pop0_bessev, opts.algo);
            s3_costs(run) = bestCost;
            s3_polish_deltas(run) = s3_polish_run;
            s3_nfe(run) = inf3.nfe_total; s3_prepolish(run) = inf3.f_prepolish;
            s3_x(:, run) = [bestPbat(:); bestP_ev_ch(:); bestP_ev_dis(:)];
            r3 = settle_schedule(bestPbat, bestP_ev_ch, bestP_ev_dis, PV_fore, Load_fore, Price_fore, battery_params, EV_params);
            hist3_run = r3.hist;
            s3_monetary(run) = r3.monetary; s3_peak(run) = r3.peak; s3_v2g(run) = r3.v2g;
            s3_dc(run) = r3.dc; s3_energy(run) = r3.energy; s3_deg(run) = r3.deg;
            s3_soc_viol(run) = hist3_run.soc_violation_kWh;
            s3_ev_ch_energy(run) = sum(hist3_run.P_ev_ch) * dt;
            s3_ev_dis_energy(run) = sum(hist3_run.P_ev_dis) * dt;
            s3_ev_final_soc(run) = hist3_run.EV_SoC(end);
            if has_ex
                e3 = settle_schedule(bestPbat, bestP_ev_ch, bestP_ev_dis, ...
                    opts.expost.PV, opts.expost.Load, opts.expost.Price, battery_params, EV_params);
                s3_ex_monetary(run) = e3.monetary; s3_ex_J(run) = e3.J; s3_ex_peak(run) = e3.peak;
            end
            if is_penalty
                % Repair-off ablation: cost of the SAME raw schedule after
                % applying the feasibility repair (what could actually run).
                bp_rep = battery_params; bp_rep.repair_mode = 'repair';
                rr = settle_schedule(bestPbat, bestP_ev_ch, bestP_ev_dis, PV_fore, Load_fore, Price_fore, bp_rep, EV_params);
                s3_rep_monetary(run) = rr.monetary;
                if has_ex
                    rre = settle_schedule(bestPbat, bestP_ev_ch, bestP_ev_dis, ...
                        opts.expost.PV, opts.expost.Load, opts.expost.Price, bp_rep, EV_params);
                    s3_rep_ex_monetary(run) = rre.monetary;
                end
            end
            hist_len = length(history3);
            s3_all_histories(run, 1:hist_len) = history3(:)';
            if hist_len < maxiter && hist_len > 0
                s3_all_histories(run, hist_len+1:end) = history3(end);
            end
            s3_runs{run}.Pbat = bestPbat;
            s3_runs{run}.P_ev_ch = bestP_ev_ch;
            s3_runs{run}.P_ev_dis = bestP_ev_dis;
            s3_runs{run}.cost = bestCost;
            s3_runs{run}.convergence = history3;
        end
    end

    mrc.version = 'V2';
    mrc.s2_polish_deltas = s2_polish_deltas;  mrc.s3_polish_deltas = s3_polish_deltas;
    mrc.s2_polish_mean = mean(s2_polish_deltas); mrc.s3_polish_mean = mean(s3_polish_deltas);
    mrc.s2_polish_n_improved = sum(s2_polish_deltas > 1e-6);
    mrc.s3_polish_n_improved = sum(s3_polish_deltas > 1e-6);

    mrc.s2_mean = mean(s2_costs); mrc.s2_std = std(s2_costs);
    mrc.s2_median = median(s2_costs); mrc.s2_min = min(s2_costs); mrc.s2_max = max(s2_costs);
    mrc.s3_mean = mean(s3_costs); mrc.s3_std = std(s3_costs);
    mrc.s3_median = median(s3_costs); mrc.s3_min = min(s3_costs); mrc.s3_max = max(s3_costs);

    mrc.s2_all_costs = s2_costs;          mrc.s3_all_costs = s3_costs;
    mrc.s2_monetary = s2_monetary;        mrc.s3_monetary = s3_monetary;
    mrc.s2_peak = s2_peak;                mrc.s3_peak = s3_peak;
    mrc.s2_nfe = s2_nfe;                  mrc.s3_nfe = s3_nfe;
    mrc.s2_prepolish = s2_prepolish;      mrc.s3_prepolish = s3_prepolish;
    mrc.s2_ex_monetary = s2_ex_monetary;  mrc.s3_ex_monetary = s3_ex_monetary;
    mrc.s2_ex_J = s2_ex_J;                mrc.s3_ex_J = s3_ex_J;
    mrc.s2_ex_peak = s2_ex_peak;          mrc.s3_ex_peak = s3_ex_peak;
    mrc.s3_v2g = s3_v2g;                  mrc.s3_soc_viol = s3_soc_viol;
    mrc.s3_dc = s3_dc; mrc.s3_energy = s3_energy; mrc.s3_deg = s3_deg;
    mrc.s3_rep_monetary = s3_rep_monetary; mrc.s3_rep_ex_monetary = s3_rep_ex_monetary;
    mrc.s2_Pbat = s2_Pbat;                mrc.s3_x = s3_x;
    mrc.s3_ev_ch_energy = s3_ev_ch_energy;
    mrc.s3_ev_dis_energy = s3_ev_dis_energy;
    mrc.s3_ev_final_soc = s3_ev_final_soc;
    mrc.s3_ev_ch_mean = mean(s3_ev_ch_energy); mrc.s3_ev_ch_std = std(s3_ev_ch_energy);
    mrc.s3_ev_dis_mean = mean(s3_ev_dis_energy); mrc.s3_ev_dis_std = std(s3_ev_dis_energy);
    mrc.s3_ev_final_soc_mean = mean(s3_ev_final_soc); mrc.s3_ev_final_soc_std = std(s3_ev_final_soc);
    mrc.s3_v2g_mean = mean(s3_v2g); mrc.s3_v2g_std = std(s3_v2g);
    mrc.s3_peak_mean = mean(s3_peak); mrc.s3_peak_std = std(s3_peak);
    mrc.s3_all_histories = s3_all_histories;

    mrc.p_s3_vs_s2 = NaN;
    if opts.run_s2 && opts.run_s3
        try
            mrc.p_s3_vs_s2 = signrank(s3_costs, s2_costs);
        catch
            [~, mrc.p_s3_vs_s2] = ttest(s3_costs, s2_costs);
        end
    end

    if opts.run_s3
        [~, repr_idx] = min(abs(s3_costs - mrc.s3_median));
        mrc.s3_repr_idx = repr_idx;
        mrc.s3_repr_Pbat = s3_runs{repr_idx}.Pbat;
        mrc.s3_repr_P_ev_ch = s3_runs{repr_idx}.P_ev_ch;
        mrc.s3_repr_P_ev_dis = s3_runs{repr_idx}.P_ev_dis;
        mrc.s3_repr_convergence = s3_runs{repr_idx}.convergence;
        [mrc.s3_repr_cost, mrc.s3_repr_hist] = total_cost_withGrid_and_soc_repair_EV(...
            mrc.s3_repr_Pbat, mrc.s3_repr_P_ev_ch, mrc.s3_repr_P_ev_dis, ...
            PV_fore, Load_fore, Price_fore, SellPrice, H, battery_params.SoC0, ...
            battery_params.SoC_min, battery_params.SoC_max, battery_params.Ecap, ...
            battery_params.Pmax, battery_params.eta_ch, battery_params.eta_dis, ...
            dt, EV_params, battery_params);
    end
end

function mrc_de = multirun_de_compare(PV_fore, Load_fore, Price_fore, BuyPrice, SellPrice, ...
    battery_params, EV_params, EV_params_base, EV_ch_warm, EV_dis_warm, EV_ch_uncontrolled, EV_dis_uncontrolled, ...
    H, pop_size, maxgen, F, CR, n_runs, seed_base, shared_init, opts)
% Paired multi-run DE, same protocol and V2 additions as multirun_pso_compare.
    if nargin < 20, shared_init = []; end
    if nargin < 21, opts = struct(); end
    opts = merge_opts(opts, struct('algo', struct(), 'run_s2', true, 'run_s3', true, 'expost', []));
    dt = battery_params.dt;
    has_ex = ~isempty(opts.expost);

    nanv = nan(n_runs,1);
    s2_costs = nanv; s2_monetary = nanv; s2_polish_deltas = nanv; s2_nfe = nanv; s2_prepolish = nanv;
    s2_ex_monetary = nanv;
    s3_costs = nanv; s3_monetary = nanv; s3_peak = nanv; s3_polish_deltas = nanv;
    s3_nfe = nanv; s3_prepolish = nanv; s3_v2g = nanv; s3_ex_monetary = nanv; s3_ex_J = nanv;
    s3_x = nan(3*H, n_runs);
    s3_all_histories = zeros(n_runs, maxgen);
    s3_runs = cell(n_runs,1);

    lb_bess = -battery_params.Pmax * ones(H, 1);
    ub_bess =  battery_params.Pmax * ones(H, 1);
    objfun_bess_only = @(Pbat) total_cost_withGrid_and_soc_repair_EV(Pbat, ...
        EV_ch_uncontrolled, EV_dis_uncontrolled, ...
        PV_fore, Load_fore, Price_fore, SellPrice, H, battery_params.SoC0, ...
        battery_params.SoC_min, battery_params.SoC_max, battery_params.Ecap, ...
        battery_params.Pmax, battery_params.eta_ch, battery_params.eta_dis, ...
        dt, EV_params_base, battery_params);

    for run = 1:n_runs
        seed = seed_base + run;
        if ~isempty(shared_init)
            Pop0_bess = shared_init{run}.bess;
            Pop0_bessev = shared_init{run}.bessev;
        else
            Pop0_bess = []; Pop0_bessev = [];
        end
        if opts.run_s2
            rng(seed);
            [bestPbat_s2, s2_cost_run, ~, s2_polish_run, inf2] = custom_de(objfun_bess_only, H, lb_bess, ub_bess, ...
                pop_size, maxgen, F, CR, [], Pop0_bess, true, opts.algo);
            s2_costs(run) = s2_cost_run;
            s2_polish_deltas(run) = s2_polish_run;
            s2_nfe(run) = inf2.nfe_total; s2_prepolish(run) = inf2.f_prepolish;
            r2 = settle_schedule(bestPbat_s2, EV_ch_uncontrolled, EV_dis_uncontrolled, ...
                PV_fore, Load_fore, Price_fore, battery_params, EV_params_base);
            s2_monetary(run) = r2.monetary;
            if has_ex
                e2 = settle_schedule(bestPbat_s2, EV_ch_uncontrolled, EV_dis_uncontrolled, ...
                    opts.expost.PV, opts.expost.Load, opts.expost.Price, battery_params, EV_params_base);
                s2_ex_monetary(run) = e2.monetary;
            end
        end
        if opts.run_s3
            [bestPbat, bestP_ev_ch, bestP_ev_dis, bestCost, history3, s3_polish_run, inf3] = de_optimization(...
                PV_fore, Load_fore, Price_fore, battery_params, EV_params, ...
                EV_ch_warm, EV_dis_warm, pop_size, maxgen, F, CR, seed, Pop0_bessev, opts.algo);
            s3_costs(run) = bestCost;
            s3_polish_deltas(run) = s3_polish_run;
            s3_nfe(run) = inf3.nfe_total; s3_prepolish(run) = inf3.f_prepolish;
            s3_x(:, run) = [bestPbat(:); bestP_ev_ch(:); bestP_ev_dis(:)];
            r3 = settle_schedule(bestPbat, bestP_ev_ch, bestP_ev_dis, PV_fore, Load_fore, Price_fore, battery_params, EV_params);
            s3_monetary(run) = r3.monetary; s3_peak(run) = r3.peak; s3_v2g(run) = r3.v2g;
            if has_ex
                e3 = settle_schedule(bestPbat, bestP_ev_ch, bestP_ev_dis, ...
                    opts.expost.PV, opts.expost.Load, opts.expost.Price, battery_params, EV_params);
                s3_ex_monetary(run) = e3.monetary; s3_ex_J(run) = e3.J;
            end
            hist_len = length(history3);
            s3_all_histories(run, 1:hist_len) = history3(:)';
            if hist_len < maxgen && hist_len > 0
                s3_all_histories(run, hist_len+1:end) = history3(end);
            end
            s3_runs{run} = struct('Pbat', bestPbat, 'P_ev_ch', bestP_ev_ch, ...
                'P_ev_dis', bestP_ev_dis, 'cost', bestCost, 'convergence', history3);
        end
    end

    mrc_de.version = 'V2';
    mrc_de.s2_polish_deltas = s2_polish_deltas;  mrc_de.s3_polish_deltas = s3_polish_deltas;
    mrc_de.s2_polish_mean = mean(s2_polish_deltas); mrc_de.s3_polish_mean = mean(s3_polish_deltas);
    mrc_de.s2_polish_n_improved = sum(s2_polish_deltas > 1e-6);
    mrc_de.s3_polish_n_improved = sum(s3_polish_deltas > 1e-6);
    mrc_de.s2_mean = mean(s2_costs); mrc_de.s2_std = std(s2_costs);
    mrc_de.s2_median = median(s2_costs); mrc_de.s2_min = min(s2_costs); mrc_de.s2_max = max(s2_costs);
    mrc_de.s3_mean = mean(s3_costs); mrc_de.s3_std = std(s3_costs);
    mrc_de.s3_median = median(s3_costs); mrc_de.s3_min = min(s3_costs); mrc_de.s3_max = max(s3_costs);
    mrc_de.s2_all_costs = s2_costs;     mrc_de.s3_all_costs = s3_costs;
    mrc_de.s2_monetary = s2_monetary;   mrc_de.s3_monetary = s3_monetary;
    mrc_de.s2_nfe = s2_nfe;             mrc_de.s3_nfe = s3_nfe;
    mrc_de.s2_prepolish = s2_prepolish; mrc_de.s3_prepolish = s3_prepolish;
    mrc_de.s2_ex_monetary = s2_ex_monetary; mrc_de.s3_ex_monetary = s3_ex_monetary;
    mrc_de.s3_ex_J = s3_ex_J;
    mrc_de.s3_peak = s3_peak; mrc_de.s3_v2g = s3_v2g; mrc_de.s3_x = s3_x;
    mrc_de.s3_all_histories = s3_all_histories;

    if opts.run_s3
        [~, repr_idx] = min(abs(s3_costs - mrc_de.s3_median));
        mrc_de.s3_repr_Pbat = s3_runs{repr_idx}.Pbat;
        mrc_de.s3_repr_P_ev_ch = s3_runs{repr_idx}.P_ev_ch;
        mrc_de.s3_repr_P_ev_dis = s3_runs{repr_idx}.P_ev_dis;
        mrc_de.s3_repr_convergence = s3_runs{repr_idx}.convergence;
        [mrc_de.s3_repr_cost, mrc_de.s3_repr_hist] = total_cost_withGrid_and_soc_repair_EV(...
            mrc_de.s3_repr_Pbat, mrc_de.s3_repr_P_ev_ch, mrc_de.s3_repr_P_ev_dis, ...
            PV_fore, Load_fore, Price_fore, SellPrice, H, battery_params.SoC0, ...
            battery_params.SoC_min, battery_params.SoC_max, battery_params.Ecap, ...
            battery_params.Pmax, battery_params.eta_ch, battery_params.eta_dis, ...
            dt, EV_params, battery_params);
    end
end

function m = strip_mrc(m)
% Drop bulky fields before storing per-day results.
    drop = {'s3_all_histories','s3_repr_hist','s3_repr_convergence'};
    for k = 1:numel(drop)
        if isfield(m, drop{k}), m = rmfield(m, drop{k}); end
    end
end

function dayres = evaluate_one_multiday_dispatch(t0_day, D, M, cfg)
% V2: one test day = forecasts + every dispatch experiment.
%   PSO and DE (equal evaluation budget), standard DE, no-V2G ablation
%   (S3a), repair-off ablation, oracle dispatch, seasonal-persistence-driven
%   dispatch, ex-post settlement on actuals, and the demand-charge sweep.
    H = D.H;
    bp = cfg.battery_params;
    dt = bp.dt;
    tag = datestr(D.ts(t0_day), 'yyyy-mm-dd');

    EV_params = cfg.EV_params;
    EV_params.horizon_start_hour = D.hod(t0_day);
    EV_params_base = EV_params;
    EV_params_base.v2g_required_energy = 0.0;
    EV_params_base.v2g_requirement_weight = 0.0;
    EV_params_base.v2g_overdelivery_weight = 0.0;
    EV_params_base.v2g_allowed_hours = [];
    EV_params_base.no_charge_hours = [];
    % S3a (no-V2G ablation): identical to S3 except discharge is disabled
    % and the V2G service term removed; the no-charge window is kept so
    % that S3 - S3a isolates V2G discharge.
    EV_params_noV2G = EV_params;
    EV_params_noV2G.P_ev_dis_max = 0;
    EV_params_noV2G.v2g_required_energy = 0.0;
    EV_params_noV2G.v2g_requirement_weight = 0.0;
    EV_params_noV2G.v2g_overdelivery_weight = 0.0;

    % ---------- Forecasts ----------
    fc = forecast_one_origin(t0_day, D, M, tag, true);
    act = fc.actual;
    dayres.date = dateshift(D.ts(t0_day), 'start', 'day');
    dayres.t0 = t0_day;
    dayres.fc = struct('PV', fc.PV, 'Load', fc.Load, 'Price', fc.Price, 'Price_raw', fc.Price_raw);
    dayres.actual = act;
    dayres.screen = [fc.soft_load, fc.soft_price, fc.n_clip_load, fc.n_clip_price, fc.ffnn.n_clip, fc.lstm.n_clip];
    mods = {'fcm', 'ffnn', 'lstm', 'b1', 'b2', 'ridge'};
    srcs = {fc, fc.ffnn, fc.lstm, fc.b1, fc.b2, fc.ridge};
    vars = {'PV', 'Load', 'Price'};
    for i = 1:numel(mods)
        for j = 1:numel(vars)
            dayres.err.(mods{i}).(vars{j}) = err_stats(act.(vars{j}), srcs{i}.(vars{j}));
        end
    end
    dayres.err.fcm_raw.Price = err_stats(act.Price, fc.Price_raw);
    dayres.err.ffnn_raw.Price = err_stats(act.Price, fc.ffnn.Price_raw);
    dayres.err.lstm_raw.Price = err_stats(act.Price, fc.lstm.Price_raw);
    % backward-compatible scalar fields
    dayres.pv_mae = dayres.err.fcm.PV.mae; dayres.load_mae = dayres.err.fcm.Load.mae; dayres.price_mae = dayres.err.fcm.Price.mae;
    dayres.ffnn_pv_mae = dayres.err.ffnn.PV.mae; dayres.ffnn_load_mae = dayres.err.ffnn.Load.mae; dayres.ffnn_price_mae = dayres.err.ffnn.Price.mae;
    dayres.lstm_pv_mae = dayres.err.lstm.PV.mae; dayres.lstm_load_mae = dayres.err.lstm.Load.mae; dayres.lstm_price_mae = dayres.err.lstm.Price.mae;

    % ---------- Uncontrolled EV baseline and shared initial populations ----------
    [EV_ch_unc, EV_dis_unc] = uncontrolled_ev_charging_schedule(EV_params_base, H, dt, D.ts(t0_day));
    shared_init_day = generate_shared_init_populations(H, bp, EV_params, ...
        EV_ch_unc, EV_dis_unc, cfg.swarm_size, cfg.n_runs, cfg.seed_base, cfg.warm_start_frac);
    zeroP = zeros(H,1);
    runP = @(Pv, Ld, Pr, bpx, evp, s2, nr, ex) multirun_pso_compare(Pv, Ld, Pr, Pr, 0.85*Pr, ...
        bpx, evp, EV_params_base, EV_ch_unc, EV_dis_unc, EV_ch_unc, EV_dis_unc, H, cfg.swarm_size, cfg.maxiter, ...
        cfg.w_inertia, cfg.c1, cfg.c2, cfg.vel_clamp_factor, nr, cfg.seed_base, shared_init_day, ...
        struct('algo', cfg.pso_algo, 'run_s2', s2, 'run_s3', true, 'expost', ex));

    % ---------- S1 (deterministic) ----------
    dayres.s1 = settle_schedule(zeroP, EV_ch_unc, EV_dis_unc, fc.PV, fc.Load, fc.Price, bp, EV_params_base);
    dayres.s1_ex = settle_schedule(zeroP, EV_ch_unc, EV_dis_unc, act.PV, act.Load, act.Price, bp, EV_params_base);
    dayres.s1 = rmfield(dayres.s1, 'hist'); dayres.s1_ex = rmfield(dayres.s1_ex, 'hist');
    dayres.s1_cost = dayres.s1.J;

    % ---------- Headline PSO (S2 + S3) ----------
    mrc = runP(fc.PV, fc.Load, fc.Price, bp, EV_params, true, cfg.n_runs, act);
    dayres.pso = strip_mrc(mrc);
    dayres.s2_mean = mrc.s2_mean; dayres.s2_std = mrc.s2_std;
    dayres.s3_mean = mrc.s3_mean; dayres.s3_std = mrc.s3_std;
    dayres.p_s3_vs_s2 = mrc.p_s3_vs_s2;
    dayres.s3_savings_pct = 100 * (dayres.s1.J - mrc.s3_mean) / max(abs(dayres.s1.J), eps);
    dayres.ev_ch_mean = mrc.s3_ev_ch_mean; dayres.ev_dis_mean = mrc.s3_ev_dis_mean;
    dayres.ev_final_soc_mean = mrc.s3_ev_final_soc_mean;
    dayres.v2g_mean = mrc.s3_v2g_mean;
    dayres.baseline_peak = dayres.s1.peak;
    dayres.proposed_peak_mean = mrc.s3_peak_mean;
    dayres.peak_reduction_pct = 100 * (dayres.s1.peak - mrc.s3_peak_mean) / max(dayres.s1.peak, eps);
    fprintf('  [%s] S1 $%.2f | S2 $%.2f | S3 PSO $%.2f +/- %.2f (monetary $%.2f, ex-post $%.2f)\n', ...
        tag, dayres.s1.monetary, nanmean_(mrc.s2_monetary), mrc.s3_mean, mrc.s3_std, ...
        nanmean_(mrc.s3_monetary), nanmean_(mrc.s3_ex_monetary));

    % ---------- DE (dithered, V1 variant) under the same budget ----------
    if cfg.include_de
        mde = multirun_de_compare(fc.PV, fc.Load, fc.Price, fc.Price, 0.85*fc.Price, ...
            bp, EV_params, EV_params_base, EV_ch_unc, EV_dis_unc, EV_ch_unc, EV_dis_unc, H, cfg.swarm_size, cfg.maxiter, ...
            cfg.de_F, cfg.de_CR, cfg.n_runs, cfg.seed_base, shared_init_day, ...
            struct('algo', cfg.de_algo, 'run_s2', true, 'run_s3', true, 'expost', act));
        dayres.de = strip_mrc(mde);
        dayres.de_s3_mean = mde.s3_mean; dayres.de_s3_std = mde.s3_std;
        dayres.de_s3_savings_pct = 100 * (dayres.s1.J - mde.s3_mean) / max(abs(dayres.s1.J), eps);
    end

    % ---------- Standard DE (fixed F, synchronous), S3 only ----------
    if cfg.run_de_standard
        mds = multirun_de_compare(fc.PV, fc.Load, fc.Price, fc.Price, 0.85*fc.Price, ...
            bp, EV_params, EV_params_base, EV_ch_unc, EV_dis_unc, EV_ch_unc, EV_dis_unc, H, cfg.swarm_size, cfg.maxiter, ...
            cfg.de_std_F, cfg.de_CR, cfg.n_runs, cfg.seed_base, shared_init_day, ...
            struct('algo', cfg.de_std_algo, 'run_s2', false, 'run_s3', true, 'expost', act));
        dayres.de_std = strip_mrc(mds);
    end

    % ---------- Ablation: no V2G (S3a) ----------
    if cfg.run_s3a
        dayres.s3a = strip_mrc(runP(fc.PV, fc.Load, fc.Price, bp, EV_params_noV2G, false, cfg.n_runs, act));
    end

    % ---------- Ablation: repair off (penalty-only constraint handling) ----------
    if cfg.run_repair_off
        bp_pen = bp; bp_pen.repair_mode = 'penalty';
        dayres.repair_off = strip_mrc(runP(fc.PV, fc.Load, fc.Price, bp_pen, EV_params, false, cfg.n_runs, act));
    end

    % ---------- Oracle (perfect-forecast) dispatch ----------
    if cfg.run_oracle
        dayres.oracle = strip_mrc(runP(act.PV, act.Load, act.Price, bp, EV_params, true, cfg.n_runs, act));
    end

    % ---------- Seasonal-persistence-driven dispatch ----------
    if cfg.run_persistence
        b2 = fc.b2;
        dayres.s1_b2 = settle_schedule(zeroP, EV_ch_unc, EV_dis_unc, b2.PV, b2.Load, b2.Price, bp, EV_params_base);
        dayres.s1_b2 = rmfield(dayres.s1_b2, 'hist');
        dayres.persist = strip_mrc(runP(b2.PV, b2.Load, b2.Price, bp, EV_params, true, cfg.n_runs, act));
    end

    % ---------- Ridge (B5)-driven dispatch ----------
    if cfg.run_ridge_dispatch && ~any(isnan(fc.ridge.PV))
        rg = fc.ridge;
        dayres.ridge_disp = strip_mrc(runP(rg.PV, rg.Load, rg.Price, bp, EV_params, true, cfg.n_runs, act));
    end

    % ---------- Demand-charge sweep (PSO, S2 + S3, ex ante and ex post) ----------
    dayres.sweep = [];
    if cfg.run_rho_sweep
        for k = 1:numel(cfg.rho_sweep)
            bpr = bp; bpr.demand_charge_rate = cfg.rho_sweep(k);
            sw.rho = cfg.rho_sweep(k);
            a1 = settle_schedule(zeroP, EV_ch_unc, EV_dis_unc, fc.PV, fc.Load, fc.Price, bpr, EV_params_base);
            e1 = settle_schedule(zeroP, EV_ch_unc, EV_dis_unc, act.PV, act.Load, act.Price, bpr, EV_params_base);
            sw.s1_monetary = a1.monetary; sw.s1_ex_monetary = e1.monetary; sw.s1_J = a1.J;
            mr = runP(fc.PV, fc.Load, fc.Price, bpr, EV_params, true, cfg.sweep_n_runs, act);
            sw.s2_monetary = mr.s2_monetary; sw.s3_monetary = mr.s3_monetary;
            sw.s2_ex_monetary = mr.s2_ex_monetary; sw.s3_ex_monetary = mr.s3_ex_monetary;
            sw.s2_J = mr.s2_all_costs; sw.s3_J = mr.s3_all_costs;
            sw.s3_peak = mr.s3_peak; sw.s1_peak = a1.peak;
            if isempty(dayres.sweep), dayres.sweep = sw; else, dayres.sweep(k) = sw; end
        end
    end
end

function m = nanmean_(x)
    x = x(~isnan(x));
    if isempty(x), m = NaN; else, m = mean(x); end
end

function model = train_lstm_regressor(Xtr,Ytr,Xva,Yva,opts,model_name)
% Sequence-to-vector LSTM benchmark. V2 (D4/D6):
%   opts.exec_env     'cpu' (default) for bit-reproducible training
%   opts.fixed_epochs 0 = train with chronological validation and record the
%                     best-validation epoch; >0 = refit for exactly that many
%                     epochs with no validation (used on train+val).
% Targets are standardised per horizon with the statistics of Ytr.
    rng(opts.seed,'twister');
    exec_env = getfield_default(opts, 'exec_env', 'cpu');
    fixed_epochs = getfield_default(opts, 'fixed_epochs', 0);
    Ytr = double(Ytr);
    y_mu = mean(Ytr,1);
    y_sd = std(Ytr,0,1);
    y_sd(y_sd < 1e-8) = 1;
    Ytr_n = (Ytr-y_mu)./y_sd;

    nFeatures=size(Xtr{1},1); nOut=size(Ytr,2);
    layers=[sequenceInputLayer(nFeatures,'Normalization','none','Name','input')
        lstmLayer(opts.num_hidden,'OutputMode','last','Name','lstm')
        dropoutLayer(0.10,'Name','dropout')
        fullyConnectedLayer(opts.fc_hidden,'Name','fc1')
        reluLayer('Name','relu')
        fullyConnectedLayer(nOut,'Name','output')
        regressionLayer('Name','regression')];
    iters_per_epoch = max(1, floor(numel(Xtr)/opts.batch_size));
    fprintf('  Training LSTM %-10s: %d sequences, %d channels, %d outputs, env=%s, fixed_epochs=%d\n', ...
        model_name, numel(Xtr), nFeatures, nOut, exec_env, fixed_epochs);
    if fixed_epochs > 0
        trainOpts=trainingOptions('adam', ...
            'MaxEpochs',fixed_epochs,'MiniBatchSize',opts.batch_size, ...
            'InitialLearnRate',opts.learn_rate,'L2Regularization',opts.l2, ...
            'GradientThreshold',1,'Shuffle','never', ...
            'LearnRateSchedule','piecewise','LearnRateDropPeriod',30, ...
            'LearnRateDropFactor',0.5, ...
            'Verbose',opts.verbose,'Plots','none', ...
            'ExecutionEnvironment',exec_env);
        model.net = trainNetwork(Xtr,Ytr_n,layers,trainOpts);
        model.best_epoch = fixed_epochs;
    else
        Yva_n = (double(Yva)-y_mu)./y_sd;
        trainOpts=trainingOptions('adam', ...
            'MaxEpochs',opts.epochs,'MiniBatchSize',opts.batch_size, ...
            'InitialLearnRate',opts.learn_rate,'L2Regularization',opts.l2, ...
            'GradientThreshold',1,'Shuffle','never', ...
            'ValidationData',{Xva,Yva_n},'ValidationFrequency',iters_per_epoch, ...
            'ValidationPatience',opts.patience, ...
            'LearnRateSchedule','piecewise','LearnRateDropPeriod',30, ...
            'LearnRateDropFactor',0.5, ...
            'Verbose',opts.verbose,'Plots','none', ...
            'ExecutionEnvironment',exec_env);
        [model.net, info] = trainNetwork(Xtr,Ytr_n,layers,trainOpts);
        vl = info.ValidationLoss(:);
        it = find(~isnan(vl));
        [~, kbest] = min(vl(it));
        model.best_epoch = max(1, round(it(kbest) / iters_per_epoch));
        fprintf('  LSTM %-10s best validation epoch = %d\n', model_name, model.best_epoch);
    end
    model.y_mu=y_mu;
    model.y_sd=y_sd;
end

function model = train_custom_ffnn_regressor(Xtr, Ytr, Xva, Yva, hidden_sizes, opts, model_name)
% Custom feed-forward network (no toolbox). V2 (D6): records the
% best-validation epoch, and opts.fixed_epochs > 0 refits for exactly that
% many epochs without early stopping (used on train+val). With
% fixed_epochs = 0 the training is identical to V1.
    if nargin < 7 || isempty(model_name), model_name = 'FFNN'; end
    if ~isfield(opts,'epochs'), opts.epochs = 250; end
    if ~isfield(opts,'batch_size'), opts.batch_size = 256; end
    if ~isfield(opts,'learn_rate'), opts.learn_rate = 1e-3; end
    if ~isfield(opts,'l2'), opts.l2 = 1e-5; end
    if ~isfield(opts,'patience'), opts.patience = 30; end
    if ~isfield(opts,'seed'), opts.seed = 2027; end
    if ~isfield(opts,'verbose'), opts.verbose = true; end
    if ~isfield(opts,'fixed_epochs'), opts.fixed_epochs = 0; end

    Xtr = double(Xtr); Ytr = double(Ytr);
    Xva = double(Xva); Yva = double(Yva);
    y_mu = mean(Ytr,1);
    y_sd = std(Ytr,0,1) + 1e-12;
    Ytr_n = (Ytr - y_mu) ./ y_sd;
    Yva_n = (Yva - y_mu) ./ y_sd;

    rng(opts.seed);
    layer_sizes = [size(Xtr,2), hidden_sizes(:).', size(Ytr,2)];
    nLayers = numel(layer_sizes) - 1;
    W = cell(nLayers,1); b = cell(nLayers,1);
    mW = cell(nLayers,1); vW = cell(nLayers,1);
    mb = cell(nLayers,1); vb = cell(nLayers,1);
    for l = 1:nLayers
        fan_in = layer_sizes(l);
        fan_out = layer_sizes(l+1);
        if l < nLayers
            scale = sqrt(2 / fan_in);
        else
            scale = sqrt(1 / fan_in);
        end
        W{l} = scale * randn(fan_in, fan_out);
        b{l} = zeros(1, fan_out);
        mW{l} = zeros(size(W{l})); vW{l} = zeros(size(W{l}));
        mb{l} = zeros(size(b{l})); vb{l} = zeros(size(b{l}));
    end

    beta1 = 0.9; beta2 = 0.999; adam_eps = 1e-8;
    n = size(Xtr,1);
    batch_size = min(opts.batch_size, n);
    iter = 0;
    best_val = inf; best_epoch = 0;
    bestW = W; bestb = b;
    bad_epochs = 0;
    fixed = opts.fixed_epochs > 0;
    if fixed, n_epochs = opts.fixed_epochs; else, n_epochs = opts.epochs; end

    for epoch = 1:n_epochs
        ord = randperm(n);
        for startIdx = 1:batch_size:n
            iter = iter + 1;
            idx = ord(startIdx:min(startIdx+batch_size-1,n));
            Xb = Xtr(idx,:);
            Yb = Ytr_n(idx,:);
            m = size(Xb,1);
            A = cell(nLayers+1,1); Z = cell(nLayers,1);
            A{1} = Xb;
            for l = 1:nLayers
                Z{l} = A{l} * W{l} + b{l};
                if l < nLayers
                    A{l+1} = max(0, Z{l});
                else
                    A{l+1} = Z{l};
                end
            end
            dZ = (2/m) * (A{end} - Yb);
            dW = cell(nLayers,1); db = cell(nLayers,1);
            for l = nLayers:-1:1
                dW{l} = A{l}' * dZ + opts.l2 * W{l};
                db{l} = sum(dZ,1);
                if l > 1
                    dAprev = dZ * W{l}';
                    dZ = dAprev .* (Z{l-1} > 0);
                end
            end
            for l = 1:nLayers
                mW{l} = beta1*mW{l} + (1-beta1)*dW{l};
                vW{l} = beta2*vW{l} + (1-beta2)*(dW{l}.^2);
                mb{l} = beta1*mb{l} + (1-beta1)*db{l};
                vb{l} = beta2*vb{l} + (1-beta2)*(db{l}.^2);
                mW_hat = mW{l} / (1 - beta1^iter);
                vW_hat = vW{l} / (1 - beta2^iter);
                mb_hat = mb{l} / (1 - beta1^iter);
                vb_hat = vb{l} / (1 - beta2^iter);
                W{l} = W{l} - opts.learn_rate * mW_hat ./ (sqrt(vW_hat) + adam_eps);
                b{l} = b{l} - opts.learn_rate * mb_hat ./ (sqrt(vb_hat) + adam_eps);
            end
        end

        if fixed
            continue;
        end
        Yva_hat_n = ffnn_forward_raw(Xva, W, b);
        val_err = Yva_hat_n - Yva_n;
        val_mse = mean(val_err(:).^2);
        if val_mse < best_val - 1e-7
            best_val = val_mse; best_epoch = epoch;
            bestW = W; bestb = b;
            bad_epochs = 0;
        else
            bad_epochs = bad_epochs + 1;
        end
        if opts.verbose && (epoch == 1 || mod(epoch,25) == 0 || bad_epochs == opts.patience)
            fprintf('  FFNN %-6s epoch %3d/%3d, val MSE = %.6f, best = %.6f\n', ...
                model_name, epoch, opts.epochs, val_mse, best_val);
        end
        if bad_epochs >= opts.patience
            if opts.verbose
                fprintf('  FFNN %-6s early stopping at epoch %d (best val MSE %.6f at epoch %d)\n', ...
                    model_name, epoch, best_val, best_epoch);
            end
            break;
        end
    end
    if fixed
        bestW = W; bestb = b; best_epoch = opts.fixed_epochs; best_val = NaN;
        if opts.verbose
            fprintf('  FFNN %-10s refit for %d epochs on %d samples\n', model_name, best_epoch, n);
        end
    end

    model = struct();
    model.W = bestW;
    model.b = bestb;
    model.y_mu = y_mu;
    model.y_sd = y_sd;
    model.hidden_sizes = hidden_sizes;
    model.best_val_mse = best_val;
    model.best_epoch = best_epoch;
    model.model_name = model_name;
end

function v = fmean(s, name)
% Mean of a per-run vector field, ignoring NaN; NaN if the field is absent.
    if isempty(s) || ~isstruct(s) || ~isfield(s, name)
        v = NaN;
    else
        v = nanmean_(s.(name));
    end
end

function v = safe_eval(f, r)
    try
        v = f(r);
        if isempty(v) || ~isscalar(v), v = NaN; end
    catch
        v = NaN;
    end
end

%% ============================================================
% V3: dimension-robust fuzzy TSK (HTSK) identification and B5 ridge.
% Identical to the functions in stageA_htsk_select.m.
% ============================================================
function [model_all, ridge_all] = train_multi_horizon_htsk(Xtr, Ytr, Xva, Yva, Xtv, Ytv, KSET, LAMBDAS, m, maxit, tol)
    H = size(Ytr, 2);
    model_all = cell(H,1); ridge_all = cell(H,1);
    Ntr = size(Xtr,1); Nva = size(Xva,1); Ntv = size(Xtv,1);
    for h = 1:H
        ytr = Ytr(:,h); yva = Yva(:,h); ytv = Ytv(:,h);
        best = struct('mse', Inf);
        for K = KSET
            ant = fit_ante_htsk(Xtr, ytr, K, m, maxit, tol);
            Wtr = firing_htsk(Xtr, ant.center, ant.sigma);
            Wva = firing_htsk(Xva, ant.center, ant.sigma);
            [G, b] = tsk_normal_eq(Xtr, Wtr, ytr);
            for lam = LAMBDAS
                a = tsk_solve(G, b, lam, size(Xtr,2), size(Wtr,2));
                mse = mean((yva - tsk_out(Xva, Wva, a)).^2);
                if mse < best.mse, best = struct('mse', mse, 'K', K, 'lam', lam); end
            end
        end
        ant = fit_ante_htsk(Xtv, ytv, best.K, m, maxit, tol);
        Wtv = firing_htsk(Xtv, ant.center, ant.sigma);
        [G, b] = tsk_normal_eq(Xtv, Wtv, ytv);
        model_all{h} = struct('center', ant.center, 'sigma', ant.sigma, ...
            'a', tsk_solve(G, b, best.lam, size(Xtv,2), size(Wtv,2)), ...
            'k_requested', best.K, 'k', size(ant.center,2), 'n_merged', ant.n_merged, ...
            'lambda', best.lam, 'firing', 'htsk', 'val_mse', best.mse);
        % B5 ridge (K = 1)
        [G, b] = tsk_normal_eq(Xtr, ones(Ntr,1), ytr); bA = struct('mse', Inf);
        for lam = LAMBDAS
            a = tsk_solve(G, b, lam, size(Xtr,2), 1);
            mse = mean((yva - tsk_out(Xva, ones(Nva,1), a)).^2);
            if mse < bA.mse, bA = struct('mse', mse, 'lam', lam); end
        end
        [G, b] = tsk_normal_eq(Xtv, ones(Ntv,1), ytv);
        ridge_all{h} = struct('a', tsk_solve(G, b, bA.lam, size(Xtv,2), 1), 'lambda', bA.lam, 'val_mse', bA.mse);
    end
end

function ant = fit_ante_htsk(X, y, K, m, maxit, tol)
    rng(1000 + K);
    d = size(X,2);
    yn = (y - mean(y)) / (std(y) + 1e-12);
    [Caug, U] = fcm_basic([X, sqrt(d)*yn], K, m, maxit, tol);
    C = Caug(:,1:d);
    [C, U, nm] = merge_rules_htsk(X, C, U, m);
    [ant.center, ant.sigma] = gauss_mfs_htsk(X, C, U, m);
    ant.n_merged = nm;
end

function [C, U] = fcm_basic(X, K, m, maxit, tol)
    N = size(X,1);
    U = rand(N, K); U = U ./ sum(U, 2);
    for it = 1:maxit
        Um = U.^m;
        C = (Um' * X) ./ (sum(Um, 1)' + 1e-12);
        Dm = zeros(N, K);
        for k = 1:K, Dm(:,k) = sum((X - C(k,:)).^2, 2) + 1e-12; end
        Unew = 1 ./ (Dm.^(1/(m-1)) .* sum(Dm.^(-1/(m-1)), 2));
        if max(abs(Unew(:) - U(:))) < tol, U = Unew; break; end
        U = Unew;
    end
end

function [C, U, nm] = merge_rules_htsk(X, C, U, m)
    CENTER_TOL = 0.08; CORR_TOL = 0.995; nm = 0;
    while size(C,1) > 2
        [c, s] = gauss_mfs_htsk(X, C, U, m);
        W = firing_htsk(X, c, s);
        K = size(C,1); best = []; bd = Inf;
        for i = 1:K-1
            for j = i+1:K
                dij = norm(C(i,:) - C(j,:)) / sqrt(size(C,2));
                cc = corrcoef(W(:,i), W(:,j)); cij = cc(1,2);
                if dij <= CENTER_TOL && cij >= CORR_TOL && dij < bd, best = [i j]; bd = dij; end
            end
        end
        if isempty(best), break; end
        i = best(1); j = best(2);
        mi = sum(U(:,i).^m); mj = sum(U(:,j).^m);
        C(i,:) = (mi*C(i,:) + mj*C(j,:)) / (mi + mj + 1e-12);
        U(:,i) = U(:,i) + U(:,j); C(j,:) = []; U(:,j) = [];
        U = U ./ (sum(U,2) + 1e-12); nm = nm + 1;
    end
end

function [center, sigma] = gauss_mfs_htsk(X, C, U, m)
    K = size(C,1); d = size(X,2);
    center = C.'; sigma = zeros(d, K);
    for k = 1:K
        w = U(:,k).^m;
        sigma(:,k) = sqrt(sum(w .* (X - C(k,:)).^2, 1).' / (sum(w) + 1e-12));
    end
    sigma = max(sigma, 1e-3);
end

function W = firing_htsk(X, center, sigma)
% w_r = exp(-D_r/(2d)): geometric mean of the d Gaussian memberships,
% normalised over rules (log-sum-exp for numerical safety).
    d = size(X,2); K = size(center,2); LW = zeros(size(X,1), K);
    for k = 1:K
        LW(:,k) = -0.5 * sum(((X - center(:,k).') ./ (sigma(:,k).' + 1e-12)).^2, 2) / d;
    end
    LW = LW - max(LW, [], 2); W = exp(LW); W = W ./ sum(W, 2);
end

function [G, b] = tsk_normal_eq(X, Wn, y)
    N = size(X,1); X1 = [ones(N,1) X]; K = size(Wn,2); p = size(X1,2);
    Phi = zeros(N, K*p);
    for k = 1:K, Phi(:, (k-1)*p+1 : k*p) = Wn(:,k) .* X1; end
    G = Phi' * Phi; b = Phi' * y;
end

function a = tsk_solve(G, b, lam, d, K)
    p = d + 1; R = eye(K*p); R(1:p:end, 1:p:end) = 0;   % intercepts unpenalised
    theta = (G + lam*R) \ b;
    a = reshape(theta, [p, K]).';
end

function y = tsk_out(X, Wn, a)
    y = sum(Wn .* ([ones(size(X,1),1) X] * a.'), 2);
end

function y = ridge_predict(X, mdl)
    if isvector(X), X = X(:).'; end
    y = [ones(size(X,1),1) X] * mdl.a.';
end

function [FR, RH] = htsk_firing_report(sets, Xte, hours_te)
% Firing diagnostic and mean firing of every rule by target clock hour on the
% test windows. FR{v}(h,:) = [K, uniform%, crisp%, normalised entropy];
% RH{v}{h} = K x 24 matrix of mean normalised firing by target hour.
    FR = cell(1,3); RH = cell(1,3);
    for v = 1:3
        H = numel(sets{v}); FR{v} = nan(H,4); RH{v} = cell(H,1);
        for h = 1:H
            mh = sets{v}{h}; K = size(mh.center,2);
            W = firing_htsk(Xte, mh.center, mh.sigma); mx = max(W, [], 2);
            Hn = 0; if K > 1, Hn = mean(-sum(W .* log(W + 1e-300), 2) / log(K)); end
            FR{v}(h,:) = [K, 100*mean(mx < 1/K + 0.01), 100*mean(mx > 0.99), Hn];
            M = nan(K, 24);
            for hr = 0:23
                sel = hours_te(:,h) == hr;
                if any(sel), M(:, hr+1) = mean(W(sel,:), 1).'; end
            end
            RH{v}{h} = M;
        end
    end
end

