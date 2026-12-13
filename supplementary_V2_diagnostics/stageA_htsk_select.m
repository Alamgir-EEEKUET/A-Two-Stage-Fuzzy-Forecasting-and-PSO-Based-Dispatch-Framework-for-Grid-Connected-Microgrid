% stageA_htsk_select.m
% -------------------------------------------------------------------------
% Path B': Stage-A identification and validation-based selection of the
% dimension-robust fuzzy TSK forecaster (HTSK).
%
% Run in the MATLAB workspace left by fcm_tsk_pso_de_EV_V2G_multiday_FFNN_LSTM_V2.m
% (Stage A finished). TW is loaded from rerun_results_V2.mat if absent.
%
% HTSK (per variable x horizon, 72 models, direct multi-horizon):
%   antecedent  : output-augmented FCM on all 126 z-scored inputs (m = 2,
%                 output weight sqrt(d), seed 1000+K, tol 1e-5, 200 iterations),
%                 Gaussian MFs from the fuzzy partition (as in V2);
%   firing      : dimension-normalised product, w_r = exp(-D_r/(2d)), i.e. the
%                 geometric mean of the d memberships (computed with log-sum-exp);
%   merging     : V2 rule (RMS centre distance <= 0.08 AND firing corr >= 0.995),
%                 evaluated with the HTSK firing;
%   consequents : first-order, ridge-WLS on all 126 inputs, intercepts unpenalised;
%   selection   : K in {2,3,4,5}, lambda in 1e-8..1e5 by validation MSE
%                 (log domain for PV); refit on train+val with (K*, lambda*).
% A0 (ridge, K = 1) uses the same lambda grid and selection.
%
% PRE-REGISTERED SELECTION RULE (fixed before running):
%   For each variable, HTSK is accepted if its mean validation MSE over the
%   24 horizons is <= 1.01 x that of A0. HTSK goes forward to the dispatch
%   rerun only if it is accepted for all three variables; otherwise the gap
%   is reported in the paper.
%
% Test-window comparison (identical post-processing; no price enhancement):
%   HTSK vs A0, deployed V2 FCM-TSK, B2, FFNN, LSTM (un-enhanced price).
%
% Outputs:
%   stageA_htsk_validation.csv  mean validation MSE per variable, HTSK vs A0, decision
%   stageA_htsk_accuracy.csv    test MAE/RMSE/nMAE
%   stageA_htsk_dm.csv          pooled + per-horizon (Holm) DM, squared/absolute loss
%   stageA_htsk_structure.csv   K_req, K_eff, lambda, validation MSE per horizon
%   stageA_htsk_firing.csv      firing diagnostic per horizon (test windows)
%   stageA_htsk_rule_by_hour.csv mean normalised firing of each rule by target hour
%   stageA_htsk_models.mat      HTSK and A0 models (V2-compatible fields) + forecasts
% -------------------------------------------------------------------------

t_start = tic;
req = {'X_all_n','idx_train','idx_val','idx_test','idx_tv','Y_pv','Y_load','Y_price', ...
       'PV_CAPACITY','LOAD_PLAUSIBLE_MAX','PRICE_PLAUSIBLE_MAX','t_target'};
for i = 1:numel(req)
    if ~exist(req{i}, 'var')
        error('Missing workspace variable %s. Run in the V2 workspace after Stage A.', req{i});
    end
end
if ~exist('TW', 'var')
    S = load('rerun_results_V2.mat', 'R'); TW = S.R.TW; clear S;
end
if ~isequal(TW.t0(:), t_target(idx_test(:)))
    error('TW origins do not match t_target(idx_test).');
end

% ---------------- configuration ----------------
LAMBDAS = 10.^(-8:5);
KSET    = 2:5;
FCM_M = 2; FCM_MAXIT = 200; FCM_TOL = 1e-5;
ACCEPT_RATIO = 1.01;                       % pre-registered
H = size(Y_pv, 2);
vars = {'PV','Load','Price'};
Yall = {Y_pv, Y_load, Y_price};
caps = [PV_CAPACITY, LOAD_PLAUSIBLE_MAX, PRICE_PLAUSIBLE_MAX];

Xtr = X_all_n(idx_train,:); Xva = X_all_n(idx_val,:); Xtv = X_all_n(idx_tv,:); Xte = X_all_n(idx_test,:);
Ntr = numel(idx_train); Nva = numel(idx_val); Nte = numel(idx_test); Ntv = numel(idx_tv);
hours_te = mod(TW.hod0(:) + (0:H-1), 24);
night_te = hours_te >= 20 | hours_te <= 5;

for v = 1:3, F.htsk.(vars{v}) = nan(Nte, H); F.a0.(vars{v}) = nan(Nte, H); end
HTSK = struct(); A0 = struct();
valmse = struct('htsk', nan(3,H), 'a0', nan(3,H));
struct_rows = {}; firing_rows = {}; hour_rows = {};
bound_hits = zeros(3,2);                   % [htsk, a0] count of lambda at grid edge

fprintf('HTSK identification: %d train / %d val / %d test, lambda 1e-8..1e5, K 2..5\n', Ntr, Nva, Nte);
for v = 1:3
    Y = Yall{v}; isPV = (v == 1);
    for h = 1:H
        ytr = Y(idx_train,h); yva = Y(idx_val,h); ytv = Y(idx_tv,h);
        if isPV, ytr = log(ytr+0.05); yva = log(yva+0.05); ytv = log(ytv+0.05); end

        % ================= HTSK =================
        best = struct('mse', Inf);
        for K = KSET
            ant = fit_ante_htsk(Xtr, ytr, K, FCM_M, FCM_MAXIT, FCM_TOL);
            Wtr = firing_htsk(Xtr, ant.center, ant.sigma);
            Wva = firing_htsk(Xva, ant.center, ant.sigma);
            [G, b] = tsk_normal_eq(Xtr, Wtr, ytr);
            for lam = LAMBDAS
                a = tsk_solve(G, b, lam, size(Xtr,2), size(Wtr,2));
                mse = mean((yva - tsk_out(Xva, Wva, a)).^2);
                if mse < best.mse, best = struct('mse', mse, 'K', K, 'lam', lam); end
            end
        end
        ant = fit_ante_htsk(Xtv, ytv, best.K, FCM_M, FCM_MAXIT, FCM_TOL);
        Wtv = firing_htsk(Xtv, ant.center, ant.sigma);
        [G, b] = tsk_normal_eq(Xtv, Wtv, ytv);
        mdl = struct('center', ant.center, 'sigma', ant.sigma, ...
            'a', tsk_solve(G, b, best.lam, size(Xtv,2), size(Wtv,2)), ...
            'k_requested', best.K, 'k', size(ant.center,2), 'n_merged', ant.n_merged, ...
            'lambda', best.lam, 'firing', 'htsk', 'val_mse', best.mse);
        HTSK.(vars{v}){h} = mdl;
        valmse.htsk(v,h) = best.mse;
        Wte = firing_htsk(Xte, mdl.center, mdl.sigma);
        F.htsk.(vars{v})(:,h) = postproc(tsk_out(Xte, Wte, mdl.a), v, night_te(:,h), caps(v));
        fr = firing_stats(Wte, Xte, mdl.a);
        firing_rows(end+1,:) = {vars{v}, h, mdl.k, fr(1), fr(2), fr(3), fr(4)}; %#ok<SAGROW>
        for r = 1:mdl.k                        % mean firing of each rule by target clock hour
            for hr = 0:23
                sel = hours_te(:,h) == hr;
                hour_rows(end+1,:) = {vars{v}, h, r, hr, mean(Wte(sel,r))}; %#ok<SAGROW>
            end
        end
        bound_hits(v,1) = bound_hits(v,1) + any(best.lam == LAMBDAS([1 end]));

        % ================= A0: ridge =================
        [G, b] = tsk_normal_eq(Xtr, ones(Ntr,1), ytr); bA = struct('mse', Inf);
        for lam = LAMBDAS
            a = tsk_solve(G, b, lam, size(Xtr,2), 1);
            mse = mean((yva - tsk_out(Xva, ones(Nva,1), a)).^2);
            if mse < bA.mse, bA = struct('mse', mse, 'lam', lam); end
        end
        [G, b] = tsk_normal_eq(Xtv, ones(Ntv,1), ytv);
        a0 = tsk_solve(G, b, bA.lam, size(Xtv,2), 1);
        A0.(vars{v}){h} = struct('a', a0, 'lambda', bA.lam, 'val_mse', bA.mse);
        valmse.a0(v,h) = bA.mse;
        F.a0.(vars{v})(:,h) = postproc(tsk_out(Xte, ones(Nte,1), a0), v, night_te(:,h), caps(v));
        bound_hits(v,2) = bound_hits(v,2) + any(bA.lam == LAMBDAS([1 end]));

        struct_rows(end+1,:) = {vars{v}, h, best.K, mdl.k, mdl.n_merged, best.lam, best.mse, bA.lam, bA.mse}; %#ok<SAGROW>
    end
    fprintf('  %-5s done (%.0f s)\n', vars{v}, toc(t_start));
end

% ---------------- pre-registered selection ----------------
fprintf('\nValidation selection (mean validation MSE over 24 horizons; PV in log domain)\n');
val_rows = {}; accept_all = true;
for v = 1:3
    mh = mean(valmse.htsk(v,:)); ma = mean(valmse.a0(v,:)); ratio = mh/ma;
    ok = ratio <= ACCEPT_RATIO; accept_all = accept_all && ok;
    val_rows(end+1,:) = {vars{v}, mh, ma, ratio, double(ok)}; %#ok<SAGROW>
    fprintf('  %-5s HTSK %.6g | A0 %.6g | ratio %.4f -> %s\n', vars{v}, mh, ma, ratio, ternary(ok,'ACCEPT','REJECT'));
end
fprintf('  Decision: HTSK %s for the dispatch rerun.\n', ternary(accept_all, 'GOES FORWARD', 'does NOT pass for all variables (report the gap)'));
fprintf('  Lambda at grid edge (HTSK / A0): PV %d/%d, Load %d/%d, Price %d/%d of 24\n', bound_hits.');

% ---------------- benchmarks ----------------
for v = 1:3
    F.fcm_v2.(vars{v}) = TW.fcm_raw.(vars{v});
    F.b2.(vars{v}) = TW.b2.(vars{v}); F.ffnn.(vars{v}) = TW.ffnn.(vars{v}); F.lstm.(vars{v}) = TW.lstm.(vars{v});
end
F.ffnn.Price = TW.ffnn_raw_price; F.lstm.Price = TW.lstm_raw_price;
ACT = TW.actual;
allm = {'htsk','a0','fcm_v2','b2','ffnn','lstm'};

acc_rows = {};
fprintf('\nTest-window accuracy (1,312 windows x 24 h)\n');
for v = 1:3
    y = ACT.(vars{v});
    for i = 1:numel(allm)
        e = y - F.(allm{i}).(vars{v}); ok = ~isnan(e);
        mae = mean(abs(e(ok))); rmse = sqrt(mean(e(ok).^2)); nmae = 100*mae/mean(abs(y(ok)));
        acc_rows(end+1,:) = {vars{v}, allm{i}, mae, rmse, nmae}; %#ok<SAGROW>
        fprintf('  %-5s %-7s MAE %.4f  RMSE %.4f  nMAE %6.2f%%\n', vars{v}, allm{i}, mae, rmse, nmae);
    end
end

pairs = {'htsk','a0'; 'htsk','fcm_v2'; 'htsk','b2'; 'htsk','ffnn'; 'htsk','lstm'; 'a0','b2'};
dm_rows = {};
fprintf('\nPooled DM-HLN (HAC lag 23); negative = first model more accurate; [a/b] Holm horizons\n');
for v = 1:3
    y = ACT.(vars{v});
    for k = 1:size(pairs,1)
        eA = y - F.(pairs{k,1}).(vars{v}); eB = y - F.(pairs{k,2}).(vars{v});
        losses = {'sq','abs'}; out = cell(1,2);
        for L = 1:2
            if L == 1, dmat = eA.^2 - eB.^2; else, dmat = abs(eA) - abs(eB); end
            pooled = dm_hln(mean(dmat, 2), H);
            ph = nan(H,1); sh = nan(H,1);
            for h = 1:H, r = dm_hln(dmat(:,h), h); sh(h) = r(1); ph(h) = r(2); end
            pa = holm(ph); nA = sum(pa < 0.05 & sh < 0); nB = sum(pa < 0.05 & sh > 0);
            out{L} = [pooled, nA, nB];
            dm_rows(end+1,:) = {vars{v}, pairs{k,1}, pairs{k,2}, losses{L}, pooled(1), pooled(2), nA, nB, H-nA-nB}; %#ok<SAGROW>
        end
        fprintf('  %-5s %-6s vs %-6s  sq %+7.3f (p %.2g) [%2d/%2d]  abs %+7.3f (p %.2g) [%2d/%2d]\n', vars{v}, ...
            pairs{k,1}, pairs{k,2}, out{1}(1), out{1}(2), out{1}(3), out{1}(4), out{2}(1), out{2}(2), out{2}(3), out{2}(4));
    end
end

fprintf('\nHTSK firing on test windows (mean over horizons)\n');
for v = 1:3
    Fm = cell2mat(firing_rows(strcmp(firing_rows(:,1), vars{v}), 4:7));
    Ks = cell2mat(firing_rows(strcmp(firing_rows(:,1), vars{v}), 3));
    fprintf('  %-5s K_eff %s | uniform %4.1f%%  crisp %4.1f%%  entropy %.3f  mean|f-f_unif| %.4g\n', ...
        vars{v}, mat2str(Ks.'), mean(Fm(:,1)), mean(Fm(:,2)), mean(Fm(:,3)), mean(Fm(:,4)));
end

write_csv('stageA_htsk_validation.csv', {'Var','ValMSE_HTSK','ValMSE_A0','Ratio','Accepted'}, val_rows);
write_csv('stageA_htsk_accuracy.csv', {'Var','Model','MAE','RMSE','nMAE_pct'}, acc_rows);
write_csv('stageA_htsk_dm.csv', {'Var','ModelA','ModelB','Loss','Pooled_DM_HLN','Pooled_p', ...
    'Horizons_A_better_Holm','Horizons_B_better_Holm','Horizons_ns'}, dm_rows);
write_csv('stageA_htsk_structure.csv', {'Var','h','K_req','K_eff','n_merged','lambda','ValMSE', ...
    'A0_lambda','A0_ValMSE'}, struct_rows);
write_csv('stageA_htsk_firing.csv', {'Var','h','K','Uniform_pct','Crisp_pct','NormEntropy', ...
    'MeanAbsDev_vs_uniform'}, firing_rows);
write_csv('stageA_htsk_rule_by_hour.csv', {'Var','h','Rule','TargetHour','MeanFiring'}, hour_rows);
save('stageA_htsk_models.mat', 'HTSK', 'A0', 'F', 'LAMBDAS', 'KSET', 'valmse', 'accept_all', '-v7');
fprintf('\nSaved stageA_htsk_*.csv and stageA_htsk_models.mat (%.0f s total)\n', toc(t_start));

% =========================================================================
% local functions
% =========================================================================
function s = ternary(c, a, b)
    if c, s = a; else, s = b; end
end

function ant = fit_ante_htsk(X, y, K, m, maxit, tol)
% Output-augmented FCM (output weight sqrt(d)), V2 merging rule evaluated with
% HTSK firing, Gaussian MFs from the fuzzy partition.
    rng(1000 + K);
    d = size(X,2);
    yn = (y - mean(y)) / (std(y) + 1e-12);
    [Caug, U] = fcm_basic([X, sqrt(d)*yn], K, m, maxit, tol);
    C = Caug(:,1:d);
    [C, U, nm] = merge_rules_htsk(X, C, U, m);
    [ant.center, ant.sigma] = gauss_mfs(X, C, U, m);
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
        [c, s] = gauss_mfs(X, C, U, m);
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

function [center, sigma] = gauss_mfs(X, C, U, m)
    K = size(C,1); d = size(X,2);
    center = C.'; sigma = zeros(d, K);
    for k = 1:K
        w = U(:,k).^m;
        sigma(:,k) = sqrt(sum(w .* (X - C(k,:)).^2, 1).' / (sum(w) + 1e-12));
    end
    sigma = max(sigma, 1e-3);
end

function W = firing_htsk(X, center, sigma)
% w_r = exp(-D_r/(2d)) (geometric mean of d Gaussian memberships), normalised.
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

function f = postproc(z, v, night, cap)
    if v == 1
        f = min(max(exp(z) - 0.05, 0), cap); f(night) = 0;
    else
        f = min(max(z, 0), cap);
    end
end

function s = firing_stats(Wn, X, a)
% [uniform%, crisp%, normalised entropy, mean |f - f_uniform|]
    K = size(Wn,2); mx = max(Wn, [], 2);
    Yr = [ones(size(X,1),1) X] * a.';
    dev = mean(abs(sum(Wn .* Yr, 2) - mean(Yr, 2)));
    if K > 1, Hn = mean(-sum(Wn .* log(Wn + 1e-300), 2) / log(K)); else, Hn = 0; end
    s = [100*mean(mx < 1/K + 0.01), 100*mean(mx > 0.99), Hn, dev];
end

function out = dm_hln(dd, h)
    dd = dd(~isnan(dd)); T = numel(dd); m = mean(dd); u = dd - m;
    g0 = mean(u.^2); s = g0;
    for k = 1:(h-1)
        s = s + 2 * (1 - k/h) * sum(u(1+k:end) .* u(1:end-k)) / T;
    end
    if s <= 0, s = g0; end
    stat = sqrt((T + 1 - 2*h + h*(h-1)/T) / T) * m / sqrt(s / T);
    out = [stat, 2 * tcdf(-abs(stat), T - 1)];
end

function pa = holm(p)
    [ps, o] = sort(p(:)); n = numel(ps); adj = zeros(n,1); run = 0;
    for k = 1:n, run = max(run, min(1, (n-k+1)*ps(k))); adj(k) = run; end
    pa = zeros(n,1); pa(o) = adj;
end

function write_csv(fname, header, rows)
    fid = fopen(fname, 'w');
    fprintf(fid, '%s\n', strjoin(header, ','));
    for i = 1:size(rows,1)
        parts = cell(1, size(rows,2));
        for j = 1:size(rows,2)
            x = rows{i,j};
            if ischar(x), parts{j} = x; else, parts{j} = sprintf('%.10g', x); end
        end
        fprintf(fid, '%s\n', strjoin(parts, ','));
    end
    fclose(fid);
end
