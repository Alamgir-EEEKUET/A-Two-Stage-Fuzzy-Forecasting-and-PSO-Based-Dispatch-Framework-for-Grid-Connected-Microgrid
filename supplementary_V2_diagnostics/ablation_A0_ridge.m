% ablation_A0_ridge.m
% A0 ablation: replace each FCM-TSK model by ONE linear ridge model (K = 1) on the
% same 126 z-scored features, same targets, same lambda grid, same selection rule
% (validation MSE, log domain for PV), refit on train+val. Then compare with the
% deployed FCM-TSK models (*_final_all) on the 1,312 test windows.
%
% Both models get IDENTICAL minimal post-processing (PV: exp(.)-0.05 then [0, PV_CAPACITY];
% load/price: max(.,0)). Night masking, plausibility clipping and price enhancement are
% NOT applied, so the comparison isolates the fuzzy layer only.
%
% Run in the MATLAB workspace left by fcm_tsk_pso_de_EV_V2G_multiday_FFNN_LSTM_V2.m.
% Output: A0_ridge_vs_fcm.csv (per variable x horizon) and printed pooled DM tests.

req = {'X_all_n','idx_train','idx_val','idx_test','idx_tv','Y_pv','Y_load','Y_price', ...
       'pv_final_all','load_final_all','price_final_all','PV_CAPACITY'};
for i = 1:numel(req)
    if ~exist(req{i}, 'var'), error('Missing workspace variable %s. Run in the V2 workspace.', req{i}); end
end
LAMBDAS = 10.^(-6:-1);
names  = {'PV','Load','Price'};
Yall   = {Y_pv, Y_load, Y_price};
fcmset = {pv_final_all, load_final_all, price_final_all};
Xtr = X_all_n(idx_train,:); Xva = X_all_n(idx_val,:); Xtv = X_all_n(idx_tv,:); Xte = X_all_n(idx_test,:);
H = size(Y_pv, 2);
rows = {};
fprintf('A0: K = 1 ridge vs deployed FCM-TSK on %d test windows\n', numel(idx_test));
for v = 1:3
    Y = Yall{v};
    isPV = (v == 1);
    tf  = @(y) y;  inv = @(z) max(z, 0);
    if isPV
        tf  = @(y) log(y + 0.05);
        inv = @(z) min(max(exp(z) - 0.05, 0), PV_CAPACITY);
    end
    E_fcm = zeros(numel(idx_test), H);  E_lin = E_fcm;
    for h = 1:H
        ytr = tf(Y(idx_train,h)); yva = tf(Y(idx_val,h)); ytv = tf(Y(idx_tv,h)); yte = Y(idx_test,h);
        % --- lambda selection on validation (same grid and criterion as FCM-TSK)
        best = Inf; lam = LAMBDAS(1);
        for L = LAMBDAS
            b = ridge_fit(Xtr, ytr, L);
            mse = mean((yva - [ones(size(Xva,1),1) Xva]*b).^2);
            if mse < best, best = mse; lam = L; end
        end
        b = ridge_fit(Xtv, ytv, lam);                       % refit on train+val
        f_lin = inv([ones(size(Xte,1),1) Xte] * b);
        mh = fcmset{v}{h};
        f_fcm = inv(tsk_predict(Xte, mh.center, mh.sigma, mh.a));
        E_fcm(:,h) = yte - f_fcm;  E_lin(:,h) = yte - f_lin;
        dmS = dm_hln(E_fcm(:,h).^2 - E_lin(:,h).^2, h);
        dmA = dm_hln(abs(E_fcm(:,h)) - abs(E_lin(:,h)), h);
        rows(end+1,:) = {names{v}, h, size(mh.center,2), lam, ...
            mean(abs(E_fcm(:,h))), mean(abs(E_lin(:,h))), ...
            sqrt(mean(E_fcm(:,h).^2)), sqrt(mean(E_lin(:,h).^2)), ...
            mean(abs(f_fcm - f_lin)), dmS(1), dmS(2), dmA(1), dmA(2)}; %#ok<SAGROW>
    end
    pS = dm_hln(mean(E_fcm.^2 - E_lin.^2, 2), H);
    pA = dm_hln(mean(abs(E_fcm) - abs(E_lin), 2), H);
    fprintf('%-5s MAE fcm %.4f lin %.4f | RMSE fcm %.4f lin %.4f | mean|f_fcm-f_lin| %.4f\n', names{v}, ...
        mean(abs(E_fcm(:))), mean(abs(E_lin(:))), sqrt(mean(E_fcm(:).^2)), sqrt(mean(E_lin(:).^2)), ...
        mean(cell2mat(rows(strcmp(rows(:,1),names{v}), 9))));
    fprintf('      pooled DM (FCM - ridge; negative = FCM better): squared %+.3f (p %.3g), absolute %+.3f (p %.3g)\n', ...
        pS(1), pS(2), pA(1), pA(2));
end
T = cell2table(rows, 'VariableNames', {'Var','h','K_eff_FCM','lambda_ridge','MAE_FCM','MAE_ridge', ...
    'RMSE_FCM','RMSE_ridge','MeanAbsDiff_forecasts','DM_sq','p_sq','DM_abs','p_abs'});
writetable(T, 'A0_ridge_vs_fcm.csv');
fprintf('Saved A0_ridge_vs_fcm.csv\n');

% ---------------- local functions ----------------
function b = ridge_fit(X, y, lam)
    A = [ones(size(X,1),1) X];
    R = eye(size(A,2)); R(1,1) = 0;                         % intercept unpenalised
    b = (A'*A + lam*R) \ (A'*y);
end

function y = tsk_predict(X, center, sigma, a)                % identical to fuzzy_predict_batch
    [N, d] = size(X); K = size(center, 2);
    W = ones(N, K);
    for r = 1:K
        for i = 1:d
            W(:,r) = W(:,r) .* exp(-(X(:,i) - center(i,r)).^2 ./ (2*sigma(i,r)^2 + 1e-12));
        end
    end
    W = W + 1e-12;  W = W ./ (sum(W,2) + 1e-12);
    y = sum(W .* ([ones(N,1) X] * a'), 2);
end

function out = dm_hln(dd, h)
% Diebold-Mariano with HAC (Bartlett, lag h-1) and Harvey-Leybourne-Newbold correction.
    dd = dd(~isnan(dd)); T = numel(dd); m = mean(dd); u = dd - m;
    g0 = mean(u.^2); s = g0;
    for k = 1:(h-1)
        gk = sum(u(1+k:end) .* u(1:end-k)) / T;
        s = s + 2 * (1 - k/h) * gk;                          % Bartlett weights
    end
    if s <= 0, s = g0; end
    dm  = m / sqrt(s / T);
    hln = sqrt((T + 1 - 2*h + h*(h-1)/T) / T);
    stat = hln * dm;
    p = 2 * tcdf(-abs(stat), T - 1);
    out = [stat, p];
end
