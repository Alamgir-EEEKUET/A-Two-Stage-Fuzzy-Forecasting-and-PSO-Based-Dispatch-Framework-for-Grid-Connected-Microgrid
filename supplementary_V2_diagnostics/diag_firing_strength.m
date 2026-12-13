% diag_firing_strength.m  (v2 - uses the DEPLOYED train+val models)
% Diagnostic: is the fuzzy partition of the 72 FCM-TSK models active, uniform, or crisp?
% Run in the MATLAB workspace left by fcm_tsk_pso_de_EV_V2G_multiday_FFNN_LSTM_V2.m.
% v1 used pv/load/price_model_all (selection-stage, train-only models). The forecasts,
% the K_eff printout and the MF figures use pv/load/price_final_all; this version uses those.
% Firing uses the same formula as compute_rule_firing (product of Gaussians + 1e-12 floor).

if ~exist('pv_final_all','var') || ~exist('X_test_n','var')
    error('Run this in the workspace of the V2 script (pv_final_all ... and X_test_n required).');
end
sets  = {pv_final_all, load_final_all, price_final_all};
names = {'PV','Load','Price'};
X = X_test_n;  [N, d] = size(X);
X1 = [ones(N,1), X];
fprintf('Firing diagnostic (deployed models) on %d test samples, d = %d\n', N, d);
fprintf('%-6s %3s %3s | %8s %8s | %6s %7s %7s | %10s %10s\n', 'Var','h','K', ...
    'medMinD', 'floor%', 'Hnorm', 'crisp%', 'unif%', 'MAD(f,lin)', 'maxAD');
T = [];
for v = 1:3
    for h = 1:numel(sets{v})
        mh = sets{v}{h};  K = size(mh.center, 2);
        D = zeros(N, K);                       % D_r = sum_i ((x_i - c_ir)/sigma_ir)^2
        for r = 1:K
            Z = (X - mh.center(:,r).') ./ (mh.sigma(:,r).' + 1e-12);
            D(:,r) = sum(Z.^2, 2);
        end
        raw  = exp(-0.5*D) + 1e-12;            % what compute_rule_firing returns
        Wn   = raw ./ sum(raw, 2);
        floorDom = mean(max(exp(-0.5*D), [], 2) < 1e-11) * 100;   % floor swamps every rule
        if K > 1
            Hn = mean(-sum(Wn .* log(Wn + 1e-300), 2) / log(K));  % 1 = uniform, 0 = crisp
        else
            Hn = 0;
        end
        crisp = mean(max(Wn, [], 2) > 0.99) * 100;
        unif  = mean(max(Wn, [], 2) < 1/K + 0.01) * 100;
        % How far is the model output from the single linear model it collapses to
        % when all rules fire equally (W = 1/K)?  Model-output units (log-domain for PV).
        Yr   = X1 * mh.a';                     % N x K rule outputs
        fmod = sum(Wn .* Yr, 2);
        flin = mean(Yr, 2);
        ad   = abs(fmod - flin);
        fprintf('%-6s %3d %3d | %8.1f %7.1f%% | %6.3f %6.1f%% %6.1f%% | %10.4g %10.4g\n', ...
            names{v}, h, K, median(min(D, [], 2)), floorDom, Hn, crisp, unif, mean(ad), max(ad));
        T = [T; v, h, K, median(min(D,[],2)), floorDom, Hn, crisp, unif, mean(ad), max(ad), std(fmod)]; %#ok<AGROW>
    end
end
Tt = array2table(T, 'VariableNames', {'Var','h','K','MedianMinMahal','FloorDominated_pct', ...
    'NormEntropy','Crisp_pct','Uniform_pct','MeanAbsDev_vs_uniform','MaxAbsDev_vs_uniform','Std_model_output'});
Tt.Var = categorical(names(Tt.Var)).';
writetable(Tt, 'firing_diagnostic_final.csv');
fprintf('\nSaved firing_diagnostic_final.csv\n');
fprintf('Reading: FloorDominated ~100%% and Uniform ~100%% => model is effectively ONE linear model.\n');
fprintf('         MeanAbsDev_vs_uniform << Std_model_output => the rules barely change the forecast.\n');
