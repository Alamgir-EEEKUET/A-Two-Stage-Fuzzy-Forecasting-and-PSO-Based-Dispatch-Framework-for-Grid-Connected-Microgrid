function A = analyze_rerun_results_V3(mat_file, out_dir)
% ANALYZE_RERUN_RESULTS_V3  Statistics, tables and figures for the V3 run of
% fcm_tsk_pso_de_EV_V2G_multiday_FFNN_LSTM_V3.m (HTSK Stage A, ridge B5).
%
%   A = analyze_rerun_results_V3('rerun_results_V3.mat', 'analysis_V3')
%
% V3 additions: ridge (B5) in all forecast tables and DM tests; DM with
% squared AND absolute loss; signed per-horizon DM figure; ridge-driven
% dispatch in the dispatch and value-of-forecast tables; ex-ante savings set
% to NaN for dispatches costed on other data (oracle, persistence, ridge);
% ex-post peak reduction; HTSK firing diagnostics and rule-by-hour table.
% Model key 'fcm' denotes the deployed fuzzy forecaster (HTSK in V3).
%
% Reads the archive written by the V2 script (struct R) and produces, in
% out_dir, a log (analysis_log_V2.txt), CSV tables and figures:
%   1  stageA_structure.csv        K*, K_eff, merged rules, lambda per horizon
%   2  forecast_accuracy_test.csv  MAE / RMSE / nMAE / skill vs B2, all test windows
%      forecast_mae_by_horizon.csv
%   3  dm_per_horizon.csv          HLN-corrected DM with HAC variance, every horizon
%      dm_summary.csv              Holm-adjusted counts + pooled DM per comparison
%   4  forecast_multiday.csv       per-day MAE, days won, Wilcoxon + paired t across days
%      price_enhancement.csv       raw vs enhanced price MAE (validation, test, days)
%   5  single_day_dispatch.csv     representative day (N = N_VALIDATION_RUNS)
%   6  dispatch_multiday.csv       all strategies, ex ante and ex post, monetary and J
%      value_of_forecast.csv       FCM vs persistence vs oracle dispatch (ex post)
%   7  pso_vs_de.csv               per-day and across-day tests, NFE, polish gain
%   8  ablations.csv               V2G value (S3 vs S3a), repair on vs off
%   9  payback.csv                 BESS-only (primary) and combined payback
%  10  rho_sweep.csv               demand-charge sweep
%  11  ev_v2g_peak.csv             V2G, departure SoC and peaks (run means per day)
%
% Statistics are implemented here without toolboxes:
%   DM: d_t = e_A,t^2 - e_B,t^2 over all forecast origins for horizon h;
%       long-run variance with autocovariances to lag h-1 (rectangular; if
%       not positive, Bartlett weights); Harvey-Leybourne-Newbold factor
%       sqrt((T+1-2h+h(h-1)/T)/T); p from Student t with T-1 df.
%       Negative DM = model A (FCM-TSK) more accurate.
%   Wilcoxon signed-rank: exact for n <= 15, otherwise normal approximation
%       with tie and continuity correction (MATLAB signrank defaults).
%   Paired t-test: two-sided.

    if nargin < 1 || isempty(mat_file), mat_file = 'rerun_results_V3.mat'; end
    if nargin < 2 || isempty(out_dir), out_dir = 'analysis_V3'; end
    if ~exist(out_dir, 'dir'), mkdir(out_dir); end
    logf = fullfile(out_dir, 'analysis_log_V3.txt');
    if exist(logf, 'file'), delete(logf); end
    diary(logf);
    cleanup = onCleanup(@() diary('off'));

    S = load(mat_file);
    R = S.R;
    st = R.settings;
    H = st.PRED_HORIZON;
    capex = st.BESS_CAPEX_PER_KWH * st.Ecap;
    A = struct();
    fprintf('analyze_rerun_results_V3: %s (archive created %s)\n', mat_file, R.created);
    fprintf('Demand charge %.2f $/kW-month -> %.4f $/kW-day; BESS capex $%.0f; BESS %.3f $/EFC; EV %.3f $/EFC\n', ...
        st.DEMAND_RATE_MONTH, st.demand_charge_rate, capex, st.BESS_DEG_PER_CYCLE, st.EV_DEG_PER_CYCLE);

    days = R.days(:);
    nD = numel(days);
    dates = cell(nD, 1);
    for d = 1:nD
        dates{d} = date_str(days{d}.date);
    end
    fprintf('Test days: %d (%s to %s)\n', nD, dates{1}, dates{end});

    %% 1. Stage A structure ------------------------------------------------
    sa = R.stageA;
    hh = (1:H)';
    write_csv(fullfile(out_dir, 'stageA_structure.csv'), ...
        {'h','PV_K','PV_Keff','PV_merged','PV_lambda','Load_K','Load_Keff','Load_merged','Load_lambda', ...
         'Price_K','Price_Keff','Price_merged','Price_lambda'}, ...
        [hh, col(sa.pv_k), col(sa.pv_keff), col(sa.pv_nmerged), col(sa.pv_lambda), ...
             col(sa.load_k), col(sa.load_keff), col(sa.load_nmerged), col(sa.load_lambda), ...
             col(sa.price_k), col(sa.price_keff), col(sa.price_nmerged), col(sa.price_lambda)]);
    fprintf('\n[1] K_eff at h=1: PV %d, Load %d, Price %d; K* at h=1: %d, %d, %d\n', ...
        sa.pv_keff(1), sa.load_keff(1), sa.price_keff(1), sa.pv_k(1), sa.load_k(1), sa.price_k(1));
    fprintf('    FFNN best epochs %s; LSTM best epochs %s\n', mat2str(sa.ffnn_best_epoch), mat2str(sa.lstm_best_epoch));
    if isfield(sa, 'htsk_valmse')
        fprintf('    Mean validation MSE HTSK / ridge: PV %.6g / %.6g, Load %.6g / %.6g, Price %.6g / %.6g\n', ...
            mean(sa.htsk_valmse(1,:)), mean(sa.ridge_valmse(1,:)), mean(sa.htsk_valmse(2,:)), ...
            mean(sa.ridge_valmse(2,:)), mean(sa.htsk_valmse(3,:)), mean(sa.ridge_valmse(3,:)));
        lg = log10([sa.pv_lambda(:); sa.load_lambda(:); sa.price_lambda(:)]);
        fprintf('    HTSK lambda at grid edge: %d of 72 horizons\n', sum(lg <= -8 + 1e-9 | lg >= 5 - 1e-9));
    end
    vnames = {'PV', 'Load', 'Price'};
    if isfield(R, 'firing')
        fr_rows = {}; rh_rows = {};
        for v = 1:3
            F = R.firing{v};
            for h = 1:size(F,1)
                fr_rows(end+1, :) = {vnames{v}, h, F(h,1), F(h,2), F(h,3), F(h,4)}; %#ok<AGROW>
                Mrh = R.rule_hour{v}{h};
                for r = 1:size(Mrh,1)
                    for hr = 0:23
                        rh_rows(end+1, :) = {vnames{v}, h, r, hr, Mrh(r, hr+1)}; %#ok<AGROW>
                    end
                end
            end
            fprintf('    HTSK firing %-5s: K_eff %s | uniform %.1f%% crisp %.1f%% entropy %.3f (means over horizons)\n', ...
                vnames{v}, mat2str(F(:,1).'), mean(F(:,2)), mean(F(:,3)), mean(F(:,4)));
        end
        write_csv(fullfile(out_dir, 'htsk_firing.csv'), {'Variable','h','K','Uniform_pct','Crisp_pct','NormEntropy'}, fr_rows);
        write_csv(fullfile(out_dir, 'htsk_rule_by_hour.csv'), {'Variable','h','Rule','TargetHour','MeanFiring'}, rh_rows);
        try
            fig = figure('Visible', 'off', 'Position', [100 100 1050 300]);
            for v = 1:3
                subplot(1,3,v); Mrh = R.rule_hour{v}{1};
                plot(0:23, Mrh.', '-o', 'MarkerSize', 3); xlim([0 23]); ylim([0 1]); grid on;
                xlabel('Target hour'); ylabel('Mean normalized firing'); title([vnames{v} ', h = 1']);
                legend(arrayfun(@(r) sprintf('Rule %d', r), 1:size(Mrh,1), 'UniformOutput', false), 'Location', 'best');
            end
            save_fig(fig, fullfile(out_dir, 'htsk_rule_by_hour_h1'));
        catch err
            fprintf('    (figure skipped: %s)\n', err.message);
        end
    end

    %% 2. Forecast accuracy over all test windows ---------------------------
    TW = R.TW;
    vars = {'PV', 'Load', 'Price'};
    mods = {'fcm', 'fcm_raw', 'ffnn', 'lstm', 'b1', 'b2', 'ridge'};
    rows = {}; byh = [];
    for j = 1:3
        y = TW.actual.(vars{j});
        b2mae = mean(abs(y(:) - TW.b2.(vars{j})(:)));
        for i = 1:numel(mods)
            f = TW.(mods{i}).(vars{j});
            ok = ~isnan(f);
            e = y(ok) - f(ok);
            mae = mean(abs(e)); rmse = sqrt(mean(e.^2)); nmae = 100*mae/mean(abs(y(ok)));
            rows(end+1, :) = {vars{j}, mods{i}, mae, rmse, nmae, 1 - mae/b2mae, nnz(ok)}; %#ok<AGROW>
            ae = abs(y - f); ae(isnan(ae)) = 0; nn = sum(~isnan(f), 1); nn(nn == 0) = NaN;
            byh = [byh; j*ones(H,1), i*ones(H,1), hh, (sum(ae, 1) ./ nn)']; %#ok<AGROW>
        end
    end
    write_csv(fullfile(out_dir, 'forecast_accuracy_test.csv'), ...
        {'Variable','Model','MAE','RMSE','nMAE_pct','SkillScore_vs_B2','N_points'}, rows);
    write_csv(fullfile(out_dir, 'forecast_mae_by_horizon.csv'), ...
        {'VariableIdx_1PV_2Load_3Price','ModelIdx_fcm_fcmraw_ffnn_lstm_b1_b2_ridge','h','MAE'}, byh);
    fprintf('\n[2] Forecast accuracy, all %d test windows\n', size(TW.actual.PV, 1));
    print_rows(rows, '%-6s %-8s MAE %.4f RMSE %.4f nMAE %6.2f%% SS(B2) %+.4f n=%d\n');
    fprintf('    Plausibility screen: soft load %d, soft price %d, clipped FCM load %d, price %d, FFNN %d, LSTM %d\n', ...
        sum(TW.soft_load), sum(TW.soft_price), sum(TW.clip_load), sum(TW.clip_price), sum(TW.clip_ffnn), sum(TW.clip_lstm));

    %% 3. Per-horizon DM (HLN + HAC), squared and absolute loss ------------------
    comps = {'b1', 'b2', 'ffnn', 'lstm', 'ridge'};
    losses = {'sq', 'abs'};
    dm_rows = {}; sum_rows = {};
    for j = 1:3
        y = TW.actual.(vars{j});
        eA = y - TW.fcm.(vars{j});
        for c = 1:numel(comps)
            if ~isfield(TW, comps{c}), continue; end
            eB = y - TW.(comps{c}).(vars{j});
            if all(isnan(eB(:))), continue; end
            for L = 1:2
                if L == 1, D = eA.^2 - eB.^2; else, D = abs(eA) - abs(eB); end
                p = nan(H,1); dmv = nan(H,1); dmh = nan(H,1); mdv = nan(H,1); bart = false(H,1);
                for h = 1:H
                    dd = D(:,h);
                    [dmv(h), dmh(h), p(h), bart(h)] = dm_hln(dd, h);
                    mdv(h) = mean(dd(~isnan(dd)));
                end
                ph = holm(p);
                for h = 1:H
                    dm_rows(end+1, :) = {vars{j}, ['fcm_vs_' comps{c}], losses{L}, h, mdv(h), dmv(h), dmh(h), p(h), ph(h), bart(h)}; %#ok<AGROW>
                end
                [~, dmp, pp] = dm_hln_pooled(mean(D, 2), H);
                n_fcm = sum(ph < 0.05 & dmh < 0); n_oth = sum(ph < 0.05 & dmh > 0);
                sum_rows(end+1, :) = {vars{j}, ['fcm_vs_' comps{c}], losses{L}, n_fcm, n_oth, H - n_fcm - n_oth, ...
                    sum(p < 0.05 & dmh < 0), sum(p < 0.05 & dmh > 0), dmp, pp}; %#ok<AGROW>
            end
        end
    end
    write_csv(fullfile(out_dir, 'dm_per_horizon.csv'), ...
        {'Variable','Comparison','Loss','h','Mean_d','DM','DM_HLN','p','p_Holm','Bartlett_fallback'}, dm_rows);
    write_csv(fullfile(out_dir, 'dm_summary.csv'), ...
        {'Variable','Comparison','Loss','Horizons_FCM_better_Holm','Horizons_other_better_Holm','Horizons_ns_Holm', ...
         'Horizons_FCM_better_unadj','Horizons_other_better_unadj','Pooled_DM_HLN','Pooled_p'}, sum_rows);
    fprintf('\n[3] Per-horizon DM (HLN, HAC lag h-1, t(T-1)); negative = HTSK more accurate\n');
    print_rows(sum_rows, '%-6s %-14s %-3s HTSK better %2d | other better %2d | n.s. %2d (Holm); unadj %2d/%2d; pooled DM %+7.3f p %.4g\n');
    try
        fig = figure('Visible', 'off', 'Position', [100 100 1050 330]);
        tcrit = 1.96;
        for j = 1:3
            subplot(1,3,j); hold on;
            for c = 1:numel(comps)
                sel = strcmp(dm_rows(:,1), vars{j}) & strcmp(dm_rows(:,2), ['fcm_vs_' comps{c}]) & strcmp(dm_rows(:,3), 'abs');
                if any(sel)
                    plot(cell2mat(dm_rows(sel,4)), cell2mat(dm_rows(sel,7)), '-o', 'MarkerSize', 3, 'DisplayName', upper(comps{c}));
                end
            end
            plot([1 H], [tcrit tcrit], 'k--', 'HandleVisibility', 'off');
            plot([1 H], -[tcrit tcrit], 'k--', 'HandleVisibility', 'off');
            plot([1 H], [0 0], 'k:', 'HandleVisibility', 'off');
            xlabel('Horizon h (h)'); ylabel('DM-HLN (absolute loss)'); title(vars{j}); grid on; xlim([1 H]);
            if j == 3, legend('Location', 'eastoutside'); end
        end
        save_fig(fig, fullfile(out_dir, 'dm_per_horizon'));
    catch err
        fprintf('    (figure skipped: %s)\n', err.message);
    end

    %% 4. Multi-day forecast accuracy and across-day tests ------------------
    fm = {'fcm', 'ffnn', 'lstm', 'b2', 'ridge'};
    rows = {};
    MAE = struct();
    for j = 1:3
        for i = 1:numel(fm)
            MAE.(fm{i}).(vars{j}) = dayvec(days, @(r) r.err.(fm{i}).(vars{j}).mae);
            RM = dayvec(days, @(r) r.err.(fm{i}).(vars{j}).rmse);
            rows(end+1, :) = {vars{j}, fm{i}, nmean(MAE.(fm{i}).(vars{j})), nstd(MAE.(fm{i}).(vars{j})), ...
                nmin(MAE.(fm{i}).(vars{j})), nmax(MAE.(fm{i}).(vars{j})), nmean(RM), NaN, NaN, NaN, NaN}; %#ok<AGROW>
        end
        for i = 2:numel(fm)
            a = MAE.fcm.(vars{j}); b = MAE.(fm{i}).(vars{j});
            ok = ~isnan(a) & ~isnan(b);
            rows(end+1, :) = {vars{j}, ['fcm_vs_' fm{i}], NaN, NaN, NaN, NaN, NaN, ...
                sum(a(ok) < b(ok)), 100*(1 - mean(a(ok))/mean(b(ok))), signrank_p(a(ok) - b(ok)), ttest_p(a(ok) - b(ok))}; %#ok<AGROW>
        end
    end
    write_csv(fullfile(out_dir, 'forecast_multiday.csv'), ...
        {'Variable','Model_or_Comparison','MAE_mean','MAE_std','MAE_min','MAE_max','RMSE_mean', ...
         'Days_FCM_better','Improvement_pct_of_means','Wilcoxon_p','Paired_t_p'}, rows);
    fprintf('\n[4] Multi-day forecast accuracy (%d days)\n', nD);
    print_rows(rows, '%-6s %-12s MAE %.4f +/- %.4f [%.4f, %.4f] RMSE %.4f | FCM better %g days, impr %.2f%%, Wilcoxon p %.4g, t p %.4g\n');
    % price enhancement
    pe = R.pe;
    pr = {'validation (train-only models)', 'fcm', pe.val_mae_raw, pe.val_mae_selected, pe.val_mae_v1};
    yP = TW.actual.Price;
    pr(end+1, :) = {'test windows', 'fcm', mae_of(yP, TW.fcm_raw.Price), mae_of(yP, TW.fcm.Price), NaN};
    pr(end+1, :) = {'test windows', 'ffnn', mae_of(yP, TW.ffnn_raw_price), mae_of(yP, TW.ffnn.Price), NaN};
    pr(end+1, :) = {'test windows', 'lstm', mae_of(yP, TW.lstm_raw_price), mae_of(yP, TW.lstm.Price), NaN};
    for i = 1:3
        nm = {'fcm', 'ffnn', 'lstm'};
        pr(end+1, :) = {'test days (mean)', nm{i}, nmean(dayvec(days, @(r) r.err.([nm{i} '_raw']).Price.mae)), ...
            nmean(MAE.(nm{i}).Price), NaN}; %#ok<AGROW>
    end
    write_csv(fullfile(out_dir, 'price_enhancement.csv'), {'Set','Model','MAE_raw','MAE_enhanced','MAE_V1_rule'}, pr);
    if isnan(pe.val_mae_raw)
        fprintf('    Price enhancement: disabled in this run (raw = enhanced)\n');
    else
        fprintf('    Price enhancement selected: load>%.2f x%.3f, ramp %.2f x%.3f/x%.3f\n', pe.selected.load_thr, ...
            pe.selected.lvl_mult, pe.selected.ramp_thr, pe.selected.up_mult, pe.selected.dn_mult);
    end
    print_rows(pr, '    %-30s %-5s raw %.4f -> enhanced %.4f (V1 rule %.4f)\n');

    %% 5. Representative day ------------------------------------------------
    sp = R.single_pso; sd = R.single_de; sg = R.single;
    rows = {
        'S1', 'deterministic', sg.s1_J, NaN, sg.s1_monetary, sg.s1_ex_monetary, NaN, NaN;
        'S2', 'PSO', sp.s2_mean, sp.s2_std, nmean(sp.s2_monetary), nmean(sp.s2_ex_monetary), 100*sp.s2_std/sp.s2_mean, NaN;
        'S2', 'DE',  sd.s2_mean, sd.s2_std, nmean(sd.s2_monetary), nmean(sd.s2_ex_monetary), 100*sd.s2_std/sd.s2_mean, NaN;
        'S3', 'PSO', sp.s3_mean, sp.s3_std, nmean(sp.s3_monetary), nmean(sp.s3_ex_monetary), 100*sp.s3_std/sp.s3_mean, NaN;
        'S3', 'DE',  sd.s3_mean, sd.s3_std, nmean(sd.s3_monetary), nmean(sd.s3_ex_monetary), 100*sd.s3_std/sd.s3_mean, NaN};
    p2 = signrank_p(sp.s2_all_costs - sd.s2_all_costs);
    p3 = signrank_p(sp.s3_all_costs - sd.s3_all_costs);
    p32 = signrank_p(sp.s3_all_costs - sp.s2_all_costs);
    rows{3,8} = p2; rows{5,8} = p3;
    rows(end+1, :) = {'S3 vs S2', 'PSO paired', NaN, NaN, NaN, NaN, NaN, p32};
    write_csv(fullfile(out_dir, 'single_day_dispatch.csv'), ...
        {'Strategy','Optimiser','J_mean','J_std','Monetary_mean','ExPost_monetary_mean','CV_pct','p_signrank (DE rows: PSO vs DE)'}, rows);
    fprintf('\n[5] Representative day %s (N = %d runs)\n', sg.date, numel(sp.s3_all_costs));
    print_rows(rows, '    %-3s %-13s J %.4f +/- %.4f | monetary %.4f | ex-post %.4f | CV %.2f%% | p %.4g\n');
    fprintf('    Savings vs S1 (monetary): S2 %.2f%%, S3 PSO %.2f%%; ex post: S2 %.2f%%, S3 %.2f%%\n', ...
        pct(sg.s1_monetary, nmean(sp.s2_monetary)), pct(sg.s1_monetary, nmean(sp.s3_monetary)), ...
        pct(sg.s1_ex_monetary, nmean(sp.s2_ex_monetary)), pct(sg.s1_ex_monetary, nmean(sp.s3_ex_monetary)));
    fprintf('    V2G %.2f +/- %.2f kWh, S3 peak %.2f +/- %.2f kW (S1 %.2f kW), EV final SoC min %.3f\n', ...
        sp.s3_v2g_mean, sp.s3_v2g_std, sp.s3_peak_mean, sp.s3_peak_std, sg.s1_peak, min(sp.s3_ev_final_soc));
    fprintf('    NFE per run S3: PSO %.0f, DE %.0f; pre-polish mean PSO %.4f, DE %.4f\n', ...
        nmean(sp.s3_nfe), nmean(sd.s3_nfe), nmean(sp.s3_prepolish), nmean(sd.s3_prepolish));
    k1 = find(cellfun(@(r) r.t0, days) == sg.t0, 1);
    if ~isempty(k1)
        fprintf('    Same date in the multi-day set (independent seeds, N=%d): S3 PSO J %.4f vs %.4f here\n', ...
            numel(days{k1}.pso.s3_all_costs), days{k1}.s3_mean, sp.s3_mean);
    end

    %% 6. Multi-day dispatch -------------------------------------------------
    s1J = dayvec(days, @(r) r.s1.J);
    s1M = dayvec(days, @(r) r.s1.monetary);
    s1E = dayvec(days, @(r) r.s1_ex.monetary);
    strat = {
        'S2 PSO',            @(r) r.pso,        's2_all_costs', 's2_monetary',     's2_ex_monetary';
        'S3 PSO',            @(r) r.pso,        's3_all_costs', 's3_monetary',     's3_ex_monetary';
        'S3 DE (dither)',    @(r) r.de,         's3_all_costs', 's3_monetary',     's3_ex_monetary';
        'S3 DE (standard)',  @(r) r.de_std,     's3_all_costs', 's3_monetary',     's3_ex_monetary';
        'S3a no-V2G PSO',    @(r) r.s3a,        's3_all_costs', 's3_monetary',     's3_ex_monetary';
        'S3 repair-off PSO (repaired)', @(r) r.repair_off, 's3_all_costs', 's3_rep_monetary', 's3_rep_ex_monetary';
        'Oracle S2 PSO',     @(r) r.oracle,     's2_all_costs', 's2_monetary',     's2_monetary';
        'Oracle S3 PSO',     @(r) r.oracle,     's3_all_costs', 's3_monetary',     's3_monetary';
        'Persistence S2 PSO',@(r) r.persist,    's2_all_costs', 's2_monetary',     's2_ex_monetary';
        'Persistence S3 PSO',@(r) r.persist,    's3_all_costs', 's3_monetary',     's3_ex_monetary';
        'Ridge S2 PSO',      @(r) r.ridge_disp, 's2_all_costs', 's2_monetary',     's2_ex_monetary';
        'Ridge S3 PSO',      @(r) r.ridge_disp, 's3_all_costs', 's3_monetary',     's3_ex_monetary'};
    other_data = {'Oracle S2 PSO', 'Oracle S3 PSO', 'Persistence S2 PSO', 'Persistence S3 PSO', 'Ridge S2 PSO', 'Ridge S3 PSO'};
    rows = {'S1', nmean(s1J), nstd(s1J), nmean(s1M), nstd(s1M), nmean(s1E), nstd(s1E), NaN, NaN, NaN, NaN, NaN, nD};
    DM_ = struct();
    for k = 1:size(strat, 1)
        J  = dayvec(days, @(r) fmean_(strat{k,2}(r), strat{k,3}));
        Mo = dayvec(days, @(r) fmean_(strat{k,2}(r), strat{k,4}));
        Ex = dayvec(days, @(r) fmean_(strat{k,2}(r), strat{k,5}));
        ok = ~isnan(Mo);
        if any(strcmp(strat{k,1}, other_data))
            sJ = NaN; sM = NaN; sMs = NaN;   % ex-ante cost is on other data than S1: not comparable
        else
            sJ = nmean(100*(s1J - J)./s1J); sM = nmean(100*(s1M - Mo)./s1M); sMs = nstd(100*(s1M - Mo)./s1M);
        end
        rows(end+1, :) = {strat{k,1}, nmean(J), nstd(J), nmean(Mo), nstd(Mo), nmean(Ex), nstd(Ex), ...
            sJ, sM, sMs, nmean(100*(s1E - Ex)./s1E), nstd(100*(s1E - Ex)./s1E), sum(ok)}; %#ok<AGROW>
        DM_.(matlab_name(strat{k,1})) = struct('J', J, 'M', Mo, 'E', Ex);
    end
    write_csv(fullfile(out_dir, 'dispatch_multiday.csv'), ...
        {'Strategy','J_mean','J_std','Monetary_mean','Monetary_std','ExPost_mean','ExPost_std', ...
         'Saving_J_pct','Saving_monetary_pct_mean','Saving_monetary_pct_std','Saving_expost_pct_mean','Saving_expost_pct_std','N_days'}, rows);
    fprintf('\n[6] Multi-day dispatch (%d days; savings = mean of daily %% vs S1 of the same basis)\n', nD);
    print_rows(rows, '    %-30s J %.3f +/- %.3f | mon %.3f +/- %.3f | ex-post %.3f +/- %.3f | sav J %.2f%% mon %.2f +/- %.2f%% ex %.2f +/- %.2f%% | n=%d\n');
    s3 = DM_.S3_PSO; s2 = DM_.S2_PSO;
    % demand-charge share of the S3 saving (ex ante, monetary)
    s1dc = dayvec(days, @(r) r.s1.dc);
    s3dc = dayvec(days, @(r) fmean_(r.pso, 's3_dc'));
    dcs = s1dc - s3dc; tot = s1M - s3.M;
    fprintf('    Demand-charge part of S3 monetary saving: %.3f of %.3f $/day (%.1f%%); days with DC saving > total: %d/%d\n', ...
        nmean(dcs), nmean(tot), 100*nmean(dcs)/nmean(tot), sum(dcs > tot), nD);
    fprintf('    S3 vs S2 across days (monetary): Wilcoxon p %.4g, t p %.4g; days S3 < S2: %d/%d; per-day p<0.05 (J): %d/%d\n', ...
        signrank_p(s3.M - s2.M), ttest_p(s3.M - s2.M), sum(s3.M < s2.M), nD, ...
        sum(dayvec(days, @(r) r.p_s3_vs_s2) < 0.05 & s3.J < s2.J), nD);
    % value of forecast (ex post)
    vf = {};
    if isfield(DM_, 'Persistence_S3_PSO') && isfield(DM_, 'Oracle_S3_PSO')
        fe = s3.E; pe_ = DM_.Persistence_S3_PSO.E; oe = DM_.Oracle_S3_PSO.E;
        vf = {'HTSK-driven S3', nmean(fe), nstd(fe), nmean(fe - oe), NaN, NaN;
              'Persistence-driven S3', nmean(pe_), nstd(pe_), nmean(pe_ - oe), signrank_p(fe - pe_), ttest_p(fe - pe_)};
        if isfield(DM_, 'Ridge_S3_PSO') && any(~isnan(DM_.Ridge_S3_PSO.E))
            re_ = DM_.Ridge_S3_PSO.E;
            vf(end+1, :) = {'Ridge-driven S3', nmean(re_), nstd(re_), nmean(re_ - oe), signrank_p(fe - re_), ttest_p(fe - re_)};
        end
        vf(end+1, :) = {'Oracle S3', nmean(oe), nstd(oe), 0, NaN, NaN};
        H_room = nmean(s1E - oe);
        fprintf('    Oracle headroom %.4f $/day; share captured: HTSK %.1f%%, persistence %.1f%%\n', H_room, ...
            100*nmean(s1E - fe)/H_room, 100*nmean(s1E - pe_)/H_room);
        write_csv(fullfile(out_dir, 'value_of_forecast.csv'), ...
            {'Dispatch','ExPost_monetary_mean','ExPost_monetary_std','Regret_vs_oracle_mean','Wilcoxon_p_vs_FCM','Paired_t_p_vs_FCM'}, vf);
        print_rows(vf, '    %-22s ex-post %.3f +/- %.3f | regret %.4f | Wilcoxon p vs HTSK %.4g | t p %.4g\n');
    end

    %% 7. PSO vs DE -----------------------------------------------------------
    rows = {};
    for k = 1:2
        if k == 1, nm = 'de'; lab = 'DE (dither)'; else, nm = 'de_std'; lab = 'DE (standard)'; end
        if ~all(cellfun(@(r) isfield(r, nm), days)), continue; end
        pj = dayvec(days, @(r) fmean_(r.pso, 's3_all_costs'));
        dj = dayvec(days, @(r) fmean_(r.(nm), 's3_all_costs'));
        pm = s3.M; dmn = dayvec(days, @(r) fmean_(r.(nm), 's3_monetary'));
        pday = dayvec(days, @(r) signrank_p(r.pso.s3_all_costs - r.(nm).s3_all_costs));
        rows(end+1, :) = {['PSO vs ' lab], sum(pj < dj), nD, sum(pday < 0.05 & pj < dj), sum(pday < 0.05 & pj > dj), ...
            nmean(dj - pj), signrank_p(pj - dj), ttest_p(pj - dj), signrank_p(pm - dmn), ttest_p(pm - dmn), ...
            nmean(dayvec(days, @(r) fmean_(r.pso, 's3_nfe'))), nmean(dayvec(days, @(r) fmean_(r.(nm), 's3_nfe'))), ...
            nmean(dayvec(days, @(r) fmean_(r.pso, 's3_polish_deltas'))), nmean(dayvec(days, @(r) fmean_(r.(nm), 's3_polish_deltas')))}; %#ok<AGROW>
    end
    write_csv(fullfile(out_dir, 'pso_vs_de.csv'), ...
        {'Comparison','Days_PSO_lower','N_days','Days_sig_PSO_better','Days_sig_DE_better','Mean_gap_J', ...
         'AcrossDay_Wilcoxon_p_J','AcrossDay_t_p_J','AcrossDay_Wilcoxon_p_monetary','AcrossDay_t_p_monetary', ...
         'NFE_PSO','NFE_DE','Polish_gain_PSO','Polish_gain_DE'}, rows);
    fprintf('\n[7] PSO vs DE, S3 (equal evaluation budget)\n');
    print_rows(rows, '    %-24s PSO lower %d/%d days; per-day sig PSO %d / DE %d; gap %.3f; Wilcoxon p %.3g, t p %.3g (J); %.3g, %.3g (monetary); NFE %.0f/%.0f; polish %.3f/%.3f\n');

    %% 8. Ablations -------------------------------------------------------------
    rows = {};
    if isfield(DM_, 'S3a_no_V2G_PSO')
        a = DM_.S3a_no_V2G_PSO;
        rows(end+1, :) = {'V2G value: S3a - S3 (monetary, ex ante)', nmean(a.M - s3.M), nstd(a.M - s3.M), sum(a.M > s3.M), signrank_p(a.M - s3.M), ttest_p(a.M - s3.M)};
        rows(end+1, :) = {'V2G value: S3a - S3 (monetary, ex post)', nmean(a.E - s3.E), nstd(a.E - s3.E), sum(a.E > s3.E), signrank_p(a.E - s3.E), ttest_p(a.E - s3.E)};
        rows(end+1, :) = {'Smart charging value: S2 - S3a (monetary, ex ante)', nmean(s2.M - a.M), nstd(s2.M - a.M), sum(s2.M > a.M), signrank_p(s2.M - a.M), ttest_p(s2.M - a.M)};
    end
    if isfield(DM_, 'S3_repair_off_PSO_repaired')
        ro = DM_.S3_repair_off_PSO_repaired;
        rows(end+1, :) = {'Repair off - on (repaired monetary, ex ante)', nmean(ro.M - s3.M), nstd(ro.M - s3.M), sum(ro.M > s3.M), signrank_p(ro.M - s3.M), ttest_p(ro.M - s3.M)};
        inf_runs = dayvec(days, @(r) sum(r.repair_off.s3_soc_viol > 1e-6));
        n_runs = dayvec(days, @(r) numel(r.repair_off.s3_soc_viol));
        rows(end+1, :) = {'Repair off: runs whose raw schedule violates SoC bounds', sum(inf_runs), NaN, sum(n_runs), NaN, NaN};
        rows(end+1, :) = {'Repair off: mean objective J (penalised)', nmean(ro.J), nstd(ro.J), NaN, NaN, NaN};
    end
    write_csv(fullfile(out_dir, 'ablations.csv'), {'Quantity','Mean','Std','Days_positive_or_count','Wilcoxon_p','Paired_t_p'}, rows);
    fprintf('\n[8] Ablations\n');
    print_rows(rows, '    %-58s %.4f +/- %.4f | %g | Wilcoxon p %.4g | t p %.4g\n');

    %% 9. Payback ---------------------------------------------------------------
    pbk = @(sv) capex ./ max(sv * 365, 0);
    rows = {
        'BESS-only (S1-S2), ex post [primary]', nmean(s1E - s2.E), pbk(nmean(s1E - s2.E));
        'BESS-only (S1-S2), ex ante',            nmean(s1M - s2.M), pbk(nmean(s1M - s2.M));
        'Combined (S1-S3), ex post [attribution caveat]', nmean(s1E - s3.E), pbk(nmean(s1E - s3.E));
        'Combined (S1-S3), ex ante [attribution caveat]', nmean(s1M - s3.M), pbk(nmean(s1M - s3.M));
        'EV/V2G scheduling (S2-S3), ex post [no capital]', nmean(s2.E - s3.E), NaN};
    write_csv(fullfile(out_dir, 'payback.csv'), {'Basis','Daily_saving_usd','Simple_payback_years'}, rows);
    fprintf('\n[9] Payback (BESS capex $%.0f; %d November-December days annualised x365)\n', capex, nD);
    print_rows(rows, '    %-50s $%.4f/day -> %.2f yr\n');

    %% 10. Demand-charge sweep --------------------------------------------------
    rows = {};
    if isfield(days{1}, 'sweep') && ~isempty(days{1}.sweep)
        rhos = [days{1}.sweep.rho];
        for k = 1:numel(rhos)
            g = @(f) dayvec(days, @(r) nmean(r.sweep(k).(f)));
            a1 = g('s1_monetary'); a2 = g('s2_monetary'); a3 = g('s3_monetary');
            e1 = g('s1_ex_monetary'); e2 = g('s2_ex_monetary'); e3 = g('s3_ex_monetary');
            pk1 = g('s1_peak'); pk3 = g('s3_peak');
            rows(end+1, :) = {rhos(k), 30*rhos(k), nmean(a1), nmean(a2), nmean(a3), nmean(e1), nmean(e2), nmean(e3), ...
                nmean(100*(a1-a3)./a1), nmean(100*(e1-e3)./e1), nmean(100*(pk1-pk3)./pk1), ...
                pbk(nmean(e1-e2)), pbk(nmean(e1-e3))}; %#ok<AGROW>
        end
        write_csv(fullfile(out_dir, 'rho_sweep.csv'), ...
            {'rho_usd_per_kW_day','rho_equiv_usd_per_kW_month','S1','S2','S3','S1_expost','S2_expost','S3_expost', ...
             'S3_saving_pct','S3_saving_expost_pct','Peak_reduction_pct','Payback_BESS_only_expost_yr','Payback_combined_expost_yr'}, rows);
        fprintf('\n[10] Demand-charge sweep (PSO, %d runs/day)\n', numel(days{1}.sweep(1).s3_monetary));
        print_rows(rows, '    rho %.3f $/kW-day (%.1f /kW-mo): S1 %.2f S2 %.2f S3 %.2f | ex-post %.2f %.2f %.2f | sav %.2f%% / %.2f%% | peak red %.1f%% | payback %.2f / %.2f yr\n');
        try
            fig = figure('Visible', 'off', 'Position', [100 100 560 380]);
            rr = cell2mat(rows(:, [1 10 11]));
            yyaxis left; plot(rr(:,1), rr(:,2), '-o'); ylabel('S3 ex-post saving (%)');
            yyaxis right; plot(rr(:,1), rr(:,3), '-s'); ylabel('Peak reduction (%)');
            xlabel('\rho ($/kW-day)'); grid on;
            save_fig(fig, fullfile(out_dir, 'rho_sweep'));
        catch err
            fprintf('    (figure skipped: %s)\n', err.message);
        end
    end

    %% 11. EV, V2G and peaks (run means per day) -------------------------------
    v2g = dayvec(days, @(r) fmean_(r.pso, 's3_v2g'));
    v2g_short = dayvec(days, @(r) sum(r.pso.s3_v2g < 2.0 - 1e-3));
    soc_min = dayvec(days, @(r) min(r.pso.s3_ev_final_soc));
    evc = dayvec(days, @(r) fmean_(r.pso, 's3_ev_ch_energy'));
    evd = dayvec(days, @(r) fmean_(r.pso, 's3_ev_dis_energy'));
    bpk = dayvec(days, @(r) r.s1.peak);
    ppk = dayvec(days, @(r) fmean_(r.pso, 's3_peak'));
    nr = dayvec(days, @(r) numel(r.pso.s3_v2g));
    bpe = dayvec(days, @(r) r.s1_ex.peak);
    ppe = dayvec(days, @(r) fmean_(r.pso, 's3_ex_peak'));
    write_csv(fullfile(out_dir, 'ev_v2g_peak.csv'), ...
        {'Date','EV_charge_kWh','EV_discharge_kWh','V2G_kWh','Runs_V2G_below_2kWh','Min_final_EV_SoC','S1_peak_kW','S3_peak_kW_mean','Peak_reduction_pct'}, ...
        [dates, num2cell([evc, evd, v2g, v2g_short, soc_min, bpk, ppk, 100*(bpk-ppk)./bpk])]);
    fprintf('\n[11] EV/V2G/peaks (mean of runs per day, then across days)\n');
    fprintf('    EV charge %.2f +/- %.2f kWh, discharge %.2f +/- %.2f, V2G %.2f +/- %.2f kWh; runs with V2G < 2 kWh: %d of %d\n', ...
        nmean(evc), nstd(evc), nmean(evd), nstd(evd), nmean(v2g), nstd(v2g), sum(v2g_short), sum(nr));
    fprintf('    Lowest final EV SoC of any run: %.4f; peak %.2f +/- %.2f -> %.2f +/- %.2f kW (%.2f%% +/- %.2f%%)\n', ...
        min(soc_min), nmean(bpk), nstd(bpk), nmean(ppk), nstd(ppk), nmean(100*(bpk-ppk)./bpk), nstd(100*(bpk-ppk)./bpk));
    fprintf('    Realised (ex-post) peak: %.2f +/- %.2f -> %.2f +/- %.2f kW (%.2f%% +/- %.2f%%); forecast-based figures above\n', ...
        nmean(bpe), nstd(bpe), nmean(ppe), nstd(ppe), nmean(100*(bpe-ppe)./bpe), nstd(100*(bpe-ppe)./bpe));
    scr = cell2mat(cellfun(@(r) r.screen(:)', days, 'UniformOutput', false));
    fprintf('    Plausibility screen on test days: soft load %d, soft price %d, clipped load %d, price %d, FFNN %d, LSTM %d\n', sum(scr, 1));

    A.dm_summary = sum_rows; A.dispatch = rows; A.days = dates;
    fprintf('\nDone. Outputs in %s\n', out_dir);
end

% ======================================================================
% helpers
% ======================================================================
function v = col(x)
    if isempty(x), v = nan(24,1); else, v = double(x(:)); end
end

function s = date_str(d)
    try
        s = char(datetime(d, 'Format', 'yyyy-MM-dd'));
    catch
        s = datestr(d, 'yyyy-mm-dd');
    end
end

function v = dayvec(days, f)
    v = nan(numel(days), 1);
    for k = 1:numel(days)
        try
            x = f(days{k});
            if ~isempty(x) && isscalar(x), v(k) = x; end
        catch
        end
    end
end

function m = fmean_(s, name)
    if isempty(s) || ~isstruct(s) || ~isfield(s, name), m = NaN; return; end
    x = s.(name); x = x(~isnan(x));
    if isempty(x), m = NaN; else, m = mean(x); end
end

function m = nmean(x), x = x(~isnan(x)); if isempty(x), m = NaN; else, m = mean(x); end, end
function m = nstd(x),  x = x(~isnan(x)); if numel(x) < 2, m = NaN; else, m = std(x); end, end
function m = nmin(x),  x = x(~isnan(x)); if isempty(x), m = NaN; else, m = min(x); end, end
function m = nmax(x),  x = x(~isnan(x)); if isempty(x), m = NaN; else, m = max(x); end, end
function p = pct(base, x), p = 100 * (base - x) / base; end
function m = mae_of(y, f), ok = ~isnan(f); m = mean(abs(y(ok) - f(ok))); end

function n = matlab_name(s)
    n = regexprep(s, '[^A-Za-z0-9]+', '_');
    n = regexprep(n, '^_+|_+$', '');
end

function [dm, dm_hln, p, bartlett] = dm_hln(d, h)
% Diebold-Mariano with HAC variance (autocovariances to lag h-1) and the
% Harvey-Leybourne-Newbold small-sample correction; t(T-1) reference.
    d = d(~isnan(d)); T = numel(d);
    dbar = mean(d); dc = d - dbar;
    q = max(h - 1, 0);
    g = zeros(q + 1, 1);
    for k = 0:q
        g(k+1) = sum(dc(k+1:end) .* dc(1:end-k)) / T;
    end
    v = g(1) + 2 * sum(g(2:end));
    bartlett = false;
    if v <= 0
        w = 1 - (1:q)' / (q + 1);
        v = g(1) + 2 * sum(w .* g(2:end));
        bartlett = true;
    end
    dm = dbar / sqrt(v / T);
    kh = (T + 1 - 2*h + h*(h-1)/T) / T;
    dm_hln = dm * sqrt(max(kh, 0));
    p = 2 * t_upper(abs(dm_hln), T - 1);
end

function [dm, dm_hln, p] = dm_hln_pooled(d, H)
% Pooled test on the mean loss differential across horizons per origin;
% Newey-West (Bartlett) variance with lag H-1; HLN factor with h = 1.
    d = d(~isnan(d)); T = numel(d);
    dc = d - mean(d); q = H - 1;
    v = sum(dc.^2) / T;
    for k = 1:q
        v = v + 2 * (1 - k/(q+1)) * sum(dc(k+1:end) .* dc(1:end-k)) / T;
    end
    dm = mean(d) / sqrt(v / T);
    dm_hln = dm * sqrt((T - 1) / T);
    p = 2 * t_upper(abs(dm_hln), T - 1);
end

function p = t_upper(t, nu)
% P(T_nu > t) for t >= 0
    p = 0.5 * betainc(nu ./ (nu + t.^2), nu/2, 0.5);
end

function p = ttest_p(x)
% Two-sided one-sample (paired-difference) t-test p-value.
    x = x(~isnan(x)); n = numel(x);
    if n < 2 || std(x) == 0, p = NaN; return; end
    t = mean(x) / (std(x) / sqrt(n));
    p = 2 * t_upper(abs(t), n - 1);
end

function p = signrank_p(x)
% Two-sided Wilcoxon signed-rank p-value with MATLAB signrank defaults:
% zeros dropped; exact for n <= 15; otherwise normal approximation with
% tie and continuity correction.
    x = x(~isnan(x)); x = x(x ~= 0); n = numel(x);
    if n == 0, p = 1; return; end
    [r, tieadj] = tied_ranks(abs(x));
    W = sum(r(x > 0));
    if n <= 15
        % exact null distribution of the sum of ranks 1..n
        c = zeros(1, n*(n+1)/2 + 1); c(1) = 1;
        for k = 1:n
            c(k+1:end) = c(k+1:end) + c(1:end-k);
        end
        c = c / sum(c);
        wv = 0:numel(c)-1;
        lo = sum(c(wv <= W)); hi = sum(c(wv >= W));
        p = min(1, 2 * min(lo, hi));
    else
        mu = n*(n+1)/4;
        sig = sqrt((n*(n+1)*(2*n+1) - tieadj) / 24);
        z = (W - mu - 0.5*sign(W - mu)) / sig;
        p = erfc(abs(z) / sqrt(2));
    end
end

function [r, tieadj] = tied_ranks(a)
    [s, i] = sort(a(:));
    n = numel(s); r0 = zeros(n, 1); tieadj = 0;
    k = 1;
    while k <= n
        m = k;
        while m < n && s(m+1) == s(k), m = m + 1; end
        r0(k:m) = (k + m) / 2;
        t = m - k + 1;
        tieadj = tieadj + t*(t-1)*(t+1)/2;
        k = m + 1;
    end
    r = zeros(n, 1); r(i) = r0;
end

function q = holm(p)
    q = nan(size(p)); ok = ~isnan(p); pv = p(ok); m = numel(pv);
    [ps, i] = sort(pv);
    adj = min(1, cummax_((m - (1:m)' + 1) .* ps(:)));
    out = zeros(m, 1); out(i) = adj;
    q(ok) = out;
end

function y = cummax_(x)
    y = x;
    for k = 2:numel(x), y(k) = max(y(k-1), x(k)); end
end

function print_rows(rows, fmt)
    for k = 1:size(rows, 1)
        fprintf(fmt, rows{k, :});
    end
end

function write_csv(fname, header, data)
    fid = fopen(fname, 'w');
    fprintf(fid, '%s\n', strjoin(header, ','));
    if isnumeric(data), data = num2cell(data); end
    for k = 1:size(data, 1)
        parts = cell(1, size(data, 2));
        for j = 1:size(data, 2)
            v = data{k, j};
            if ischar(v)
                parts{j} = ['"' strrep(v, '"', '""') '"'];
            elseif islogical(v)
                parts{j} = sprintf('%d', v);
            elseif isempty(v) || (isnumeric(v) && isnan(v))
                parts{j} = '';
            else
                parts{j} = sprintf('%.10g', v);
            end
        end
        fprintf(fid, '%s\n', strjoin(parts, ','));
    end
    fclose(fid);
end

function save_fig(fig, base)
    try, print(fig, [base '.png'], '-dpng', '-r200'); catch, end
    try, print(fig, [base '.eps'], '-depsc'); catch, end
    close(fig);
end
