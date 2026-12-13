function make_figs_v4(analysis_dir, out_dir)
%MAKE_FIGS_V4  Re-create two manuscript figures from the V3 analysis CSVs.
%   make_figs_v4('analysis_V3', 'images')
%
%   dm_per_horizon_v4.eps : per-horizon DM-HLN statistic (absolute loss),
%                           HTSK vs B2, FFNN, LSTM and ridge, for PV/load/price.
%                           Source: dm_per_horizon.csv
%   rho_sweep_v4.eps      : demand-charge sweep, three panels (no dual axis).
%                           Source: rho_sweep.csv
%
%   htsk_rule_by_hour_h1.eps : mean normalized firing of each h = 1 HTSK rule
%                           by target hour, for PV/load/price.
%                           Source: htsk_rule_by_hour.csv
%
%   All CSVs are written by analyze_rerun_results_V3.m.

if nargin < 1, analysis_dir = 'analysis_V3'; end
if nargin < 2, out_dir = '.'; end
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

col  = [0.165 0.471 0.839;   % B2
        0.922 0.408 0.204;   % FFNN
        0.106 0.686 0.478;   % LSTM
        0.929 0.631 0.000];  % ridge
mk   = {'o', 's', '^', 'd'};
comp = {'fcm_vs_b2', 'fcm_vs_ffnn', 'fcm_vs_lstm', 'fcm_vs_ridge'};
lab  = {'Seasonal persistence (B2)', 'FFNN (B3)', 'LSTM (B4)', 'Ridge (B5)'};
vars = {'PV', 'Load', 'Price'};

%% ---------- Figure 1: per-horizon DM-HLN ----------
T = read_csv(fullfile(analysis_dir, 'dm_per_horizon.csv'));
fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 18.3 7.4]);
hl = gobjects(1, 4);
L = [0.075 0.395 0.715]; W = 0.255;          % axes left edges and width
for v = 1:3
    ax = axes('Parent', fig, 'Position', [L(v) 0.30 W 0.60]); hold(ax, 'on');
    for c = 1:4
        idx = strcmp(T.Variable, vars{v}) & strcmp(T.Comparison, comp{c}) & strcmp(T.Loss, 'abs');
        h = T.h(idx); d = T.DM_HLN(idx);
        [h, o] = sort(h); d = d(o);
        hl(c) = plot(ax, h, d, 'LineStyle', '-', 'Marker', mk{c}, 'MarkerSize', 3.5, 'LineWidth', 1.2, ...
            'Color', col(c,:), 'MarkerFaceColor', col(c,:), 'MarkerEdgeColor', col(c,:));
    end
    plot(ax, [1 24], [0 0], '-', 'Color', [0.6 0.6 0.6], 'LineWidth', 0.6);
    plot(ax, [1 24], [1.96 1.96], '--', 'Color', [0.33 0.33 0.33], 'LineWidth', 0.6);
    plot(ax, [1 24], [-1.96 -1.96], '--', 'Color', [0.33 0.33 0.33], 'LineWidth', 0.6);
    xlim(ax, [1 24]); set(ax, 'XTick', [1 6 12 18 24], 'FontSize', 8, 'Box', 'off');
    grid(ax, 'on'); set(ax, 'XGrid', 'off');
    title(ax, vars{v}, 'FontWeight', 'normal', 'FontSize', 9);
    xlabel(ax, 'Horizon h (h)');
    if v == 1, ylabel(ax, 'DM-HLN statistic (absolute loss)'); end
end
lg = legend(hl, lab, 'Orientation', 'horizontal', 'FontSize', 8, 'Box', 'off');
set(lg, 'Units', 'normalized', 'Position', [0.10 0.02 0.80 0.07]);   % below the x-axis labels
save_eps(fig, fullfile(out_dir, 'dm_per_horizon_v4'));

%% ---------- Figure 2: demand-charge sweep ----------
R  = read_csv(fullfile(analysis_dir, 'rho_sweep.csv'));
mo = R.rho_equiv_usd_per_kW_month;
Y  = {R.S3_saving_expost_pct, R.Peak_reduction_pct, R.Payback_BESS_only_expost_yr};
yl = {'S3 ex-post saving (%)', 'Peak reduction (%)', 'BESS-only payback (yr)'};
pn = {'(a)', '(b)', '(c)'};
blue = [0.165 0.471 0.839];
fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 18.3 6.2]);
L = [0.075 0.405 0.735]; W = 0.235;
for k = 1:3
    ax = axes('Parent', fig, 'Position', [L(k) 0.20 W 0.68]); hold(ax, 'on');
    plot(ax, mo, Y{k}, 'LineStyle', '-', 'Marker', 'o', 'Color', blue, 'MarkerFaceColor', blue, 'MarkerSize', 4, 'LineWidth', 1.4);
    yr = ylim(ax);
    plot(ax, [15 15], yr, ':', 'Color', [0.922 0.408 0.204], 'LineWidth', 0.8);   % base case
    if k == 2, plot(ax, [min(mo) max(mo)], [0 0], '-', 'Color', [0.6 0.6 0.6], 'LineWidth', 0.6); end
    if k == 3
        plot(ax, [min(mo) max(mo)], [15 15], '--', 'Color', [0.33 0.33 0.33], 'LineWidth', 0.8);
        text(ax, max(mo), 16, '15-yr service life', 'HorizontalAlignment', 'right', 'FontSize', 7.5);
    end
    ylim(ax, yr); xlim(ax, [0 max(mo)]);
    grid(ax, 'on'); set(ax, 'FontSize', 8, 'Box', 'off');
    xlabel(ax, 'Demand charge ($/kW-month)'); ylabel(ax, yl{k});
    title(ax, pn{k}, 'FontWeight', 'normal', 'FontSize', 9, 'HorizontalAlignment', 'left', ...
        'Units', 'normalized', 'Position', [0 1.02 0]);
end
save_eps(fig, fullfile(out_dir, 'rho_sweep_v4'));

%% ---------- Figure 3: HTSK rule firing by target hour (h = 1) ----------
F = read_csv(fullfile(analysis_dir, 'htsk_rule_by_hour.csv'));
rc = [0.165 0.471 0.839; 0.922 0.408 0.204; 0.106 0.686 0.478; ...
      0.929 0.631 0.000; 0.580 0.404 0.741];       % up to 5 rules
rm = {'o', 's', '^', 'd', 'v'};
fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 18.3 6.2]);
L = [0.075 0.395 0.715]; W = 0.255;
for v = 1:3
    ax = axes('Parent', fig, 'Position', [L(v) 0.20 W 0.68]); hold(ax, 'on');
    sel = strcmp(F.Variable, vars{v}) & F.h == 1;
    rules = unique(F.Rule(sel)).';
    hr = gobjects(1, numel(rules)); names = cell(1, numel(rules));
    for r = rules
        idx = sel & F.Rule == r;
        x = F.TargetHour(idx); y = F.MeanFiring(idx);
        [x, o] = sort(x); y = y(o);
        hr(r) = plot(ax, x, y, 'LineStyle', '-', 'Marker', rm{r}, 'MarkerSize', 3, 'LineWidth', 1.2, ...
            'Color', rc(r,:), 'MarkerFaceColor', rc(r,:), 'MarkerEdgeColor', rc(r,:));
        names{r} = sprintf('Rule %d', r);
    end
    xlim(ax, [0 23]); ylim(ax, [0 1]);
    set(ax, 'XTick', 0:6:23, 'FontSize', 8, 'Box', 'off'); grid(ax, 'on');
    title(ax, sprintf('%s, h = 1', vars{v}), 'FontWeight', 'normal', 'FontSize', 9);
    xlabel(ax, 'Target hour');
    if v == 1, ylabel(ax, 'Mean normalized firing'); end
    legend(ax, hr, names, 'Location', 'best', 'FontSize', 7.5, 'Box', 'off');
end
save_eps(fig, fullfile(out_dir, 'htsk_rule_by_hour_h1'));
end

%% ---------- helpers ----------
function S = read_csv(fname)
% Minimal CSV reader (header row; quoted text or numeric columns).
fid = fopen(fname, 'r'); assert(fid > 0, 'Cannot open %s', fname);
hdr = strsplit(strtrim(fgetl(fid)), ',');
raw = {};
while true
    ln = fgetl(fid); if ~ischar(ln), break; end
    if isempty(strtrim(ln)), continue; end
    raw(end+1, :) = strsplit(ln, ','); %#ok<AGROW>
end
fclose(fid);
for j = 1:numel(hdr)
    colj = strrep(raw(:, j), '"', '');
    num = str2double(colj);
    if all(~isnan(num) | strcmp(colj, 'NaN')), S.(hdr{j}) = num;
    else, S.(hdr{j}) = colj; end
end
end

function save_eps(fig, base)
set(fig, 'PaperPositionMode', 'auto');
print(fig, [base '.eps'], '-depsc', '-painters');
print(fig, [base '.png'], '-dpng', '-r200');
close(fig);
end
