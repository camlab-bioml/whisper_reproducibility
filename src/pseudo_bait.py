"""Pseudo-bait estimate of the empirical FDR (Supplementary Figs. 13 and 15)."""

import itertools
import os
import subprocess

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from src.fdr_bounds import COLORS, N_NEGATIVES, NULL_COLORS, NULL_TITLES, Q_GRID, X_MAX, fitted_null_q
from src.feature_engineering import FEATURE_COLUMNS, _bait_features, read_matrix
from src.train_and_fdr import fit

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Arial']

PSEUDO = 'PSEUDO'
POOL = ['Empty_1', 'Empty_2', 'Empty_3', 'NminiTurbo_1', 'NminiTurbo_2', 'NminiTurbo_3']
FIXED = ['EGFP_1', 'EGFP_2', 'EGFP_3']
NULLS = ['individual', 'grouped', 'permutation']
SAINT_SCORES = {'SAINTexpress': 'SaintScore', 'SAINTq': 'AvgP'}
NULL_CURVES = [(NULL_TITLES[n], n) for n in NULLS]
METHOD_CURVES = ['WHISPER', 'limma', 'SAINTq', 'SAINTexpress']
ROWS = [('all', 'All 20 pseudo-baits', None),
        ('Empty', 'Empty (3 runs)', 'Empty_1+Empty_2+Empty_3'),
        ('NminiTurbo', 'NminiTurbo (3 runs)', 'NminiTurbo_1+NminiTurbo_2+NminiTurbo_3')]
N_BOOT = 2000
SEED = 0
FDP_ZERO = 4e-5
LIMMA_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pseudo_bait_limma.R')


def splits():
    return [list(s) for s in itertools.combinations(POOL, 3)]


def _global_cv(df):
    values = df.drop(columns='Protein').astype(float).to_numpy()
    means, sds = values.mean(axis=1), values.std(axis=1)
    return dict(zip(df['Protein'], np.where(means > 0, sds / np.where(means > 0, means, 1), 0)))


def run_whisper(cfg, out_dir):
    dep = pd.read_csv(cfg['scores'])
    scored, model, scaler, y = fit(pd.read_csv(cfg['features']), cfg['initial_positives'],
                                   N_NEGATIVES, n_jobs=-1)
    m = dep.merge(scored[['Bait', 'Prey', 'predicted_probability']], on=['Bait', 'Prey'],
                  suffixes=('_dep', ''))
    if len(m) != len(dep) or (m['predicted_probability_dep']
                              - m['predicted_probability']).abs().max() > 1e-3:
        raise SystemExit('The refit does not reproduce the deposited run.')
    qs = fitted_null_q(scored, model, scaler, y, cfg['initial_positives'], NULLS[1:])
    qs['FDR_individual'] = scored[['Bait', 'Prey']].merge(
        dep[['Bait', 'Prey', 'FDR']], on=['Bait', 'Prey'], how='left')['FDR'].to_numpy()

    elig = ~scored['is_inert'].to_numpy()
    probs = scored['predicted_probability'].to_numpy()
    cut, real = {}, {}
    for null in NULLS:
        qv = qs[f'FDR_{null}'].to_numpy()
        tol = 1e-12 if null == 'individual' else 0
        for q in Q_GRID:
            called = probs[elig & (qv <= q + tol)]
            cut[null, q] = called.min() if len(called) else np.inf
            real[null, q] = int((qv <= q + tol).sum())

    intensity = read_matrix(cfg['input_file'])
    gcv = _global_cv(intensity)
    cols = [f'{PSEUDO}_{k + 1}' for k in range(3)]
    rows = []
    for i, pr in enumerate(splits()):
        bg = FIXED + [c for c in POOL if c not in pr]
        table = intensity[['Protein'] + bg].copy()
        for c, run in zip(cols, pr):
            table[c] = intensity[run]
        pf = _bait_features(table, PSEUDO, cols, bg, ['Protein'], 'protein',
                            cfg['labelling_enzyme'], {}, gcv)
        pf = pf[~pf['is_inert'].to_numpy()]
        s = model.predict_proba(scaler.transform(pf[FEATURE_COLUMNS].values))[:, 1]
        for null in NULLS:
            for q in Q_GRID:
                rows.append(dict(null=null, split=i, pseudo_runs='+'.join(pr), nominal_q=q,
                                 threshold=cut[null, q], real_calls=real[null, q],
                                 pseudo_calls=int((s >= cut[null, q]).sum())))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'whisper_calls_by_split.csv'), index=False)


def run_limma(cfg, out_dir):
    subprocess.run(['Rscript', LIMMA_SCRIPT, cfg['input_file'], cfg['methods']['limma'],
                    out_dir], check=True)


def run_saint(cfg, out_dir):
    for method, col in SAINT_SCORES.items():
        main_run = pd.read_csv(cfg['methods'][method.lower()], sep='\t')
        pseudo = pd.read_csv(cfg['pseudo_bait'][method.lower()], sep='\t')
        rows = []
        for i, pr in enumerate(splits()):
            ps = pseudo.loc[pseudo['round'] == i + 1, col].to_numpy(float)
            for q in Q_GRID:
                called = main_run[main_run['BFDR'] <= q]
                thr = called[col].min() if len(called) else np.inf
                rows.append(dict(split=i, pseudo_runs='+'.join(pr), nominal_q=q, threshold=thr,
                                 real_calls=len(called), pseudo_calls=int((ps >= thr).sum())))
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'{method.lower()}_calls_by_split.csv'),
                                  index=False)


def _weights():
    rng = np.random.default_rng(SEED)
    member = np.array([[POOL.index(c) for c in s] for s in splits()])
    weights = []
    for _ in range(N_BOOT):
        cnt = np.bincount(rng.integers(0, len(POOL), len(POOL)), minlength=len(POOL))
        w = cnt[member].prod(axis=1)
        if w.sum() > 0:
            weights.append(w / w.sum())
    return np.array(weights)


def _fdp_table(calls, curve, n_baits):
    out = (calls.groupby('nominal_q')
           .agg(real_calls=('real_calls', 'first'),
                mean_pseudo_calls=('pseudo_calls', 'mean'),
                n_pseudo_baits=('split', 'nunique'))
           .reset_index())
    out['FDP'] = np.where(out['real_calls'] > 0,
                          out['mean_pseudo_calls'] * n_baits / out['real_calls'].clip(lower=1),
                          np.nan)
    out.insert(0, 'curve', curve)
    return out


def fdp_tables(calls_by_curve, n_baits):
    weights = _weights()
    parts = []
    for key, _label, runs in ROWS:
        for curve, calls in calls_by_curve.items():
            c = calls.assign(nominal_q=calls['nominal_q'].round(3))
            if runs is not None:
                c = c[c['pseudo_runs'] == runs]
            t = _fdp_table(c, curve, n_baits).assign(pseudo_set=key, FDP_lo=np.nan,
                                                     FDP_hi=np.nan)
            if key == 'all':
                pc = c.pivot(index='split', columns='nominal_q', values='pseudo_calls')
                boot = weights @ pc.to_numpy()
                r = t.set_index('nominal_q').loc[pc.columns, 'real_calls'].to_numpy()
                scale = np.where(r > 0, n_baits / np.maximum(r, 1), np.nan)
                t['FDP_lo'] = np.percentile(boot, 2.5, axis=0) * scale
                t['FDP_hi'] = np.percentile(boot, 97.5, axis=0) * scale
            parts.append(t)
    return pd.concat(parts, ignore_index=True)


def plot_grid(res, curves, colors, title, out_pdf, per_row=None):
    res = res[res['nominal_q'] <= X_MAX + 1e-12]
    fdp_top = max(X_MAX, float(np.nanmax(res[['FDP', 'FDP_hi']].to_numpy())) * 1.05)
    hits_top = res['real_calls'].max() * 1.05
    per_row = per_row or len(curves)
    sub = (len(curves) + per_row - 1) // per_row
    fig, axes = plt.subplots(sub * len(ROWS), 3 * per_row,
                             figsize=(8.1 * per_row, 3.2 * sub * len(ROWS)), squeeze=False)
    for i, (key, row_label, _runs) in enumerate(ROWS):
        rr = res[res['pseudo_set'] == key]
        for j, curve in enumerate(curves):
            row, c0 = i * sub + j // per_row, 3 * (j % per_row)
            ax, ax2, ax3 = axes[row][c0], axes[row][c0 + 1], axes[row][c0 + 2]
            r = rr[rr['curve'] == curve]
            col = colors[curve]
            ax.plot([0, X_MAX], [0, X_MAX], color='#8a8a85', linestyle=(0, (4, 3)), linewidth=1)
            if key == 'all':
                ax.fill_between(r['nominal_q'], r['FDP_lo'], r['FDP_hi'], color=col, alpha=0.15,
                                linewidth=0)
            ax.plot(r['nominal_q'], r['FDP'], color=col, linewidth=2)
            ax.set_ylim(0, fdp_top)
            ax.set_ylabel('Empirical FDR', fontsize=12)
            ax2.plot(r['nominal_q'], r['real_calls'], color=col, linewidth=2)
            ax2.set_ylim(0, hits_top)
            ax2.set_ylabel('Number of hits', fontsize=12)
            for a in (ax, ax2):
                a.set_xlim(0, X_MAX)
                a.set_xticks([0, 0.05, 0.1])
                a.set_xlabel('Nominal FDR', fontsize=12)
            fdp = r['FDP'].where(~(r['FDP'] <= 0), FDP_ZERO)
            ax3.plot(fdp, r['real_calls'], color=col, linewidth=2)
            ax3.set_xscale('log')
            ax3.set_xlim(FDP_ZERO / 1.6, 0.3)
            ax3.set_xticks([FDP_ZERO, 1e-3, 1e-2, 1e-1])
            ax3.set_xticklabels(['0', r'$10^{-3}$', r'$10^{-2}$', r'$10^{-1}$'])
            ax3.minorticks_off()
            ax3.set_ylim(0, hits_top)
            ax3.set_xlabel('Empirical FDR', fontsize=12)
            ax3.set_ylabel('Number of hits', fontsize=12)
            for a in (ax, ax2, ax3):
                a.set_title(curve, fontsize=11, fontweight='normal', fontstyle='normal')
                a.tick_params(labelsize=10.5)
                for side in ('top', 'right'):
                    a.spines[side].set_visible(False)
        axes[i * sub][0].annotate(row_label, xy=(-0.62, 0.5), xycoords='axes fraction',
                                  rotation=90, ha='center', va='center', fontsize=12)
    label = ('Empirical FDR (top row: mean of 20 pseudo-baits, 95% interval)' if sub == 1 else
             'Empirical FDR (all 20 pseudo-baits: mean, 95% interval)')
    handles = [Line2D([], [], color='#8a8a85', linestyle=(0, (4, 3)), linewidth=1,
                      label='Nominal'),
               Line2D([], [], color='#555555', linewidth=2, label=label)]
    fig.legend(handles=handles, ncol=2, frameon=False, fontsize=9, loc='lower center',
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, fontsize=13, fontweight='normal', fontstyle='normal')
    fig.tight_layout(rect=[0.035, 0.03, 1, 0.98 if sub > 1 else 1])
    fig.savefig(out_pdf, dpi=300, bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)


def run(cfg):
    out_dir = os.path.join(cfg['results_dir'], 'pseudo_bait')
    os.makedirs(out_dir, exist_ok=True)
    run_whisper(cfg, out_dir)
    run_limma(cfg, out_dir)
    run_saint(cfg, out_dir)

    w = pd.read_csv(os.path.join(out_dir, 'whisper_calls_by_split.csv'))
    calls = {c: w[w['null'] == n] for c, n in NULL_CURVES}
    calls['WHISPER'] = w[w['null'] == 'individual']
    for m in ('limma', 'SAINTq', 'SAINTexpress'):
        calls[m] = pd.read_csv(os.path.join(out_dir, f'{m.lower()}_calls_by_split.csv'))
    res = fdp_tables(calls, len(cfg['baits']))
    res.to_csv(os.path.join(out_dir, 'pseudo_bait_fdp.csv'), index=False)

    title = f"{cfg['dataset']}, pseudo-baits"
    plot_grid(res, [c for c, _n in NULL_CURVES], {c: NULL_COLORS[n] for c, n in NULL_CURVES},
              title, os.path.join(out_dir, 'pseudo_bait_fdp_nulls.pdf'))
    plot_grid(res, METHOD_CURVES, {m: COLORS[m] for m in METHOD_CURVES}, title,
              os.path.join(out_dir, 'pseudo_bait_fdp_methods.pdf'), per_row=2)
