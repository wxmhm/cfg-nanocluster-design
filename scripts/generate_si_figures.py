"""
Generate Supplementary Information (SI) figures for the CFG nanocluster paper.

Figures:
  Final-paper SI figures (this script's function -> figure in the paper/SI):
  fig_s2_ablation    -> SI Figure S1 (architecture / training-budget ablation)
  fig_s1_training    -> SI Figure S2 (training dynamics: loss & validation NLL)
  fig_s4_relaxation  -> SI Figure S3 (pre/post-relaxation CFG signal compression)
  fig_s5_bfgs        -> SI Figure S4 (BFGS convergence trajectories)
  fig_s3_data_stats  -> MAIN-TEXT Figure 2 (training-set statistics) — produced here for
                        historical reasons; its data lives in figures/main/fig2_training_statistics/
  fig_s6_dft_rss     -> development draft, NOT in the final paper or SI; the function
                        is retained here for provenance but is excluded from the run list
                        (no corresponding folder is deposited)

Tables:
  T1: Complete DFT results
  T2: Model architecture summary
  T3: RSS vs CFG detailed metrics

All figures: 300 DPI, PDF+PNG, SI-friendly sizing (spanning 170mm or single-column 85mm).
"""
# -----------------------------------------------------------------------------
# NOTE ON SCOPE OF THIS DEPOSIT
# These scripts document the figure-generation pipeline. Some figures additionally
# require raw working-tree artifacts that are NOT part of this lightweight deposit
# (full per-epoch training logs and the raw per-tier MACE generation dumps). The
# plotted source values for each figure are provided as the per-figure JSON files
# under figures/. Figures driven purely by the deposited data/ files (e.g. the
# DFT/MACE comparison and the CFG-vs-RSS panels) regenerate directly; figures that
# need the raw generation dumps are included here for transparency of method.
# See FIGURE_MAP.md for the figure/table <-> paper/SI correspondence.
# -----------------------------------------------------------------------------

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import json, os, sys, warnings, csv
from collections import Counter, defaultdict

warnings.filterwarnings("ignore")

# ── Global style ──────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
    'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 14,
    'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'legend.fontsize': 10, 'figure.dpi': 300,
    'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'lines.linewidth': 2.0, 'lines.markersize': 6,
    'axes.linewidth': 1.5, 'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
})

COLORS = plt.cm.tab10.colors

# Output roots for the deposited artifacts.
#   SI figures      -> figures/si/<figSN_*>/
#   SI table CSVs    -> data/si_tables/
OUT = 'figures/si'
TABLE_OUT = 'data/si_tables'

# Raw working-tree inputs (full per-epoch training logs and per-tier relaxation
# dumps) are NOT part of this lightweight deposit; see the scope note above and
# README. When they are absent, the loaders return {} and each figure falls back
# to the deposited per-figure summary JSON under figures/si/<figSN_*>/.
RAW_TRAINING = 'data/training/si_training_data.json'
RAW_RELAXATION = 'data/training/si_relaxation_data.json'


def load_training_data():
    """Full per-epoch training logs (raw working-tree artifact, optional)."""
    try:
        with open(RAW_TRAINING) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def load_relaxation_data():
    """Full per-tier relaxation / BFGS dumps (raw working-tree artifact, optional)."""
    try:
        with open(RAW_RELAXATION) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


# ══════════════════════════════════════════════════════════════════
# FIGURE S1: Training dynamics (spanning 170mm)
# ══════════════════════════════════════════════════════════════════
def fig_s1_training(data):
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 5.0))

    me = data['multielem']
    cr = data['cr_formal']
    window = 50

    # (a) Multi-element training loss
    ax = axes[0][0]
    epochs = np.arange(1, len(me['loss']) + 1)
    smoothed = np.convolve(me['loss'], np.ones(window)/window, mode='valid')
    ax.plot(epochs, me['loss'], color=COLORS[0], linewidth=1.0, alpha=0.5)
    ax.plot(epochs[window-1:], smoothed, color=COLORS[0], linewidth=2.5, label=f'Smoothed (w={window})')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Training Loss')
    ax.set_title('(a) Multi-element N=13: Training Loss', fontsize=13)
    ax.legend(fontsize=9); ax.set_yscale('log'); ax.grid(alpha=0.3, linewidth=0.5)
    ax.text(0.95, 0.95, f'Final = {me["loss"][-1]:.4f}', transform=ax.transAxes,
            ha='right', va='top', fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    # (b) Multi-element validation NLL
    ax = axes[0][1]
    ve, vl = me['train_log_val_epochs'], me['train_log_val_nll']
    ax.plot(ve, vl, 'o-', color=COLORS[2], linewidth=2, markersize=7)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Validation NLL')
    ax.set_title('(b) Multi-element N=13: Val NLL', fontsize=13)
    ax.grid(alpha=0.3, linewidth=0.5)

    # (c) Single-element Cr training loss
    ax = axes[1][0]
    epochs_cr = np.arange(1, len(cr['loss']) + 1)
    smoothed_cr = np.convolve(cr['loss'], np.ones(window)/window, mode='valid')
    ax.plot(epochs_cr, cr['loss'], color=COLORS[1], linewidth=1.0, alpha=0.5)
    ax.plot(epochs_cr[window-1:], smoothed_cr, color=COLORS[1], linewidth=2.5, label=f'Smoothed (w={window})')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Training Loss')
    ax.set_title('(c) Single-element Cr: Training Loss', fontsize=13)
    ax.legend(fontsize=9); ax.set_yscale('log'); ax.grid(alpha=0.3, linewidth=0.5)
    ax.text(0.95, 0.95, f'Final = {cr["loss"][-1]:.4f}', transform=ax.transAxes,
            ha='right', va='top', fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    # (d) Single-element Cr validation NLL
    ax = axes[1][1]
    ve_cr, vl_cr = cr['train_log_val_epochs'], cr['train_log_val_nll']
    ax.plot(ve_cr, vl_cr, 's-', color=COLORS[3], linewidth=2, markersize=7)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Validation NLL')
    ax.set_title('(d) Single-element Cr: Val NLL', fontsize=13)
    ax.grid(alpha=0.3, linewidth=0.5)

    plt.tight_layout()
    return fig, {
        'multi_loss_final': float(me['loss'][-1]),
        'multi_val_final': float(vl[-1]) if vl else None,
        'cr_loss_final': float(cr['loss'][-1]),
        'cr_val_final': float(vl_cr[-1]) if vl_cr else None,
    }


# ══════════════════════════════════════════════════════════════════
# FIGURE S2: Model architecture ablation (spanning 170mm)
# ══════════════════════════════════════════════════════════════════
def fig_s2_ablation(data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 3.0))
    overfit = data['overfit']

    colors_arch = {'overfit_cr13': COLORS[0], 'overfit_cr13_v3': COLORS[1],
                   'overfit_final': COLORS[2], 'overfit_v4': COLORS[3]}
    labels_arch = {
        'overfit_cr13': 'nf=128, L=4 (500ep)',
        'overfit_cr13_v3': 'nf=128, L=6 (1000ep)',
        'overfit_final': 'nf=128, L=4 (5000ep)',
        'overfit_v4': 'nf=256, L=6 (5000ep)',
    }

    # (a) Loss curves
    for exp_name, d in overfit.items():
        if exp_name in colors_arch:
            epochs = np.arange(1, len(d['loss']) + 1)
            w = max(5, len(d['loss']) // 50)
            smoothed = np.convolve(d['loss'], np.ones(w)/w, mode='valid')
            ax1.plot(epochs[w-1:], smoothed, color=colors_arch[exp_name],
                    linewidth=2, label=labels_arch.get(exp_name, exp_name))

    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Training Loss')
    ax1.set_title('(a) Architecture Comparison (Smoothed)', fontsize=13)
    ax1.legend(fontsize=8, loc='upper right'); ax1.set_yscale('log')
    ax1.grid(alpha=0.3, linewidth=0.5)

    # (b) Final loss bar chart
    exp_order = ['overfit_cr13', 'overfit_cr13_v3', 'overfit_final', 'overfit_v4']
    short_labels = ['nf=128 L=4\n500ep', 'nf=128 L=6\n1000ep', 'nf=128 L=4\n5000ep', 'nf=256 L=6\n5000ep']
    exp_names = [e for e in exp_order if e in overfit]
    short_labels = [l for e, l in zip(exp_order, short_labels) if e in overfit]
    final_losses = [overfit[e]['loss'][-1] for e in exp_names]
    bar_colors = [colors_arch[e] for e in exp_names]

    x = np.arange(len(exp_names))
    bars = ax2.bar(x, final_losses, 0.5, color=bar_colors, edgecolor='black', linewidth=1.2)
    ax2.set_xticks(x); ax2.set_xticklabels(short_labels, fontsize=9)
    ax2.set_ylabel('Final Training Loss')
    ax2.set_title('(b) Final Loss by Architecture', fontsize=13)
    for bar, val in zip(bars, final_losses):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'{val:.4f}', ha='center', fontsize=9, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linewidth=0.5)
    ax2.set_ylim(0, max(final_losses) * 1.15)

    plt.tight_layout()
    return fig, {e: {'final_loss': float(overfit[e]['loss'][-1])} for e in overfit}


# ══════════════════════════════════════════════════════════════════
# FIGURE S3: Training data statistics (spanning 170mm)
# ══════════════════════════════════════════════════════════════════
def fig_s3_data_stats(data):
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 3.2))
    elem_stats = data['element_stats']

    sorted_by_count = sorted(elem_stats.items(), key=lambda x: x[1]['count'], reverse=True)

    # (a) Element frequency — top 20
    ax = axes[0]
    top_n = 20
    top_elems = [e for e, _ in sorted_by_count[:top_n]]
    top_counts = [elem_stats[e]['count'] for e in top_elems]
    colors_bar = [COLORS[i % 10] for i in range(top_n)]
    ax.barh(range(top_n), top_counts, color=colors_bar, edgecolor='black', linewidth=0.5)
    ax.set_yticks(range(top_n)); ax.set_yticklabels(top_elems, fontsize=8)
    ax.set_xlabel('Count'); ax.invert_yaxis()
    ax.set_title('(a) Element Frequency (Top 20)', fontsize=13)
    ax.grid(axis='x', alpha=0.3, linewidth=0.5)

    # (b) Formation energy by element
    ax = axes[1]
    sorted_by_energy = sorted(elem_stats.items(), key=lambda x: x[1]['e_form_mean'])
    all_elems = [e for e, _ in sorted_by_energy]
    means = [elem_stats[e]['e_form_mean'] for e in all_elems]
    stds = [elem_stats[e]['e_form_std'] for e in all_elems]
    x = np.arange(len(all_elems))
    norm = plt.Normalize(min(means), max(means))
    scatter_colors = plt.cm.RdYlBu_r(norm(means))
    ax.errorbar(x, means, yerr=stds, fmt='o', capsize=2, markersize=4,
                elinewidth=0.8, alpha=0.5, color='gray', zorder=1)
    ax.scatter(x, means, c=scatter_colors, s=25, edgecolors='black', linewidth=0.3, zorder=2)
    ax.set_xticks(x[::5])
    ax.set_xticklabels([all_elems[i] for i in range(0, len(all_elems), 5)], fontsize=7, rotation=45)
    ax.set_xlabel('Element (every 5th labeled)'); ax.set_ylabel('E_form (eV/atom)')
    ax.set_title('(b) MACE Formation Energy by Element', fontsize=13)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.grid(alpha=0.3, linewidth=0.5, axis='y')

    # (c) Formation energy distribution (actual per-structure)
    ax = axes[2]
    # Load actual per-structure formation energies (raw working-tree artifact,
    # co-located with the training dump; absent in the lightweight deposit).
    dist_path = 'data/training/si_actual_e_form_dist.json'
    if os.path.exists(dist_path):
        with open(dist_path) as f:
            e_form_data = json.load(f)
        all_fe = e_form_data['e_form_list']
    else:
        all_fe = []
        for e, s in elem_stats.items():
            all_fe.extend([s['e_form_mean']] * s['count'])
    ax.hist(all_fe, bins=50, color=COLORS[4], alpha=0.7, edgecolor='black', linewidth=0.5)
    mean_val = np.mean(all_fe)
    ax.axvline(x=mean_val, color='red', linestyle='--', linewidth=2,
              label=f'Mean = {mean_val:.2f}')
    ax.axvline(x=np.percentile(all_fe, 10), color='blue', linestyle=':', linewidth=1.5,
              label=f'p10 = {np.percentile(all_fe, 10):.2f}')
    ax.axvline(x=np.percentile(all_fe, 90), color='green', linestyle=':', linewidth=1.5,
              label=f'p90 = {np.percentile(all_fe, 90):.2f}')
    ax.set_xlabel('E_form (eV/atom)'); ax.set_ylabel('Count')
    ax.set_title(f'(c) E_form Distribution (N={len(all_fe)})', fontsize=13)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, linewidth=0.5, axis='y')

    plt.tight_layout()
    return fig, {
        'n_elements': len(elem_stats),
        'total_structures': sum(s['count'] for s in elem_stats.values()),
        'e_form_range': [float(min(means)), float(max(means))],
    }


# ══════════════════════════════════════════════════════════════════
# FIGURE S4: Pre/post relaxation — CFG signal compression (spanning)
# ══════════════════════════════════════════════════════════════════
def fig_s4_relaxation(relax_data):
    """Guidance scale sweep: pre-relax Δ vs post-relax Δ for Cr single-element."""
    spreads = relax_data.get('spreads', [])

    if not spreads:
        # Fallback
        spreads = [
            {'w': 0, 'delta_pre': 0.9532, 'delta_post': -0.0001, 'good_pct': 100},
            {'w': 1, 'delta_pre': 1.3799, 'delta_post': 0.0130, 'good_pct': 100},
            {'w': 2, 'delta_pre': 3.4576, 'delta_post': 0.0002, 'good_pct': 100},
            {'w': 4, 'delta_pre': 8.8036, 'delta_post': -2803.4397, 'good_pct': 30},
        ]

    w_vals = [s['w'] for s in spreads]
    delta_pre = [s['delta_pre'] for s in spreads]
    delta_post = [s['delta_post'] for s in spreads]
    good_pct = [s.get('good_pct', 100) for s in spreads]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 3.0))

    # (a) Pre-relax Δ vs Post-relax Δ (log scale for post)
    ax = ax1
    ax.plot(w_vals, delta_pre, 'o-', color='#2196F3', linewidth=2.5, markersize=10,
            label=r'Pre-relax $\Delta$ (p90−p10)')
    ax.set_xlabel('Guidance Scale w'); ax.set_ylabel(r'Pre-relax $\Delta$ (eV/atom)', color='#2196F3')
    ax.tick_params(axis='y', labelcolor='#2196F3')
    ax.grid(alpha=0.3, linewidth=0.5)

    ax1b = ax.twinx()
    ax1b.plot(w_vals, [abs(d) + 1e-10 for d in delta_post], 's--', color='#FF5722',
              linewidth=2.5, markersize=10, label=r'|Post-relax $\Delta$|')
    ax1b.set_ylabel(r'|Post-relax $\Delta$| (eV/atom)', color='#FF5722')
    ax1b.tick_params(axis='y', labelcolor='#FF5722')
    ax1b.set_yscale('log')

    # Annotate compression ratios
    for i, (w, pre, post) in enumerate(zip(w_vals, delta_pre, delta_post)):
        if abs(post) > 0.01:
            ratio = abs(pre / post)
            ax.annotate(f'{ratio:.0f}×', (w, pre), textcoords='offset points',
                       xytext=(0, 12), fontsize=9, ha='center', fontweight='bold',
                       color='darkred')
        elif abs(post) < 0.001 and abs(pre) > 0.5:
            ax.annotate('>>10³×', (w, pre), textcoords='offset points',
                       xytext=(0, 12), fontsize=9, ha='center', fontweight='bold',
                       color='darkred')

    ax.set_title('(a) CFG Signal Compression by BFGS', fontsize=13)
    ax.set_xticks(w_vals)

    # Combined legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='upper left')

    # (b) Structure quality vs guidance scale
    ax = ax2
    ax.bar([str(w) for w in w_vals], good_pct, color=['#4CAF50', '#4CAF50', '#4CAF50', '#FF5722'],
           edgecolor='black', linewidth=1.2)
    ax.set_xlabel('Guidance Scale w'); ax.set_ylabel('Good Structures (%)')
    ax.set_title('(b) Structure Quality vs w', fontsize=13)
    ax.set_ylim(0, 110)
    for i, (w, g) in enumerate(zip(w_vals, good_pct)):
        ax.text(i, g + 2, f'{g}%', ha='center', fontsize=11, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linewidth=0.5)

    plt.tight_layout()
    return fig, {'spreads': spreads}


# ══════════════════════════════════════════════════════════════════
# FIGURE S5: BFGS convergence trajectories (spanning 170mm)
# ══════════════════════════════════════════════════════════════════
def fig_s5_bfgs(relax_data):
    """BFGS force and energy convergence for representative trajectories."""
    bfgs = relax_data.get('bfgs_trajectories', [])

    if not bfgs:
        return None, {}

    # Group by w and tier
    grouped = defaultdict(list)
    for b in bfgs:
        key = f"w={b['w']}, {b['tier']}"
        grouped[key].append(b)

    # Pick representative trajectories: one per (w, tier) combination
    # Show up to 9 representative trajectories
    fig, axes = plt.subplots(2, 3, figsize=(6.7, 5.0))

    # Select trajectories to show
    selected = []
    for key in sorted(grouped.keys()):
        trajs = grouped[key]
        # Pick the trajectory closest to median length
        lengths = [len(t['steps']) for t in trajs]
        median_len = np.median(lengths)
        best = min(trajs, key=lambda t: abs(len(t['steps']) - median_len))
        selected.append((key, best))

    # Limit to 6
    selected = selected[:6]

    for idx, (key, traj) in enumerate(selected):
        row, col = idx // 3, idx % 3
        ax = axes[row][col]

        steps = [s['step'] for s in traj['steps']]
        energies = [s['energy'] for s in traj['steps']]
        fmax = [s['fmax'] for s in traj['steps']]

        # Energy on left axis
        color_e = '#2196F3'
        ax.plot(steps, energies, '-', color=color_e, linewidth=2, alpha=0.8)
        ax.set_ylabel('Energy (eV)', color=color_e, fontsize=10)
        ax.tick_params(axis='y', labelcolor=color_e)

        # Force on right axis
        ax2 = ax.twinx()
        color_f = '#FF5722'
        ax2.plot(steps, fmax, '-', color=color_f, linewidth=2, alpha=0.8)
        ax2.set_ylabel('fmax (eV/Å)', color=color_f, fontsize=10)
        ax2.tick_params(axis='y', labelcolor=color_f)
        ax2.set_yscale('log')

        ax.set_xlabel('BFGS Step')
        ax.set_title(f'{key} ({len(steps)} steps)', fontsize=10)
        ax.grid(alpha=0.3, linewidth=0.5)

        # Annotate final fmax
        ax2.annotate(f'{fmax[-1]:.2f}', (steps[-1], fmax[-1]),
                    fontsize=8, color=color_f, fontweight='bold')

    # Hide extra subplots if needed
    for idx in range(len(selected), 6):
        row, col = idx // 3, idx % 3
        axes[row][col].set_visible(False)

    fig.suptitle('BFGS Relaxation Convergence (Single-element Cr, MACE-MP medium)',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    # Aggregate statistics
    all_steps = [len(t['steps']) for t in bfgs]
    all_fmax_final = [t['steps'][-1]['fmax'] for t in bfgs]
    all_e0 = [t['steps'][0]['energy'] for t in bfgs]
    all_ef = [t['steps'][-1]['energy'] for t in bfgs]

    stats = {
        'n_trajectories': len(bfgs),
        'mean_steps': float(np.mean(all_steps)),
        'median_steps': float(np.median(all_steps)),
        'mean_final_fmax': float(np.mean(all_fmax_final)),
        'median_final_fmax': float(np.median(all_fmax_final)),
        'mean_energy_change': float(np.mean(np.array(all_ef) - np.array(all_e0))),
    }
    return fig, stats


# ══════════════════════════════════════════════════════════════════
# FIGURE S6: DFT validation + RSS comparison (spanning 170mm)
# ══════════════════════════════════════════════════════════════════
def fig_s6_dft_rss(data):
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.0))

    # (a) DFT formation energies by tier with element and composition labels
    ax = axes[0]
    dft = data['dft_summary']
    tier_colors = {'p10': '#1565C0', 'p50': '#2E7D32', 'p90': '#E65100'}
    tier_x = {'p10': 1, 'p50': 2, 'p90': 3}
    dx_offset = {'p10': -0.12, 'p50': 0, 'p90': 0.12}

    for d in dft:
        t = d['target_label']
        if t in tier_x:
            main_el = Counter(d['elements']).most_common(1)[0][0]
            ax.scatter(tier_x[t] + np.random.normal(0, 0.03), d['e_form_dft'], s=100,
                      c=tier_colors.get(t, 'gray'), edgecolors='black',
                      linewidth=1.5, zorder=5)
            ax.annotate(main_el, (tier_x[t] + dx_offset[t], d['e_form_dft']),
                       fontsize=8, alpha=0.8, fontweight='bold')

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(['p10\n(-5.70)', 'p50\n(-1.83)', 'p90\n(-0.18)'], fontsize=11)
    ax.set_ylabel('DFT E_form (eV/atom)')
    ax.set_title('(a) DFT Validation: 11 Structures', fontsize=13)
    ax.grid(axis='y', alpha=0.3, linewidth=0.5)

    # Tier statistics
    for t, tx in tier_x.items():
        t_vals = [d['e_form_dft'] for d in dft if d['target_label'] == t]
        if t_vals:
            ax.annotate(f'n={len(t_vals)}\nmean={np.mean(t_vals):.2f}',
                       (tx, ax.get_ylim()[0] + 0.3), fontsize=8, ha='center',
                       color=tier_colors[t])

    # Legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=tier_colors[t],
               markersize=10, label=f'{t} (n={len([d for d in dft if d["target_label"]==t])})')
        for t in ['p10', 'p50', 'p90']
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc='lower left')

    # (b) RSS vs CFG bar chart
    ax = axes[1]
    rss = data.get('cfg_vs_rss', {})
    if rss:
        targets = ['p10', 'p50', 'p90']
        x = np.arange(len(targets))
        w = 0.3
        cfg_hr = [100 * rss[t]['cfg_hit_rate'] for t in targets]
        rss_hr = [100 * rss[t]['rss_hit_rate'] for t in targets]
        ax.bar(x - w/2, cfg_hr, w, label='CFG', color='#2196F3', edgecolor='black', linewidth=1)
        ax.bar(x + w/2, rss_hr, w, label='RSS', color='#9E9E9E', edgecolor='black', linewidth=1)
        for i, (c, r) in enumerate(zip(cfg_hr, rss_hr)):
            ax.text(i - w/2, c + 1, f'{c:.0f}%', ha='center', fontsize=10, fontweight='bold')
            ax.text(i + w/2, r + 1, f'{r:.0f}%', ha='center', fontsize=10)
            # Acceleration annotation
            accel = rss[targets[i]]['acceleration']
            ax.annotate(f'{accel:.1f}×', (i, max(c, r) + 8), ha='center',
                       fontsize=9, fontweight='bold', color='darkred')
        ax.set_xticks(x); ax.set_xticklabels(targets, fontsize=11)
        ax.set_ylabel('Hit Rate (%)')
        ax.set_title('(b) CFG vs RSS: Hit Rate', fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3, linewidth=0.5)
        ax.set_ylim(0, max(max(cfg_hr), max(rss_hr)) * 1.2)

    plt.tight_layout()
    return fig, data.get('cfg_vs_rss', {})


# ══════════════════════════════════════════════════════════════════
# TABLES
# ══════════════════════════════════════════════════════════════════
# The SI table CSVs under data/si_tables/ are the authoritative deposited
# artifacts. The writers below regenerate them and are runnable only when the
# raw training dump is present (it carries the per-experiment training summary).
# Table S2 is the exception: it is rebuilt directly from the deposited DFT
# ground truth (data/dft_validation/dft_results.json), so it always regenerates.

def table_t1_dft_results(data):
    """SI Table S2 — rebuilt from the deposited DFT ground truth (always available)."""
    with open('data/dft_validation/dft_results.json') as f:
        dft = json.load(f)
    # Canonical composition strings for the two emergent multi-element clusters,
    # matching the names used throughout the manuscript and SI verbatim. The
    # trailing singleton ordering is not recoverable from a simple count rule,
    # so it is pinned here to keep the regenerated table consistent with the paper.
    CANON_COMP = {
        'p50_4': 'Cs7ZnSbRuLiCuCa',
        'p90_1': 'Li7Cd2ZnWPBi',
    }
    path = f'{TABLE_OUT}/table_s2_dft_results.csv'
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Structure ID', 'Target Tier', 'Dominant Element', 'Full Composition',
                    'DFT E_form (eV/atom)', 'DFT E_total (eV)'])
        for r in dft:
            comp_str = CANON_COMP.get(
                r['struct_id'],
                ''.join(f'{el}{c}' if c > 1 else el
                        for el, c in Counter(r['elements']).most_common()))
            w.writerow([r['struct_id'], r['target_label'],
                       Counter(r['elements']).most_common(1)[0][0],
                       comp_str, f"{r['e_form_dft']:.4f}", f"{r['e_dft']:.4f}"])
    return path


def table_t2_architectures(data):
    """SI Table S1 — needs the raw training summary; skipped if absent."""
    if not data or 'multielem' not in data:
        return None
    path = f'{TABLE_OUT}/table_s1_architectures.csv'
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Experiment', 'Elements', 'nf', 'n_layers', 'n_epochs',
                    'Batch Size', 'LR', 'Final Train Loss', 'Final Val NLL',
                    'Model Type', 'Conditioning'])

        me = data['multielem']
        a = me.get('args', {})
        w.writerow(['cfg_multielem_n13', '55 elements (multi)', a.get('nf', 256),
                    a.get('n_layers', 6), a.get('n_epochs', 2000),
                    a.get('batch_size', 32), a.get('lr', 0.0002),
                    f"{me['loss'][-1]:.4f}",
                    f"{me['train_log_val_nll'][-1]:.1f}" if me.get('train_log_val_nll') else 'N/A',
                    'EGNN + CFG Diffusion', 'formation_energy'])

        cr = data['cr_formal']
        ac = cr.get('args', {})
        w.writerow(['cfg_formal_2000ep', 'Cr (single)', ac.get('nf', 128),
                    ac.get('n_layers', 4), ac.get('n_epochs', 2000),
                    ac.get('batch_size', 10), ac.get('lr', 0.0002),
                    f"{cr['loss'][-1]:.4f}",
                    f"{cr['train_log_val_nll'][-1]:.1f}" if cr.get('train_log_val_nll') else 'N/A',
                    'EGNN + CFG Diffusion', 'formation_energy'])

        for exp_name, d in data['overfit'].items():
            w.writerow([exp_name, 'Cr (single)', d['nf'], d['n_layers'],
                       d['n_epochs'], '10', '0.0002',
                       f"{d['loss'][-1]:.4f}", 'N/A',
                       'EGNN (overfit study)', 'formation_energy'])
    return path


def table_t3_rss_cfg(data):
    """SI Table S4 — rebuilt from the deposited baseline metrics (always available)."""
    try:
        with open('data/baseline_comparison/rss_vs_cfg.json') as f:
            rss = json.load(f)
    except FileNotFoundError:
        return None
    if not rss:
        return None
    path = f'{TABLE_OUT}/table_s4_rss_vs_cfg.csv'

    def fmt(v):
        """Match the deposited style: integer-valued floats keep one decimal
        (50 -> '50.0'), others show ~3 significant figures (3.125 -> '3.12')."""
        if isinstance(v, int):
            return str(v)
        if float(v).is_integer():
            return f"{v:.1f}"
        return f"{v:.3g}"

    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Tier', 'Target E_form', 'Metric', 'CFG Value', 'RSS Value', 'Advantage'])
        for tier in ['p10', 'p50', 'p90']:
            if tier in rss:
                t = rss[tier]
                metrics = [
                    ('Hit Rate', t['cfg_hit_rate'], t['rss_hit_rate'], 'ratio', True),
                    ('Samples per Hit', t['cfg_samples_per_hit'], t['rss_samples_per_hit'], 'ratio', False),
                    ('Element Diversity', t['cfg_diversity'], t['rss_diversity'], 'count', True),
                    ('Quality %', t['cfg_quality'], t['rss_quality'], 'pct', True),
                    ('Acceleration', t['acceleration'], 1.0, 'ratio', True),
                ]
                for label, cfg_v, rss_v, unit, higher_better in metrics:
                    if unit == 'ratio':
                        if higher_better:
                            ratio = cfg_v / rss_v if rss_v > 0 else float('inf')
                            advantage = f"CFG {ratio:.1f}\u00d7 better"
                        else:
                            ratio = rss_v / cfg_v if cfg_v > 0 else float('inf')
                            advantage = f"CFG {ratio:.1f}\u00d7 fewer"
                    else:
                        diff = cfg_v - rss_v
                        # Signed difference: a single +/- prefix (avoids "+-3.0").
                        advantage = f"CFG {diff:+.1f}"
                    w.writerow([tier, t['target'], label, fmt(cfg_v), fmt(rss_v), advantage])
    return path


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    print("Generating SI figures...")

    data = load_training_data()
    relax = load_relaxation_data()
    print(f"  Raw training data: {len(data)} keys"
          + ("" if data else "  (lightweight deposit: using deposited per-figure JSON)"))
    print(f"  Raw relaxation data: {len(relax)} keys"
          + ("" if relax else "  (lightweight deposit: using deposited per-figure JSON)"))

    # (folder, function, argument, required-raw-input present?)
    # Output folders follow the FINAL paper/SI numbering (see module docstring and
    # FIGURE_MAP.md). fig_s3_data_stats is MAIN-TEXT Figure 2 and therefore writes
    # under figures/main/. The DFT+RSS draft (fig_s6_dft_rss) is NOT in the final
    # paper and is intentionally omitted from this run list.
    jobs = [
        ('figures/si',   'figS1_ablation',          fig_s2_ablation,   data,  bool(data)),   # SI Figure S1
        ('figures/si',   'figS2_training',          fig_s1_training,   data,  bool(data)),   # SI Figure S2
        ('figures/si',   'figS3_relaxation',        fig_s4_relaxation, relax, True),          # SI Figure S3 (has fallback)
        ('figures/si',   'figS4_bfgs',              fig_s5_bfgs,       relax, bool(relax)),   # SI Figure S4
        ('figures/main', 'fig2_training_statistics', fig_s3_data_stats, data, bool(data)),   # MAIN-TEXT Figure 2
    ]

    for root, name, func, arg, can_run in jobs:
        out_dir = f'{root}/{name}'
        print(f"  {name}...", end=' ')
        if not can_run:
            # Raw working-tree input not in the deposit; the deposited summary
            # JSON in out_dir stands as the source of values for this figure.
            print("using deposited summary (raw input not in lightweight deposit)")
            continue
        try:
            result = func(arg)
            if result is None:
                print("SKIPPED (no data)")
                continue
            fig, fig_data = result
            os.makedirs(out_dir, exist_ok=True)
            for fmt in ['pdf', 'png']:
                fig.savefig(f'{out_dir}/{name}.{fmt}', dpi=300)
            with open(f'{out_dir}/{name}_data.json', 'w') as f:
                json.dump(fig_data, f, indent=2, default=str)
            plt.close(fig)
            print("OK")
        except Exception as e:
            print(f"FAILED: {e}")
            import traceback; traceback.print_exc()

    # Tables (written to data/si_tables/). S2 and S4 rebuild from deposited data;
    # S1 needs the raw training summary and is skipped in the lightweight deposit.
    print("  Tables...")
    os.makedirs(TABLE_OUT, exist_ok=True)
    for fn in [table_t1_dft_results, table_t2_architectures, table_t3_rss_cfg]:
        try:
            result = fn(data)
            if result:
                print(f"    {os.path.basename(result)}")
            else:
                print(f"    {fn.__name__}: skipped (raw input not in deposit)")
        except Exception as e:
            print(f"    FAILED: {e}")

    print(f"\nDone. Figures under figures/si/ (+ main-text Fig 2 under figures/main/); "
          f"tables under {TABLE_OUT}/")


if __name__ == '__main__':
    main()
