"""Generate all paper-quality figures for diffHeatTO.

Produces 8 figures in paper/figures/ at 300 DPI with colorblind-friendly palette.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.analysis.generate_paper_figures
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# Colorblind-friendly palette (Wong 2011)
COLORS = {
    'blue': '#0072B2',
    'orange': '#E69F00',
    'green': '#009E73',
    'red': '#D55E00',
    'purple': '#CC79A7',
    'cyan': '#56B4E9',
    'yellow': '#F0E442',
    'black': '#000000',
}

# Global style
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'font.family': 'sans-serif',
})

OUT_DIR = 'paper/figures'
os.makedirs(OUT_DIR, exist_ok=True)


def load_results():
    """Load all benchmark results."""
    data = {}
    files = {
        'v3_30': 'results/benchmark_v3_30x15.json',
        'v3_40': 'results/benchmark_v3_40x20.json',
        'pareto': 'results/benchmark_pareto_30x15.json',
        'pareto_fine': 'results/benchmark_pareto_fine_30x15.json',
        'stress_focus': 'results/benchmark_stress_focus_30x15.json',
        'safety': 'results/benchmark_safety_30x15.json',
    }
    for key, path in files.items():
        if os.path.exists(path):
            with open(path) as f:
                data[key] = json.load(f)
    return data


def fig1_design_comparison(data):
    """Fig 1: 2-physics vs 3-physics topology comparison (30x15)."""
    v3 = data['v3_30']
    nelx, nely = v3['config']['nelx'], v3['config']['nely']

    rho_2p = np.array(v3['case_2p']['rho']).reshape(nely, nelx)
    rho_3p = np.array(v3['case_3p']['rho']).reshape(nely, nelx)

    cmap = LinearSegmentedColormap.from_list('solid_fluid',
        ['#0072B2', '#FFFFFF', '#D55E00'], N=256)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))

    for ax, rho, title in [
        (axes[0], rho_2p, '(a) 2-Physics (Thermal-Fluidic)'),
        (axes[1], rho_3p, '(b) 3-Physics (Thermal-Fluidic-Structural)')
    ]:
        im = ax.imshow(rho, cmap=cmap, vmin=0, vmax=1,
                       aspect='equal', origin='lower',
                       extent=[0, 2, 0, 1])
        ax.set_title(title.split(')')[0] + ')', fontsize=12)
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')

    cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cbar.set_label('Design Variable $\\rho$ (0=fluid, 1=solid)')

    # Add annotations
    m2 = v3['case_2p']['metrics']
    m3 = v3['case_3p']['metrics']
    axes[0].text(0.02, 0.95, f"$R_{{th}}$={m2['thermal_resistance']:.1f}\n"
                 f"$\\sigma_{{max}}$={m2['max_von_mises']/1e6:.1f} MPa",
                 transform=axes[0].transAxes, fontsize=9,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    axes[1].text(0.02, 0.95, f"$R_{{th}}$={m3['thermal_resistance']:.1f}\n"
                 f"$\\sigma_{{max}}$={m3['max_von_mises']/1e6:.1f} MPa",
                 transform=axes[1].transAxes, fontsize=9,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    fig.savefig(f'{OUT_DIR}/fig1_design_comparison.png')
    fig.savefig(f'{OUT_DIR}/fig1_design_comparison.pdf')
    plt.close(fig)
    print("  Fig 1: Design comparison saved")


def fig2_pareto_front(data):
    """Fig 2: Pareto front - thermal resistance vs stress."""
    pf = data['pareto_fine']
    points = pf['pareto_points']

    fig, ax = plt.subplots(figsize=(7, 5))

    ws = [p['w_struct'] for p in points]
    rths = [p['thermal_resistance'] for p in points]
    vms = [p['max_von_mises'] / 1e6 for p in points]

    # Color by weight
    scatter = ax.scatter(rths, vms, c=ws, cmap='viridis', s=120,
                        edgecolors='black', linewidth=0.8, zorder=5)
    cbar = fig.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label('Structural Weight $w_{struct}$')

    # Annotate each point
    for w, rth, vm in zip(ws, rths, vms):
        ax.annotate(f'w={w:.2f}', (rth, vm),
                   textcoords='offset points', xytext=(8, 5),
                   fontsize=8, alpha=0.8)

    # Highlight best point (w=0.20)
    best_idx = ws.index(0.20)
    ax.scatter([rths[best_idx]], [vms[best_idx]], s=200,
              facecolors='none', edgecolors=COLORS['red'], linewidth=2.5, zorder=6)
    ax.annotate('Best\n(w=0.20)', (rths[best_idx], vms[best_idx]),
               textcoords='offset points', xytext=(-45, -25),
               fontsize=10, fontweight='bold', color=COLORS['red'],
               arrowprops=dict(arrowstyle='->', color=COLORS['red']))

    # Baseline point
    ax.scatter([rths[0]], [vms[0]], s=200, marker='s',
              facecolors='none', edgecolors=COLORS['blue'], linewidth=2.5, zorder=6)

    ax.set_xlabel('Thermal Resistance $R_{th}$ (K/W)')
    ax.set_ylabel('Maximum von Mises Stress (MPa)')
    # Title handled by LaTeX caption
    ax.grid(True, alpha=0.3)

    # Add improvement arrow
    ax.annotate('', xy=(rths[best_idx], vms[best_idx]),
               xytext=(rths[0], vms[0]),
               arrowprops=dict(arrowstyle='->', lw=1.5, color=COLORS['green'],
                              connectionstyle='arc3,rad=0.2'))
    mid_x = (rths[0] + rths[best_idx]) / 2
    mid_y = (vms[0] + vms[best_idx]) / 2 + 3
    ax.text(mid_x - 2, mid_y, '$-$15.7% $R_{th}$\n$-$16.1% $\\sigma_{max}$',
            fontsize=9, color=COLORS['green'], fontweight='bold')

    fig.savefig(f'{OUT_DIR}/fig2_pareto_front.png')
    fig.savefig(f'{OUT_DIR}/fig2_pareto_front.pdf')
    plt.close(fig)
    print("  Fig 2: Pareto front saved")


def fig3_convergence(data):
    """Fig 3: Optimization convergence curves."""
    v3 = data['v3_30']
    hist_2p = v3['case_2p']['history']
    hist_3p = v3['case_3p']['history']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Objective convergence
    iters_2p = range(len(hist_2p))
    iters_3p = range(len(hist_3p))
    obj_2p = [h['objective'] for h in hist_2p]
    obj_3p = [h['objective'] for h in hist_3p]

    ax1.semilogy(iters_2p, obj_2p, color=COLORS['blue'], linewidth=1.5,
                label='2-Physics', alpha=0.9)
    ax1.semilogy(iters_3p, obj_3p, color=COLORS['red'], linewidth=1.5,
                label='3-Physics', alpha=0.9)
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Objective Function (log scale)')
    ax1.set_title('(a)', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Volume fraction
    vf_2p = [h['volume_fraction'] for h in hist_2p]
    vf_3p = [h['volume_fraction'] for h in hist_3p]

    ax2.plot(iters_2p, vf_2p, color=COLORS['blue'], linewidth=1.5,
            label='2-Physics')
    ax2.plot(iters_3p, vf_3p, color=COLORS['red'], linewidth=1.5,
            label='3-Physics')
    ax2.axhline(y=0.4, color='gray', linestyle='--', alpha=0.5, label='$V_f$ target')
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('Volume Fraction')
    ax2.set_title('(b)', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0.3, 0.5)

    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig3_convergence.png')
    fig.savefig(f'{OUT_DIR}/fig3_convergence.pdf')
    plt.close(fig)
    print("  Fig 3: Convergence curves saved")


def fig4_metrics_comparison(data):
    """Fig 4: Performance metrics bar chart - 2p vs 3p."""
    v3 = data['v3_30']
    m2 = v3['case_2p']['metrics']
    m3 = v3['case_3p']['metrics']

    metrics = {
        'Thermal\nResistance\n(K/W)': (m2['thermal_resistance'], m3['thermal_resistance']),
        'Compliance\n(N$\\cdot$m)': (m2['compliance'], m3['compliance']),
        'Max von Mises\nStress (MPa)': (m2['max_von_mises']/1e6, m3['max_von_mises']/1e6),
        'P-norm Stress\n(MPa)': (m2['pnorm_von_mises']/1e6, m3['pnorm_von_mises']/1e6),
    }

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    x = np.array([0, 1])
    width = 0.6

    for i, (label, (v2p, v3p)) in enumerate(metrics.items()):
        bars = axes[i].bar(x, [v2p, v3p], width,
                          color=[COLORS['blue'], COLORS['red']],
                          edgecolor='black', linewidth=0.5)
        pct = (v3p - v2p) / abs(v2p) * 100
        axes[i].set_title(label, fontsize=10)
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(['2-Physics', '3-Physics'], fontsize=9)

        # Add percentage change
        y_pos = max(v2p, v3p) * 1.05
        axes[i].text(0.5, y_pos, f'{pct:+.1f}%',
                    ha='center', fontsize=11, fontweight='bold',
                    color=COLORS['green'] if pct < 0 else COLORS['orange'])

        # Add value labels
        for bar, val in zip(bars, [v2p, v3p]):
            axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() * 0.5,
                        f'{val:.1f}', ha='center', va='center', fontsize=9,
                        color='white', fontweight='bold')

        axes[i].set_ylim(0, max(v2p, v3p) * 1.25)

    # suptitle removed — handled by LaTeX caption
    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig4_metrics_comparison.png')
    fig.savefig(f'{OUT_DIR}/fig4_metrics_comparison.pdf')
    plt.close(fig)
    print("  Fig 4: Metrics comparison saved")


def fig5_weight_sensitivity(data):
    """Fig 5: Parametric study - metrics vs structural weight."""
    pf = data['pareto_fine']
    points = pf['pareto_points']

    ws = [p['w_struct'] for p in points]
    baseline = points[0]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # Compute percentage changes
    drth = [(p['thermal_resistance'] - baseline['thermal_resistance'])
            / abs(baseline['thermal_resistance']) * 100 for p in points]
    dvm = [(p['max_von_mises'] - baseline['max_von_mises'])
           / abs(baseline['max_von_mises']) * 100 for p in points]
    dpn = [(p['pnorm_von_mises'] - baseline['pnorm_von_mises'])
           / abs(baseline['pnorm_von_mises']) * 100 for p in points]

    # (a) Thermal resistance
    axes[0].plot(ws, drth, 'o-', color=COLORS['blue'], linewidth=2, markersize=8)
    axes[0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[0].axhline(y=-15, color=COLORS['green'], linestyle=':', alpha=0.5, label='Target ($-$15%)')
    axes[0].fill_between([0, 0.5], -50, 0, alpha=0.05, color=COLORS['green'])
    axes[0].set_xlabel('Structural Weight $w_{struct}$')
    axes[0].set_ylabel('$\\Delta R_{th}$ (%)')
    axes[0].set_title('(a)', fontsize=12)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # (b) Max von Mises stress
    axes[1].plot(ws, dvm, 's-', color=COLORS['red'], linewidth=2, markersize=8)
    axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[1].axhline(y=-20, color=COLORS['green'], linestyle=':', alpha=0.5, label='Target ($-$20%)')
    axes[1].fill_between([0, 0.5], -50, 0, alpha=0.05, color=COLORS['green'])
    axes[1].set_xlabel('Structural Weight $w_{struct}$')
    axes[1].set_ylabel('$\\Delta \\sigma_{max}$ (%)')
    axes[1].set_title('(b)', fontsize=12)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # (c) P-norm stress
    axes[2].plot(ws, dpn, '^-', color=COLORS['purple'], linewidth=2, markersize=8)
    axes[2].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[2].fill_between([0, 0.5], -50, 0, alpha=0.05, color=COLORS['green'])
    axes[2].set_xlabel('Structural Weight $w_{struct}$')
    axes[2].set_ylabel('$\\Delta \\sigma_{pn}$ (%)')
    axes[2].set_title('(c)', fontsize=12)
    axes[2].grid(True, alpha=0.3)

    # Mark w=0.20 on all
    for ax, vals in [(axes[0], drth), (axes[1], dvm), (axes[2], dpn)]:
        idx = ws.index(0.20)
        ax.scatter([ws[idx]], [vals[idx]], s=150, facecolors='none',
                  edgecolors=COLORS['orange'], linewidth=2.5, zorder=6)

    # suptitle removed — handled by LaTeX caption
    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig5_weight_sensitivity.png')
    fig.savefig(f'{OUT_DIR}/fig5_weight_sensitivity.pdf')
    plt.close(fig)
    print("  Fig 5: Weight sensitivity saved")


def fig6_pareto_designs(data):
    """Fig 6: Topology designs across Pareto front."""
    pf = data['pareto_fine']
    points = pf['pareto_points']
    nelx, nely = pf['config']['nelx'], pf['config']['nely']

    selected = [0, 2, 3, 4, 6, 7]  # w=0.00, 0.18, 0.20, 0.22, 0.30, 0.40
    n = len(selected)

    cmap = LinearSegmentedColormap.from_list('solid_fluid',
        ['#0072B2', '#FFFFFF', '#D55E00'], N=256)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    axes = axes.flatten()

    for i, idx in enumerate(selected):
        p = points[idx]
        rho = np.array(p['rho']).reshape(nely, nelx)
        w = p['w_struct']
        rth = p['thermal_resistance']
        vm = p['max_von_mises'] / 1e6

        axes[i].imshow(rho, cmap=cmap, vmin=0, vmax=1,
                      aspect='equal', origin='lower', extent=[0, 2, 0, 1])
        drth = (rth - points[0]['thermal_resistance']) / abs(points[0]['thermal_resistance']) * 100
        dvm = (p['max_von_mises'] - points[0]['max_von_mises']) / abs(points[0]['max_von_mises']) * 100

        color = COLORS['green'] if drth < 0 and dvm < 0 else COLORS['red'] if drth > 5 else COLORS['black']
        axes[i].set_title(f'$w$={w:.2f}  ($\\Delta R_{{th}}$={drth:+.0f}%, $\\Delta\\sigma$={dvm:+.0f}%)',
                         fontsize=10, color=color)
        axes[i].set_xlabel('x (m)', fontsize=9)
        axes[i].set_ylabel('y (m)', fontsize=9)

    # suptitle removed — handled by LaTeX caption
    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig6_pareto_designs.png')
    fig.savefig(f'{OUT_DIR}/fig6_pareto_designs.pdf')
    plt.close(fig)
    print("  Fig 6: Pareto designs saved")


def fig7_stress_weighting_ablation(data):
    """Fig 7: Ablation - mixed vs stress-only weighting."""
    sf = data.get('stress_focus', {})
    pf = data['pareto_fine']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Mixed weighting (from pareto_fine)
    pf_points = pf['pareto_points']
    ws_mixed = [p['w_struct'] for p in pf_points if p['w_struct'] > 0]
    dvm_mixed = [(p['max_von_mises'] - pf_points[0]['max_von_mises'])
                 / abs(pf_points[0]['max_von_mises']) * 100
                 for p in pf_points if p['w_struct'] > 0]

    # Stress-only (from stress_focus)
    if sf and 'results' in sf:
        sf_p8 = [r for r in sf['results'] if r['p_norm'] == 8]
        sf_p12 = [r for r in sf['results'] if r['p_norm'] == 12]
    else:
        sf_p8 = []
        sf_p12 = []

    # (a) Stress reduction comparison
    ax1.plot(ws_mixed, dvm_mixed, 'o-', color=COLORS['blue'], linewidth=2,
            markersize=8, label='Mixed ($w_C = w_\\sigma = w/2$)')

    if sf_p8:
        ws_s8 = [r['w_stress'] for r in sf_p8]
        dvm_s8 = [r['dvm_pct'] for r in sf_p8]
        ax1.plot(ws_s8, dvm_s8, 's--', color=COLORS['red'], linewidth=2,
                markersize=8, label='Stress-only ($w_C=0$, P=8)')

    if sf_p12:
        ws_s12 = [r['w_stress'] for r in sf_p12]
        dvm_s12 = [r['dvm_pct'] for r in sf_p12]
        ax1.plot(ws_s12, dvm_s12, '^:', color=COLORS['purple'], linewidth=2,
                markersize=8, label='Stress-only ($w_C=0$, P=12)')

    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax1.axhline(y=-20, color=COLORS['green'], linestyle=':', alpha=0.5)
    ax1.set_xlabel('Weight Value')
    ax1.set_ylabel('$\\Delta \\sigma_{max}$ (%)')
    ax1.set_title('(a)', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # (b) Thermal resistance trade-off
    drth_mixed = [(p['thermal_resistance'] - pf_points[0]['thermal_resistance'])
                  / abs(pf_points[0]['thermal_resistance']) * 100
                  for p in pf_points if p['w_struct'] > 0]

    ax2.plot(ws_mixed, drth_mixed, 'o-', color=COLORS['blue'], linewidth=2,
            markersize=8, label='Mixed')

    if sf_p8:
        drth_s8 = [r['drth_pct'] for r in sf_p8]
        ax2.plot(ws_s8, drth_s8, 's--', color=COLORS['red'], linewidth=2,
                markersize=8, label='Stress-only (P=8)')

    if sf_p12:
        drth_s12 = [r['drth_pct'] for r in sf_p12]
        ax2.plot(ws_s12, drth_s12, '^:', color=COLORS['purple'], linewidth=2,
                markersize=8, label='Stress-only (P=12)')

    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Weight Value')
    ax2.set_ylabel('$\\Delta R_{th}$ (%)')
    ax2.set_title('(b)', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    # suptitle removed — handled by LaTeX caption
    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig7_ablation_weighting.png')
    fig.savefig(f'{OUT_DIR}/fig7_ablation_weighting.pdf')
    plt.close(fig)
    print("  Fig 7: Ablation study saved")


def fig8_mesh_sensitivity(data):
    """Fig 8: Mesh sensitivity - 30x15 vs 40x20."""
    v3_30 = data.get('v3_30', {})
    v3_40 = data.get('v3_40', {})

    if not v3_30 or not v3_40:
        print("  Fig 8: Skipped (missing data)")
        return

    m30_2p = v3_30['case_2p']['metrics']
    m30_3p = v3_30['case_3p']['metrics']
    m40_2p = v3_40['case_2p']['metrics']
    m40_3p = v3_40['case_3p']['metrics']

    metrics_labels = ['$R_{th}$\n(K/W)', 'Compliance\n(N$\\cdot$m)',
                     'Max $\\sigma_{vM}$\n(MPa)', '$\\sigma_{pn}$\n(MPa)']
    keys = ['thermal_resistance', 'compliance', 'max_von_mises', 'pnorm_von_mises']
    scales = [1, 1, 1e-6, 1e-6]

    fig, axes = plt.subplots(1, 4, figsize=(14, 4.5))

    for i, (label, key, scale) in enumerate(zip(metrics_labels, keys, scales)):
        v30_2p = m30_2p[key] * scale
        v30_3p = m30_3p[key] * scale
        v40_2p = m40_2p[key] * scale
        v40_3p = m40_3p[key] * scale

        x = np.array([0, 1, 3, 4])
        vals = [v30_2p, v30_3p, v40_2p, v40_3p]
        colors_bars = [COLORS['blue'], COLORS['red'], COLORS['cyan'], COLORS['orange']]

        bars = axes[i].bar(x, vals, width=0.8, color=colors_bars,
                          edgecolor='black', linewidth=0.5)
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(['2p', '3p', '2p', '3p'], fontsize=9)
        axes[i].set_title(label, fontsize=10)

        # Mesh labels
        axes[i].text(0.5, -0.15, '30$\\times$15', transform=axes[i].transAxes,
                    ha='center', fontsize=9, fontweight='bold')
        axes[i].text(0.5, -0.22, '(450 elem)', transform=axes[i].transAxes,
                    ha='center', fontsize=8, color='gray')

        # Percentage changes
        pct_30 = (v30_3p - v30_2p) / abs(v30_2p) * 100
        pct_40 = (v40_3p - v40_2p) / abs(v40_2p) * 100
        y30 = max(v30_2p, v30_3p) * 1.05
        y40 = max(v40_2p, v40_3p) * 1.05
        c30 = COLORS['green'] if pct_30 < 0 else COLORS['orange']
        c40 = COLORS['green'] if pct_40 < 0 else COLORS['orange']
        axes[i].text(0.5, y30, f'{pct_30:+.0f}%', ha='center', fontsize=9,
                    fontweight='bold', color=c30)
        axes[i].text(3.5, y40, f'{pct_40:+.0f}%', ha='center', fontsize=9,
                    fontweight='bold', color=c40)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor=COLORS['blue'], edgecolor='black', label='2p (30$\\times$15)'),
        mpatches.Patch(facecolor=COLORS['red'], edgecolor='black', label='3p (30$\\times$15)'),
        mpatches.Patch(facecolor=COLORS['cyan'], edgecolor='black', label='2p (40$\\times$20)'),
        mpatches.Patch(facecolor=COLORS['orange'], edgecolor='black', label='3p (40$\\times$20)'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=9,
              bbox_to_anchor=(0.5, -0.05))

    # suptitle removed — handled by LaTeX caption
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.15)
    fig.savefig(f'{OUT_DIR}/fig8_mesh_sensitivity.png')
    fig.savefig(f'{OUT_DIR}/fig8_mesh_sensitivity.pdf')
    plt.close(fig)
    print("  Fig 8: Mesh sensitivity saved")


def main():
    print("Loading results...")
    data = load_results()
    print(f"Loaded: {list(data.keys())}")

    print("\nGenerating paper figures...")
    fig1_design_comparison(data)
    fig2_pareto_front(data)
    fig3_convergence(data)
    fig4_metrics_comparison(data)
    fig5_weight_sensitivity(data)
    fig6_pareto_designs(data)
    fig7_stress_weighting_ablation(data)
    fig8_mesh_sensitivity(data)

    print(f"\nAll figures saved to {OUT_DIR}/")
    print(f"Files: {os.listdir(OUT_DIR)}")


if __name__ == '__main__':
    main()
