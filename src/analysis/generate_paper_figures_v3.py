#!/usr/bin/env python3
"""
Publication-quality figure regeneration for diffHeatTO paper.
Updated to include 6 mesh sizes (40x20 through 200x100).

Regenerates:
  - fig5_warmstart_summary.png/.pdf  (bar chart of improvement)
  - fig7_weight_sensitivity.png/.pdf  (weight sensitivity across meshes)
  - fig8_multimesh_designs.png/.pdf   (topology comparison at all meshes)

All figures: 300+ DPI, PDF+PNG, colorblind-friendly, English labels, >=10pt fonts.
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
RESULTS_DIR = Path(r"D:\JM\ResearchManager\diffHeatTO\results")
FIGURES_DIR = Path(r"D:\JM\ResearchManager\diffHeatTO\paper\figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Colorblind-friendly palette (Wong 2011) ─────────────────────────────────
C_BLUE   = '#0072B2'
C_ORANGE = '#E69F00'
C_GREEN  = '#009E73'
C_RED    = '#D55E00'
C_PURPLE = '#CC79A7'
C_CYAN   = '#56B4E9'

# ── Publication defaults ─────────────────────────────────────────────────────
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.5,
})

# Density colormap: blue (fluid/void) -> white -> orange (solid)
DENSITY_CMAP = LinearSegmentedColormap.from_list(
    'density', [C_BLUE, '#ffffff', C_ORANGE], N=256
)


def save_fig(fig, name):
    """Save figure as both PDF and PNG."""
    pdf_path = FIGURES_DIR / f"{name}.pdf"
    png_path = FIGURES_DIR / f"{name}.png"
    fig.savefig(pdf_path, format='pdf')
    fig.savefig(png_path, format='png')
    plt.close(fig)
    print(f"  Saved: {pdf_path.name}, {png_path.name}")


def load_combined_data():
    """Load and merge warmstart_benchmark.json + warmstart_scaleup.json."""
    with open(RESULTS_DIR / 'warmstart_benchmark.json') as f:
        base = json.load(f)
    with open(RESULTS_DIR / 'warmstart_scaleup.json') as f:
        scaleup = json.load(f)
    # Merge: base has 40x20..100x50, scaleup has 160x80..200x100
    combined = {}
    combined.update(base)
    combined.update(scaleup)
    return combined


# All 6 meshes in order
MESHES      = ['40x20', '60x30', '80x40', '100x50', '160x80', '200x100']
MESH_LABELS = ['40$\\times$20', '60$\\times$30', '80$\\times$40',
               '100$\\times$50', '160$\\times$80', '200$\\times$100']
MESH_SHAPES = [(20, 40), (30, 60), (40, 80), (50, 100), (80, 160), (100, 200)]
# DOF counts (nelx*nely * 2 dof approx, for display)
MESH_NDOF   = ['800', '1,800', '3,200', '5,000', '12,800', '20,000']


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 5: Warm-Start Improvement Summary (bar chart, 6 meshes)
# ═════════════════════════════════════════════════════════════════════════════
def fig5_warmstart_summary(ws_data):
    print("\n[Fig 5] Warm-Start Improvement Summary (6 meshes)...")

    weight_key = 'w0.50'

    delta_rth = []
    delta_comp = []
    delta_stress = []

    for m in MESHES:
        d = ws_data[m]['3p_warmstart'][weight_key]
        delta_rth.append(d['change_thermal_resistance'])
        delta_comp.append(d['change_compliance'])
        delta_stress.append(d['change_pnorm_stress'])

    x = np.arange(len(MESHES))
    width = 0.22

    fig, ax = plt.subplots(figsize=(8, 4.0))

    bars1 = ax.bar(x - width, delta_rth, width,
                   label='$\\Delta R_{th}$ (%)',
                   color=C_BLUE, edgecolor='black', linewidth=0.5, zorder=3)
    bars2 = ax.bar(x, delta_comp, width,
                   label='$\\Delta C$ (%)',
                   color=C_ORANGE, edgecolor='black', linewidth=0.5, zorder=3)
    bars3 = ax.bar(x + width, delta_stress, width,
                   label='$\\Delta \\sigma_{pn}$ (%)',
                   color=C_GREEN, edgecolor='black', linewidth=0.5, zorder=3)

    # Value labels on bars (place inside bar, use white text for readability)
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            # Place label near the bottom of the bar for negative bars
            y_pos = h * 0.5
            ax.text(bar.get_x() + bar.get_width() / 2., y_pos,
                    f'{h:.1f}', ha='center', va='center',
                    fontsize=6, fontweight='bold', color='white',
                    rotation=90)

    ax.set_ylabel('Change from 2-Physics baseline (%)')
    ax.set_xlabel('Mesh resolution ($n_{el,x} \\times n_{el,y}$)')
    ax.set_xticks(x)
    ax.set_xticklabels(MESH_LABELS, fontsize=9)
    ax.legend(loc='lower right', framealpha=0.9, fontsize=9)
    ax.axhline(y=0, color='black', linewidth=0.8)

    # Y limits: show all bars clearly with margin
    all_vals = delta_rth + delta_comp + delta_stress
    y_min = min(all_vals) * 1.15
    ax.set_ylim(y_min, 1.5)

    # Add element-count annotation below each group
    for i, ndof in enumerate(MESH_NDOF):
        ax.text(i, y_min * 0.97, f'{ndof} elem',
                ha='center', va='top', fontsize=6.5, color='gray', style='italic')

    fig.tight_layout()
    save_fig(fig, 'fig5_warmstart_summary')
    print("  [OK] Fig 5 complete")


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 7: Warm-Start Weight Sensitivity (line plots, 6 meshes)
# ═════════════════════════════════════════════════════════════════════════════
def fig7_weight_sensitivity(ws_data):
    print("\n[Fig 7] Warm-Start Weight Sensitivity (6 meshes)...")

    colors  = [C_BLUE, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_CYAN]
    markers = ['o', 's', '^', 'D', 'v', 'P']
    weights = ['w0.05', 'w0.10', 'w0.20', 'w0.50']
    w_vals  = [0.05, 0.10, 0.20, 0.50]

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))

    metrics = [
        ('change_thermal_resistance', '$\\Delta R_{th}$ (%)'),
        ('change_compliance',         '$\\Delta C$ (%)'),
        ('change_pnorm_stress',       '$\\Delta \\sigma_{pn}$ (%)'),
    ]

    for col, (metric_key, ylabel) in enumerate(metrics):
        ax = axes[col]
        for i, (mesh, mlabel) in enumerate(zip(MESHES, MESH_LABELS)):
            vals = [ws_data[mesh]['3p_warmstart'][w][metric_key] for w in weights]
            ax.plot(w_vals, vals, marker=markers[i], linestyle='-',
                    color=colors[i], linewidth=1.5, markersize=5.5,
                    label=mlabel)

        ax.set_xlabel('Structural weight $w_{frac}$')
        ax.set_ylabel(ylabel)
        ax.axhline(y=0, color='black', linewidth=0.5)

    # Single shared legend below the subplots
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', fontsize=8,
               framealpha=0.9, ncol=6, columnspacing=1.0,
               handlelength=1.5, bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout(w_pad=1.8, rect=[0, 0.08, 1, 1])
    save_fig(fig, 'fig7_weight_sensitivity')
    print("  [OK] Fig 7 complete")


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 8: Multi-Mesh Warm-Start Designs (topology comparison, 6 meshes)
# ═════════════════════════════════════════════════════════════════════════════
def fig8_multimesh_designs(ws_data):
    print("\n[Fig 8] Multi-Mesh Warm-Start Designs (6 meshes)...")

    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(7.5, 13))
    # Use GridSpec: 6 rows, 3 cols (col 0-1 for images, col 2 for colorbar)
    gs = GridSpec(6, 3, figure=fig, width_ratios=[1, 1, 0.06],
                  hspace=0.25, wspace=0.15, left=0.08, right=0.88,
                  top=0.97, bottom=0.02)

    im = None
    for row, (mesh, label, shape) in enumerate(zip(MESHES, MESH_LABELS, MESH_SHAPES)):
        nely, nelx = shape

        # Load density arrays
        rho_2p = np.load(RESULTS_DIR / f'rho_ws_{mesh}_2p.npy').reshape(nely, nelx)
        rho_3p = np.load(RESULTS_DIR / f'rho_ws_{mesh}_w0.50.npy').reshape(nely, nelx)

        rth_2p = ws_data[mesh]['2p']['thermal_resistance']
        d_3p   = ws_data[mesh]['3p_warmstart']['w0.50']
        rth_3p = d_3p['thermal_resistance']
        delta  = d_3p['change_thermal_resistance']

        # 2P column
        ax = fig.add_subplot(gs[row, 0])
        ax.imshow(rho_2p, cmap=DENSITY_CMAP, vmin=0, vmax=1,
                  origin='lower', aspect='equal')
        ax.set_ylabel(label, fontsize=10, fontweight='bold')
        ax.text(0.02, 0.93, f'$R_{{th}}$={rth_2p:.2f}',
                transform=ax.transAxes, fontsize=7.5, va='top',
                bbox=dict(boxstyle='round', fc='white', alpha=0.85, pad=0.2))
        ax.set_xticks([])
        ax.set_yticks([])
        if row == 0:
            ax.set_title('2-Physics baseline', fontsize=10, fontweight='bold')

        # 3P warm-start column
        ax = fig.add_subplot(gs[row, 1])
        im = ax.imshow(rho_3p, cmap=DENSITY_CMAP, vmin=0, vmax=1,
                       origin='lower', aspect='equal')
        ax.text(0.02, 0.93, f'$R_{{th}}$={rth_3p:.2f} ({delta:.1f}%)',
                transform=ax.transAxes, fontsize=7.5, va='top',
                bbox=dict(boxstyle='round', fc='lightyellow', alpha=0.85, pad=0.2))
        ax.set_xticks([])
        ax.set_yticks([])
        if row == 0:
            ax.set_title('3-Physics warm-start', fontsize=10, fontweight='bold')

    # Colorbar spanning all rows
    cbar_ax = fig.add_subplot(gs[:, 2])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Density $\\rho$', fontsize=10)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(['0\n(fluid)', '0.5', '1\n(solid)'])
    save_fig(fig, 'fig8_multimesh_designs')
    print("  [OK] Fig 8 complete")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("=" * 60)
    print("diffHeatTO Paper Figures v3 (6-mesh update)")
    print("=" * 60)

    ws_data = load_combined_data()
    print(f"Loaded meshes: {list(ws_data.keys())}")

    figures = [
        ('Fig 5: Warm-Start Summary',    lambda: fig5_warmstart_summary(ws_data)),
        ('Fig 7: Weight Sensitivity',     lambda: fig7_weight_sensitivity(ws_data)),
        ('Fig 8: Multi-Mesh Designs',     lambda: fig8_multimesh_designs(ws_data)),
    ]

    success = 0
    failed = 0
    for name, func in figures:
        try:
            func()
            success += 1
        except Exception as e:
            print(f"\n  [FAIL] {name}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 60)
    print(f"Complete: {success} succeeded, {failed} failed")
    print(f"Output directory: {FIGURES_DIR}")
    print("=" * 60)
