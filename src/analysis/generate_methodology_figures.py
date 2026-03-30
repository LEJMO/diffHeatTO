"""Generate methodology overview figures for the diffHeatTO paper.

Produces two figures:
  fig0_framework_overview.{pdf,png}  -- Differentiable multi-physics forward/backward pass
  fig0_warmstart_strategy.{pdf,png}  -- Cold-start failure vs warm-start success schematic

Run:
  cd D:/JM/ResearchManager/diffHeatTO
  python -m src.analysis.generate_methodology_figures
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'text.usetex': False,
    'mathtext.fontset': 'dejavuserif',
})

# Colorblind-friendly (Wong 2011)
C_BLUE   = '#0072B2'
C_ORANGE = '#E69F00'
C_GREEN  = '#009E73'
C_RED    = '#D55E00'
C_DARK   = '#222222'
C_GRAY   = '#555555'

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'paper', 'figures'
)
os.makedirs(OUT_DIR, exist_ok=True)


# ===========================================================================
# Helpers
# ===========================================================================

def rbox(ax, cx, cy, w, h, label, sublabel=None,
         fc='#333333', ec=C_DARK, lw=1.2,
         fs=10.5, sfs=9.0, tc='white', bold=False,
         zorder=3):
    """Rounded box centred at (cx, cy)."""
    patch = FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle='round,pad=0.12',
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(patch)
    weight = 'bold' if bold else 'normal'
    if sublabel:
        ax.text(cx, cy + h * 0.14, label,
                ha='center', va='center',
                fontsize=fs, color=tc, fontweight=weight, zorder=zorder+1)
        ax.text(cx, cy - h * 0.24, sublabel,
                ha='center', va='center',
                fontsize=sfs, color=tc, fontstyle='italic', zorder=zorder+1)
    else:
        ax.text(cx, cy, label,
                ha='center', va='center',
                fontsize=fs, color=tc, fontweight=weight, zorder=zorder+1)


def harrow(ax, x0, y, x1, color=C_DARK, lw=1.5, ms=13):
    """Horizontal arrow from (x0, y) to (x1, y)."""
    ax.annotate('', xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, mutation_scale=ms),
                zorder=2)


def varrow(ax, x, y0, y1, color=C_DARK, lw=1.5, ms=13, style='->'):
    """Vertical arrow from (x, y0) to (x, y1)."""
    ax.annotate('', xy=(x, y1), xytext=(x, y0),
                arrowprops=dict(arrowstyle=style, color=color,
                                lw=lw, mutation_scale=ms),
                zorder=2)


def diag_arrow(ax, x0, y0, x1, y1, color=C_DARK, lw=1.3, ms=12):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, mutation_scale=ms),
                zorder=2)


# ===========================================================================
# Figure A: Framework overview
# ===========================================================================
def make_framework_overview():
    """Framework overview using a [0,10] x [0,7] data space with no aspect constraint."""
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis('off')

    # ------------------------------------------------------------------
    # Layout constants  (all in data units, xlim=[0,10])
    # ------------------------------------------------------------------
    BW  = 2.00   # physics box width
    BH  = 0.82   # physics box height
    GAP = 0.55   # gap between physics boxes (visible whitespace)

    W_RHO = 1.00  # design variable box width

    Y_PHY = 3.50   # physics row y-centre
    Y_OBJ = 5.60   # objective row y-centre
    Y_BWD = 1.55   # backward arrow y

    # x positions computed so content spans roughly [0.18, 9.4] in [0,10]
    MARGIN_L = 0.18
    X_RHO = MARGIN_L + W_RHO / 2

    X_FL  = X_RHO + W_RHO/2 + GAP + BW/2
    X_HT  = X_FL  + BW/2    + GAP + BW/2
    X_ST  = X_HT  + BW/2    + GAP + BW/2

    # ------------------------------------------------------------------
    # Design variable block
    # ------------------------------------------------------------------
    rbox(ax, X_RHO, Y_PHY, W_RHO, BH,
         r'$\rho$', sublabel='design field',
         fc=C_GRAY, fs=12, tc='white', bold=True)

    # Arrow ρ → flow
    harrow(ax, X_RHO + W_RHO/2, Y_PHY, X_FL - BW/2, color=C_DARK, lw=1.4)

    # ------------------------------------------------------------------
    # Physics solver blocks
    # ------------------------------------------------------------------
    rbox(ax, X_FL, Y_PHY, BW, BH,
         'Stokes–Brinkman', sublabel='(flow solver)',
         fc=C_BLUE, tc='white', bold=True, fs=10)

    rbox(ax, X_HT, Y_PHY, BW, BH,
         'Convection–Diffusion', sublabel='(heat solver)',
         fc=C_ORANGE, tc='white', bold=True, fs=10)

    rbox(ax, X_ST, Y_PHY, BW, BH,
         'Linear Elasticity', sublabel='(structure solver)',
         fc=C_GREEN, tc='white', bold=True, fs=10)

    # ------------------------------------------------------------------
    # Coupling arrows between solvers (with labels above the arrow)
    # ------------------------------------------------------------------
    # flow → heat
    harrow(ax, X_FL + BW/2, Y_PHY, X_HT - BW/2, color=C_BLUE, lw=1.5)
    mid_fh = (X_FL + BW/2 + X_HT - BW/2) / 2
    ax.text(mid_fh, Y_PHY + BH/2 + 0.15,
            r'$\mathbf{u}$ (velocity)',
            ha='center', va='bottom', fontsize=9,
            color=C_BLUE, fontstyle='italic')

    # heat → structure
    harrow(ax, X_HT + BW/2, Y_PHY, X_ST - BW/2, color=C_ORANGE, lw=1.5)
    mid_hs = (X_HT + BW/2 + X_ST - BW/2) / 2
    ax.text(mid_hs, Y_PHY + BH/2 + 0.15,
            r'$T$ (temperature)',
            ha='center', va='bottom', fontsize=9,
            color=C_ORANGE, fontstyle='italic')

    # ------------------------------------------------------------------
    # Objective block (centred above the three physics blocks)
    # ------------------------------------------------------------------
    X_OBJ_C = (X_FL + X_ST) / 2
    OBJ_W   = X_ST + BW/2 - (X_FL - BW/2) + 0.10   # span the full physics width
    OBJ_H   = 0.82
    rbox(ax, X_OBJ_C, Y_OBJ, OBJ_W, OBJ_H,
         r'$J = w_f\,\Phi_f + w_h\,\Phi_h + w_s\,\Phi_s$',
         sublabel='composite objective  (thermal + fluidic + structural)',
         fc='#2a2a2a', fs=11, sfs=8.5, tc='white')

    # Arrows: each physics block → objective
    for xp in [X_FL, X_HT, X_ST]:
        diag_arrow(ax, xp, Y_PHY + BH/2, xp, Y_OBJ - OBJ_H/2 - 0.05,
                   color='#888888', lw=1.0)

    # "Forward pass" label (between physics row and objective)
    ax.text(X_OBJ_C, (Y_PHY + BH/2 + Y_OBJ - OBJ_H/2) / 2,
            'Forward pass',
            ha='center', va='center', fontsize=9,
            color='#555555', fontstyle='italic')

    # ------------------------------------------------------------------
    # Backward pass arrow (right → left below physics row)
    # ------------------------------------------------------------------
    x_bwd_r = X_ST + BW/2
    x_bwd_l = X_RHO - W_RHO/2

    # Dashed drop lines from each physics block down to backward bar
    for xp in [X_FL, X_HT, X_ST]:
        ax.plot([xp, xp], [Y_PHY - BH/2, Y_BWD + 0.08],
                '--', color=C_RED, lw=0.8, alpha=0.60, zorder=1)

    # Reverse arrow (right to left)
    ax.annotate('', xy=(x_bwd_l, Y_BWD), xytext=(x_bwd_r, Y_BWD),
                arrowprops=dict(arrowstyle='<-', color=C_RED,
                                lw=2.0, mutation_scale=14),
                zorder=3)

    # Label on backward arrow
    ax.text((x_bwd_l + x_bwd_r) / 2, Y_BWD + 0.20,
            r'$\partial J/\partial\rho$  via reverse-mode AD  (JAX autodiff)',
            ha='center', va='bottom', fontsize=10,
            color=C_RED, fontweight='bold')

    # Upward arrow from bar back to ρ box
    varrow(ax, X_RHO, Y_BWD, Y_PHY - BH/2 - 0.05,
           color=C_RED, lw=1.3, style='->')

    # SIMP update label below the bar
    ax.text(X_RHO, Y_BWD - 0.18,
            'SIMP/OC\nupdate',
            ha='center', va='top', fontsize=8.2,
            color=C_DARK, alpha=0.75)

    # "Backward pass" label
    ax.text((x_bwd_l + x_bwd_r) / 2, Y_BWD - 0.18,
            'Backward pass',
            ha='center', va='top', fontsize=9,
            color=C_RED, fontstyle='italic', alpha=0.85)

    fig.tight_layout(pad=0.5)
    base = os.path.join(OUT_DIR, 'fig0_framework_overview')
    fig.savefig(base + '.pdf', bbox_inches='tight')
    fig.savefig(base + '.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved  {base}.pdf / .png')


# ===========================================================================
# Figure B: Warm-start strategy schematic
# ===========================================================================
def make_warmstart_strategy():
    # Canvas: 15 x 6 data units, figure 7.5 x 3.8 inches
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6)
    ax.axis('off')

    BH = 0.80   # box height
    GAP = 0.45  # gap between boxes

    # y-centres of the two rows
    Y_C = 4.35   # cold-start row
    Y_W = 1.85   # warm-start row

    # ------------------------------------------------------------------
    # Row background panels (with margin so labels fit)
    # ------------------------------------------------------------------
    for y_row, fc, ec in [(Y_C, '#fff0f0', C_RED), (Y_W, '#f0fff4', C_GREEN)]:
        panel = FancyBboxPatch(
            (0.50, y_row - BH/2 - 0.42), 14.20, BH + 0.84,
            boxstyle='round,pad=0.10',
            facecolor=fc, edgecolor=ec, linewidth=0.9, alpha=0.55, zorder=0
        )
        ax.add_patch(panel)

    # Row header labels (left, inside panel)
    ax.text(1.08, Y_C + BH/2 + 0.20, 'Cold-start',
            ha='center', va='bottom', fontsize=10.5,
            fontweight='bold', color=C_RED)
    ax.text(1.08, Y_W + BH/2 + 0.20, 'Warm-start\n(proposed)',
            ha='center', va='bottom', fontsize=10.5,
            fontweight='bold', color=C_GREEN)

    # ------------------------------------------------------------------
    # Box x-positions
    # Boxes: [init_rho] → [optim A] → ... → [outcome]
    # ------------------------------------------------------------------
    # shared init box width
    W0 = 1.65   # "Uniform ρ₀"
    WA = 2.00   # optimization box
    WB = 1.80   # intermediate result
    WC = 2.00   # second optim (warm row)
    WO = 1.80   # outcome box

    X0    = 1.85                          # init ρ₀ centre (both rows)
    # cold-start
    XC_A  = X0 + W0/2 + GAP + WA/2       # 3-physics block
    XC_O  = XC_A + WA/2 + GAP + WO/2     # cold outcome
    # warm-start
    XW_A  = X0 + W0/2 + GAP + WA/2       # 2-physics block (same x as cold)
    XW_B  = XW_A + WA/2 + GAP + WB/2     # converged ρ*
    XW_C  = XW_B + WB/2 + GAP + WC/2     # 3-physics refinement
    XW_O  = XW_C + WC/2 + GAP + WO/2     # warm outcome

    # ------------------------------------------------------------------
    # COLD-START row
    # ------------------------------------------------------------------
    rbox(ax, X0, Y_C, W0, BH,
         r'Uniform $\rho_0$', sublabel=r'$\rho_0 = 0.5$',
         fc=C_GRAY, tc='white')

    harrow(ax, X0 + W0/2, Y_C, XC_A - WA/2, color=C_DARK, lw=1.4)

    rbox(ax, XC_A, Y_C, WA, BH,
         '3-Physics', sublabel='Optimization',
         fc=C_RED, tc='white', bold=True)

    harrow(ax, XC_A + WA/2, Y_C, XC_O - WO/2, color=C_DARK, lw=1.4)

    rbox(ax, XC_O, Y_C, WO, BH,
         'Conflicting\ngradients', fc=C_RED, tc='white', fs=9.8)

    # "X" outcome symbol + text  (using DejaVu Sans for glyph support)
    ax.text(XC_O + WO/2 + 0.50, Y_C + 0.05,
            u'\u2717', ha='center', va='center',
            fontsize=20, color=C_RED, fontweight='bold',
            fontfamily='DejaVu Sans')
    ax.text(XC_O + WO/2 + 0.50, Y_C - 0.45,
            'All metrics\ndegrade',
            ha='center', va='center', fontsize=8.8, color=C_RED)

    # ------------------------------------------------------------------
    # WARM-START row
    # ------------------------------------------------------------------
    rbox(ax, X0, Y_W, W0, BH,
         r'Uniform $\rho_0$', sublabel=r'$\rho_0 = 0.5$',
         fc=C_GRAY, tc='white')

    harrow(ax, X0 + W0/2, Y_W, XW_A - WA/2, color=C_DARK, lw=1.4)

    rbox(ax, XW_A, Y_W, WA, BH,
         '2-Physics', sublabel='Optimization',
         fc=C_BLUE, tc='white', bold=True)

    harrow(ax, XW_A + WA/2, Y_W, XW_B - WB/2, color=C_DARK, lw=1.4)

    rbox(ax, XW_B, Y_W, WB, BH,
         r'Converged $\rho^*$', sublabel='(thermal-fluidic)',
         fc=C_ORANGE, tc='white', fs=9.8)

    harrow(ax, XW_B + WB/2, Y_W, XW_C - WC/2, color=C_DARK, lw=1.4)

    rbox(ax, XW_C, Y_W, WC, BH,
         '3-Physics', sublabel='Refinement',
         fc=C_GREEN, tc='white', bold=True)

    harrow(ax, XW_C + WC/2, Y_W, XW_O - WO/2, color=C_DARK, lw=1.4)

    rbox(ax, XW_O, Y_W, WO, BH,
         'All metrics\nimprove', fc=C_GREEN, tc='white', fs=9.8, bold=True)

    # Checkmark symbol
    ax.text(XW_O + WO/2 + 0.50, Y_W + 0.05,
            u'\u2713', ha='center', va='center',
            fontsize=20, color=C_GREEN, fontweight='bold',
            fontfamily='DejaVu Sans')

    # ------------------------------------------------------------------
    # Stage labels below warm row
    # ------------------------------------------------------------------
    ax.annotate('Stage 1', xy=(XW_A, Y_W - BH/2),
                xytext=(XW_A, Y_W - BH/2 - 0.38),
                ha='center', va='top', fontsize=9, color=C_BLUE,
                arrowprops=dict(arrowstyle='-', color=C_BLUE, lw=0.8))
    ax.annotate('Stage 2', xy=(XW_C, Y_W - BH/2),
                xytext=(XW_C, Y_W - BH/2 - 0.38),
                ha='center', va='top', fontsize=9, color=C_GREEN,
                arrowprops=dict(arrowstyle='-', color=C_GREEN, lw=0.8))

    # ------------------------------------------------------------------
    # "vs." vertical connector between rows
    # ------------------------------------------------------------------
    mid_y = (Y_C + Y_W) / 2
    ax.annotate('', xy=(0.80, Y_W + BH/2 + 0.42 + 0.05),
                xytext=(0.80, Y_C - BH/2 - 0.42 - 0.05),
                arrowprops=dict(arrowstyle='<->', color='#999999',
                                lw=1.0, mutation_scale=9))
    ax.text(0.80, mid_y, 'vs.',
            ha='center', va='center', fontsize=10,
            color='#888888', fontstyle='italic',
            bbox=dict(facecolor='white', edgecolor='none', pad=1.5))

    fig.tight_layout(pad=0.5)
    base = os.path.join(OUT_DIR, 'fig0_warmstart_strategy')
    fig.savefig(base + '.pdf', bbox_inches='tight')
    fig.savefig(base + '.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved  {base}.pdf / .png')


# ===========================================================================
# Main
# ===========================================================================
if __name__ == '__main__':
    print('Generating methodology overview figures...')
    make_framework_overview()
    make_warmstart_strategy()
    print('Done.')
