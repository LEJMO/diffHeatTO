"""Generate software architecture diagram for the diffHeatTO paper.

Produces:
  fig_software_arch.{pdf,png}  -- Modular software architecture of the
                                  differentiable multi-physics framework

Run:
  cd D:/JM/ResearchManager/diffHeatTO
  python -m src.analysis.generate_arch_figure
"""
import os
import sys

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "text.usetex": False,
        "mathtext.fontset": "dejavuserif",
    }
)

# ---------------------------------------------------------------------------
# Color palette -- blue/gray, professional, muted
# ---------------------------------------------------------------------------
C_SOLVER = "#3B6FA0"       # Steel blue
C_OPT = "#2E5266"          # Dark teal
C_CHAIN = "#3D7A56"        # Forest green
C_POST = "#5F5F5F"         # Gray
C_VJP = "#8B4513"          # Saddle brown
C_FWD = "#2C5F8A"          # Forward arrow blue
C_BWD = "#B03A2E"          # Backward arrow red
C_BORDER = "#333333"       # Dark border
C_BG = "#FAFAFA"           # Background
C_WHITE = "#FFFFFF"
C_EXT = "#7A7A7A"          # Extension dashed box

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "paper",
    "figures",
)
os.makedirs(OUT_DIR, exist_ok=True)


# ===========================================================================
# Drawing primitives
# ===========================================================================

def box(ax, cx, cy, w, h, fc, ec=C_BORDER, lw=1.1, zorder=3,
        ls="-", pad=0.08):
    """Rounded rectangle centered at (cx, cy)."""
    p = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad={pad}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        zorder=zorder, linestyle=ls,
    )
    ax.add_patch(p)
    return p


def label(ax, x, y, s, fs=9.0, c=C_WHITE, ha="center", va="center",
          fw="normal", fi="normal", fm=None, z=5):
    kw = dict(ha=ha, va=va, fontsize=fs, color=c, fontweight=fw,
              fontstyle=fi, zorder=z)
    if fm:
        kw["family"] = fm
    return ax.text(x, y, s, **kw)


def arw(ax, x0, y0, x1, y1, c=C_FWD, lw=1.4, ms=11, style="->", z=2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=c, lw=lw,
                                mutation_scale=ms),
                zorder=z)


def bg_region(ax, x, y, w, h, fc="#F0F3F6", ec="#AAA", lw=0.8, alpha=0.5):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.06",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        linestyle="-", alpha=alpha, zorder=0,
    )
    ax.add_patch(p)


# ===========================================================================
# Main figure generation
# ===========================================================================

def generate_software_architecture():
    # Canvas -- slightly taller to give breathing room
    W, H = 7.2, 7.6
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)

    # ------------------------------------------------------------------
    # Vertical layer positions (top to bottom)
    # ------------------------------------------------------------------
    L = 0.25       # left margin
    R = W - 0.25   # right margin
    MX = W / 2     # horizontal midpoint = 3.6

    # Y-centers of the four module bands (spread out more)
    Y4 = 6.55      # Optimization Module
    Y3 = 5.00      # Physics Chain Compositor
    Y2 = 3.15      # Solver Modules
    Y1 = 1.55      # Sparse Solver highlight
    Y0 = 0.45      # Post-processing

    BW = R - L      # band width

    # ==================================================================
    # LAYER 4: Optimization Module (topmost)
    # ==================================================================
    bg_region(ax, L, Y4 - 0.52, BW, 1.06, fc="#E8EDF2", ec="#8899AA")

    label(ax, L + 0.10, Y4 + 0.44, "Optimization Module",
          fs=10.5, c=C_OPT, fw="bold", ha="left")
    label(ax, L + 0.10, Y4 + 0.24, "optimization/",
          fs=7.5, c="#777777", ha="left", fi="italic", fm="monospace")

    # Sub-boxes: SIMP, Filter, Heaviside, MMA
    ow, oh = 1.30, 0.50
    ogap = 0.15
    n_opt = 4
    total_ow = n_opt * ow + (n_opt - 1) * ogap
    ox0 = MX - total_ow / 2 + ow / 2
    opt_cx = [ox0 + i * (ow + ogap) for i in range(n_opt)]
    opt_y = Y4 - 0.18

    opt_labels = ["SIMP\nPenalization", "Density\nFilter",
                  "Heaviside\nProjection", "MMA\nOptimizer"]
    for cx, lbl in zip(opt_cx, opt_labels):
        box(ax, cx, opt_y, ow, oh, fc=C_OPT, ec="#1D3545")
        label(ax, cx, opt_y, lbl, fs=8.5, c=C_WHITE)

    for i in range(n_opt - 1):
        arw(ax, opt_cx[i] + ow / 2 + 0.01, opt_y,
            opt_cx[i + 1] - ow / 2 - 0.01, opt_y,
            c="#4A6A7A", lw=1.0, ms=8)

    # ==================================================================
    # LAYER 3: Physics Chain Compositor
    # ==================================================================
    bg_region(ax, L, Y3 - 0.60, BW, 1.22, fc="#E6EDE8", ec="#6B8B6B")

    label(ax, L + 0.10, Y3 + 0.52, "Physics Chain Compositor",
          fs=10.5, c=C_CHAIN, fw="bold", ha="left")
    label(ax, L + 0.10, Y3 + 0.32, "coupled.py",
          fs=7.5, c="#777777", ha="left", fi="italic", fm="monospace")

    # Chain boxes: [Fluid] -> [Thermal] -> [Structural] -> [+ New Physics]
    cw, ch = 1.15, 0.40
    cgap = 0.22
    chain_labels = ["Fluid", "Thermal", "Structural"]
    n_chain = 3

    # Center the 3 main boxes + extension box across the band
    # Extension box is 0.85 wide with same gap
    ew = 0.85
    total_cw = n_chain * cw + (n_chain - 1) * cgap + cgap + ew
    cx0 = MX - total_cw / 2 + cw / 2
    chain_cx = [cx0 + i * (cw + cgap) for i in range(n_chain)]
    ext_cx = chain_cx[-1] + cw / 2 + cgap + ew / 2

    cy = Y3 - 0.16

    # rho input label
    rho_x = chain_cx[0] - cw / 2 - 0.42
    label(ax, rho_x, cy, r"$\rho$", fs=12, c=C_BORDER, fw="bold")
    arw(ax, rho_x + 0.14, cy, chain_cx[0] - cw / 2 - 0.02, cy,
        c=C_FWD, lw=1.3, ms=10)

    # Main chain boxes
    for cx, lbl in zip(chain_cx, chain_labels):
        box(ax, cx, cy, cw, ch, fc="#4A7EA8", ec="#2A5070")
        label(ax, cx, cy, lbl, fs=9.0, c=C_WHITE, fw="bold")

    # Arrows between chain boxes
    chain_data = [r"$\mathbf{u}, p$", r"$T$"]
    for i in range(n_chain - 1):
        x0 = chain_cx[i] + cw / 2 + 0.01
        x1 = chain_cx[i + 1] - cw / 2 - 0.01
        xm = (x0 + x1) / 2
        arw(ax, x0, cy, x1, cy, c=C_FWD, lw=1.3, ms=10)
        label(ax, xm, cy + 0.16, chain_data[i],
              fs=8.5, c=C_FWD, va="bottom")

    # Arrow from last chain box to extension
    arw(ax, chain_cx[-1] + cw / 2 + 0.01, cy,
        ext_cx - ew / 2 - 0.01, cy,
        c=C_EXT, lw=1.1, ms=9, style="-|>")

    # Extension dashed box: "+ New Physics"
    box(ax, ext_cx, cy, ew, ch, fc=C_BG, ec=C_EXT, lw=1.4, ls="--", zorder=4)
    label(ax, ext_cx, cy + 0.06, "+ New", fs=7.5, c="#555555")
    label(ax, ext_cx, cy - 0.09, "Physics", fs=7.5, c="#555555")
    label(ax, ext_cx, cy + ch / 2 + 0.06, "plugin interface",
          fs=6.5, c="#888888", fi="italic")

    # Open-closed annotation below chain
    label(ax, MX, Y3 - 0.50,
          "Open\u2013closed principle: add new physics without modifying existing code",
          fs=7.5, c="#667766", fi="italic")

    # ==================================================================
    # LAYER 2: Solver Modules
    # ==================================================================
    bg_region(ax, L, Y2 - 0.72, BW, 1.44, fc="#E3E9EF", ec="#7A8FA0")

    label(ax, L + 0.10, Y2 + 0.62, "Solver Modules",
          fs=10.5, c=C_SOLVER, fw="bold", ha="left")
    label(ax, L + 0.10, Y2 + 0.42, "solvers/",
          fs=7.5, c="#777777", ha="left", fi="italic", fm="monospace")

    # Three solver boxes
    sw, sh = 1.85, 0.82
    sgap = 0.20
    total_sw = 3 * sw + 2 * sgap
    sx0 = MX - total_sw / 2 + sw / 2
    sv_cx = [sx0 + i * (sw + sgap) for i in range(3)]
    sy = Y2 - 0.10

    solvers = [
        ("Stokes\u2013Brinkman\nFluid Solver", "fluid.py"),
        ("Convection\u2013Diffusion\nHeat Transfer", "thermal.py"),
        ("Thermoelasticity\nStructural Solver", "structural.py"),
    ]

    for cx, (lbl, fname) in zip(sv_cx, solvers):
        box(ax, cx, sy, sw, sh, fc=C_SOLVER, ec="#264D73")
        # Two-line label
        label(ax, cx, sy + 0.05, lbl, fs=8.8, c=C_WHITE)
        # File name at bottom of box
        label(ax, cx, sy - sh / 2 + 0.13, fname,
              fs=7.0, c="#B0C8E0", fi="italic", fm="monospace")
        # Custom VJP badge (top-right)
        bx = cx + sw / 2 - 0.42
        by = sy + sh / 2 - 0.12
        box(ax, bx, by, 0.72, 0.18, fc=C_VJP, ec="#5C2E0A",
            lw=0.9, zorder=6, pad=0.03)
        label(ax, bx, by, "custom VJP", fs=6.5, c=C_WHITE, fw="bold", z=7)

    # Arrows between solvers
    sv_data = [r"$\mathbf{u}, p$", r"$T(\mathbf{x})$"]
    for i in range(2):
        x0 = sv_cx[i] + sw / 2 + 0.01
        x1 = sv_cx[i + 1] - sw / 2 - 0.01
        xm = (x0 + x1) / 2
        arw(ax, x0, sy, x1, sy, c=C_FWD, lw=1.5, ms=12)
        label(ax, xm, sy + 0.12, sv_data[i], fs=8.0, c=C_FWD, va="bottom")

    # ==================================================================
    # Sparse Solver + Custom VJP highlight (standalone below solvers)
    # ==================================================================
    vjp_w = 4.0
    box(ax, MX, Y1, vjp_w, 0.50, fc="#F5EDE3", ec=C_VJP,
        lw=1.6, zorder=4, pad=0.10)
    label(ax, MX, Y1 + 0.08, "Sparse Solver + Custom VJP",
          fs=9.5, c="#3A1F08", fw="bold")
    label(ax, MX, Y1 - 0.12,
          "scipy.sparse  |  pyamg  |  jax.custom_vjp",
          fs=7.5, c="#6B4B2B", fi="italic", fm="monospace")

    # Thin downward arrows from each solver to VJP highlight
    for cx in sv_cx:
        arw(ax, cx, sy - sh / 2 - 0.01, cx, Y1 + 0.27,
            c=C_VJP, lw=0.8, ms=7)

    # ==================================================================
    # LAYER 0: Data Generation & Post-processing (bottom)
    # ==================================================================
    bg_region(ax, L, Y0 - 0.36, BW, 0.80, fc="#EFEFEF", ec="#999999")

    label(ax, L + 0.10, Y0 + 0.34, "Data Generation & Post-processing",
          fs=10.5, c=C_POST, fw="bold", ha="left")
    label(ax, L + 0.10, Y0 + 0.14, "utils/  |  benchmarks/  |  surrogate/",
          fs=7.5, c="#888888", ha="left", fi="italic", fm="monospace")

    pw, ph = 1.55, 0.38
    pgap = 0.18
    total_pw = 3 * pw + 2 * pgap
    px0 = MX - total_pw / 2 + pw / 2
    pp_cx = [px0 + i * (pw + pgap) for i in range(3)]
    pp_labels = [
        "Batch Runner\n& Benchmarks",
        "Visualization\n& Metrics",
        "Surrogate Data\nGeneration",
    ]
    for cx, lbl in zip(pp_cx, pp_labels):
        box(ax, cx, Y0 - 0.16, pw, ph, fc=C_POST, ec="#444444")
        label(ax, cx, Y0 - 0.16, lbl, fs=7.8, c=C_WHITE)

    # ==================================================================
    # VERTICAL FORWARD / BACKWARD ARROWS
    # ==================================================================
    # Use consistent x-positions for forward (left) and backward (right)
    fx = 1.95   # forward x
    bx = 5.35   # backward x

    # --- Optimization -> Chain ---
    y_otop_bot = opt_y - oh / 2 - 0.03
    y_chain_top = Y3 + 0.62
    arw(ax, fx, y_otop_bot, fx, y_chain_top, c=C_FWD, lw=1.8, ms=13)
    label(ax, fx + 0.08, (y_otop_bot + y_chain_top) / 2,
          r"$\tilde{\rho}$  (filtered)", fs=8.0, c=C_FWD, ha="left")

    # --- Chain -> Solvers ---
    y_chain_bot = Y3 - 0.60
    y_solv_top = Y2 + 0.72
    arw(ax, fx, y_chain_bot, fx, y_solv_top, c=C_FWD, lw=1.8, ms=13)
    label(ax, fx + 0.08, (y_chain_bot + y_solv_top) / 2,
          "forward solve", fs=7.5, c=C_FWD, ha="left", fi="italic")

    # --- Solvers -> Chain (backward) ---
    arw(ax, bx, y_solv_top, bx, y_chain_bot, c=C_BWD, lw=1.8, ms=13)
    label(ax, bx - 0.08, (y_chain_bot + y_solv_top) / 2,
          "AD gradients", fs=7.5, c=C_BWD, ha="right", fi="italic")

    # --- Chain -> Optimization (backward) ---
    arw(ax, bx, y_chain_top, bx, y_otop_bot, c=C_BWD, lw=1.8, ms=13)
    label(ax, bx - 0.08, (y_otop_bot + y_chain_top) / 2,
          r"$\nabla_\rho f$  (jax.grad)", fs=8.0, c=C_BWD, ha="right")

    # ==================================================================
    # LEGEND (top-right)
    # ==================================================================
    lx, ly = 5.50, 7.30
    arw(ax, lx, ly, lx + 0.50, ly, c=C_FWD, lw=1.5, ms=10)
    label(ax, lx + 0.58, ly, "Forward pass", fs=8.0, c=C_FWD, ha="left")
    arw(ax, lx, ly - 0.22, lx + 0.50, ly - 0.22, c=C_BWD, lw=1.5, ms=10)
    label(ax, lx + 0.58, ly - 0.22, "Reverse-mode AD",
          fs=8.0, c=C_BWD, ha="left")

    # ==================================================================
    # Footer: JAX ecosystem
    # ==================================================================
    label(ax, R - 0.05, Y0 - 0.42,
          "JAX ecosystem:  jax.jit  |  jax.grad  |  jax.vmap",
          fs=7.0, c="#AAAAAA", ha="right", fi="italic", fm="monospace")

    # ==================================================================
    # Save
    # ==================================================================
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    for ext in ("png", "pdf"):
        fpath = os.path.join(OUT_DIR, f"fig_software_arch.{ext}")
        fig.savefig(fpath, dpi=300, bbox_inches="tight",
                    facecolor=fig.get_facecolor(), edgecolor="none")
        print(f"Saved: {fpath}")
    plt.close(fig)


if __name__ == "__main__":
    generate_software_architecture()
