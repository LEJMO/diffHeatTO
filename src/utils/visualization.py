"""Visualization utilities for topology optimization results.

All functions produce paper-quality figures at 300+ DPI.
Colormaps: 'binary' for density, 'RdYlBu_r' for temperature.
All text labels are in English.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_numpy(arr):
    """Convert JAX array or any array-like to a plain NumPy array."""
    try:
        import jax.numpy as jnp
        if isinstance(arr, jnp.ndarray):
            return np.array(arr)
    except ImportError:
        pass
    return np.asarray(arr)


def _elem_grid(values, nelx, nely):
    """Reshape flat element-level array (row-major, nelx x nely) to 2-D grid.

    The mesh is ordered so element index e = ix * nely + iy, where
    ix in [0, nelx) is the x-index and iy in [0, nely) is the y-index.
    We return a (nelx, nely) array and transpose it so that the image
    has x horizontal and y vertical (origin at lower-left).
    """
    vals = _to_numpy(values).reshape(nelx, nely)
    # Transpose: rows=y, cols=x; flip rows so y=0 is at the bottom
    return vals.T[::-1, :]


def _aspect(nelx, nely, lx=None, ly=None):
    """Compute display aspect ratio (width : height) for the domain."""
    if lx is not None and ly is not None:
        return lx / ly
    # Fall back to element count ratio
    return nelx / nely


def _savefig(fig, save_path, dpi=300):
    """Save or display the figure."""
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot_design(rho, nelx, nely, title=None, save_path=None,
                lx=None, ly=None):
    """Plot the density field as a 2-D heatmap.

    Solid material (rho=1) is rendered dark; fluid/void (rho=0) is light,
    consistent with the 'binary' colormap convention used in TO literature.

    Args:
        rho:        (n_elem,) element density array. Can be a JAX array.
        nelx:       Number of elements in x-direction.
        nely:       Number of elements in y-direction.
        title:      Optional figure title string.
        save_path:  File path to save the figure (PNG/PDF/…).
                    If None, the figure is displayed interactively.
        lx:         Physical domain length in x (used for aspect ratio).
        ly:         Physical domain length in y (used for aspect ratio).
    """
    grid = _elem_grid(rho, nelx, nely)   # (nely, nelx)
    aspect = _aspect(nelx, nely, lx, ly)

    fig_w = 6.0
    fig_h = fig_w / aspect + 0.8  # extra for colorbar
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(
        grid,
        cmap='binary',
        vmin=0.0,
        vmax=1.0,
        aspect='auto',
        extent=[0, nelx, 0, nely],
        interpolation='nearest',
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Density $\\rho$ [-]', fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    ax.set_xlabel('x [elements]', fontsize=11)
    ax.set_ylabel('y [elements]', fontsize=11)
    ax.tick_params(labelsize=9)

    if title is not None:
        ax.set_title(title, fontsize=12, fontweight='bold')
    else:
        ax.set_title('Optimized Density Field', fontsize=12, fontweight='bold')

    plt.tight_layout()
    _savefig(fig, save_path, dpi=300)


def plot_temperature(temperature, nodes, nelx, nely,
                     title=None, save_path=None, lx=None, ly=None,
                     unit='K'):
    """Plot the nodal temperature field on the structured quad mesh.

    The temperature is defined at the (nelx+1)*(nely+1) nodes.  It is
    interpolated to the element centroids for a smooth image plot.

    Args:
        temperature: (n_nodes,) nodal temperature array.
        nodes:       (n_nodes, 2) node coordinate array (x, y).
        nelx:        Number of elements in x-direction.
        nely:        Number of elements in y-direction.
        title:       Optional figure title.
        save_path:   Save path; if None, displays interactively.
        lx:          Physical domain length x (for axis labels & aspect).
        ly:          Physical domain length y.
        unit:        Temperature unit string for colorbar label (default 'K').
    """
    T = _to_numpy(temperature)
    xy = _to_numpy(nodes)

    # Interpolate nodal values to element centroids using bilinear averaging
    # On a structured (nelx+1)*(nely+1) grid, nodes are ordered as
    # node = ix * (nely+1) + iy  (matching fem.create_mesh)
    nx, ny = nelx + 1, nely + 1
    T_grid_nodes = T.reshape(nx, ny)           # (nx, ny) nodal grid

    # Average 4 corner nodes → element centroid value
    T_elem = 0.25 * (
        T_grid_nodes[0:nelx, 0:nely]
        + T_grid_nodes[1:nelx+1, 0:nely]
        + T_grid_nodes[1:nelx+1, 1:nely+1]
        + T_grid_nodes[0:nelx, 1:nely+1]
    )  # (nelx, nely)

    # Rearrange to image orientation: rows=y (flipped), cols=x
    grid = T_elem.T[::-1, :]

    aspect = _aspect(nelx, nely, lx, ly)
    fig_w = 6.5
    fig_h = fig_w / aspect + 0.8
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    if lx is not None and ly is not None:
        extent = [0, lx, 0, ly]
        ax.set_xlabel('x [m]', fontsize=11)
        ax.set_ylabel('y [m]', fontsize=11)
    else:
        extent = [0, nelx, 0, nely]
        ax.set_xlabel('x [elements]', fontsize=11)
        ax.set_ylabel('y [elements]', fontsize=11)

    im = ax.imshow(
        grid,
        cmap='RdYlBu_r',
        aspect='auto',
        extent=extent,
        interpolation='bilinear',
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f'Temperature [{unit}]', fontsize=11)
    cbar.ax.tick_params(labelsize=9)
    ax.tick_params(labelsize=9)

    if title is not None:
        ax.set_title(title, fontsize=12, fontweight='bold')
    else:
        ax.set_title('Temperature Distribution', fontsize=12, fontweight='bold')

    plt.tight_layout()
    _savefig(fig, save_path, dpi=300)


def plot_convergence(history, save_path=None, obj_label='Objective',
                     obj_unit=None):
    """Plot objective value and volume fraction vs. iteration (dual y-axis).

    Args:
        history:    List of dicts produced by
                    ``optimizer.run_topology_optimization``.
                    Each dict must have keys 'iteration', 'objective',
                    'volume_fraction'.  Optional key 'change'.
        save_path:  Save path; if None, displays interactively.
        obj_label:  Label for the objective axis (e.g., 'Thermal Resistance').
        obj_unit:   Physical unit string appended to y-axis label, e.g. 'K/W'.
    """
    iters = [r['iteration'] for r in history]
    objs  = [r['objective'] for r in history]
    vfs   = [r['volume_fraction'] for r in history]
    has_change = 'change' in history[0]
    changes = [r['change'] for r in history] if has_change else None

    # ------------------------------------------------------------------ layout
    if has_change:
        fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
        ax_obj, ax_ch = axes
    else:
        fig, ax_obj = plt.subplots(figsize=(7, 4))

    color_obj = '#d62728'   # red
    color_vf  = '#1f77b4'   # blue

    # ---------------------------------------------------------------- top plot
    ax_obj.plot(iters, objs, color=color_obj, linewidth=1.8,
                label=obj_label, zorder=3)
    ax_obj.set_ylabel(
        f'{obj_label}{" [" + obj_unit + "]" if obj_unit else ""}',
        color=color_obj, fontsize=11
    )
    ax_obj.tick_params(axis='y', labelcolor=color_obj, labelsize=9)
    ax_obj.tick_params(axis='x', labelsize=9)
    ax_obj.yaxis.set_major_locator(MaxNLocator(6))
    ax_obj.grid(True, linestyle='--', alpha=0.4)

    ax_vf = ax_obj.twinx()
    ax_vf.plot(iters, vfs, color=color_vf, linewidth=1.8,
               linestyle='--', label='Volume Fraction', zorder=2)
    ax_vf.set_ylabel('Volume Fraction [-]', color=color_vf, fontsize=11)
    ax_vf.tick_params(axis='y', labelcolor=color_vf, labelsize=9)
    ax_vf.set_ylim(0.0, 1.05)
    ax_vf.yaxis.set_major_locator(MaxNLocator(6))

    # Combined legend on primary axis
    lines1, labels1 = ax_obj.get_legend_handles_labels()
    lines2, labels2 = ax_vf.get_legend_handles_labels()
    ax_obj.legend(lines1 + lines2, labels1 + labels2,
                  loc='upper right', fontsize=9, framealpha=0.8)
    ax_obj.set_title('Convergence History', fontsize=12, fontweight='bold')

    # --------------------------------------------------------------- bot plot
    if has_change:
        ax_ch.semilogy(iters, changes, color='#2ca02c', linewidth=1.8)
        ax_ch.set_xlabel('Iteration', fontsize=11)
        ax_ch.set_ylabel('Max Design Change [-]', fontsize=11)
        ax_ch.tick_params(labelsize=9)
        ax_ch.grid(True, linestyle='--', alpha=0.4)
        ax_ch.axhline(y=1e-3, color='gray', linestyle=':', linewidth=1.2,
                      label='Convergence threshold (1e-3)')
        ax_ch.legend(fontsize=9, framealpha=0.8)
    else:
        ax_obj.set_xlabel('Iteration', fontsize=11)

    plt.tight_layout()
    _savefig(fig, save_path, dpi=300)


def plot_comparison(designs, titles, save_path=None,
                    nelx=None, nely=None, lx=None, ly=None,
                    suptitle=None):
    """Plot multiple density fields side by side for design comparison.

    Intended use: compare 2-physics vs 3-physics topology results.

    Args:
        designs: List of (n_elem,) density arrays (JAX or NumPy).
                 All designs must share the same nelx and nely.
        titles:  List of title strings, one per design.
        save_path: Save path; if None, displays interactively.
        nelx:    Elements in x (inferred from first design if omitted —
                 assumes square domain when not provided).
        nely:    Elements in y.
        lx:      Physical domain length x (optional).
        ly:      Physical domain length y (optional).
        suptitle: Optional overall figure title.
    """
    if len(designs) != len(titles):
        raise ValueError(
            f"Number of designs ({len(designs)}) must match number of "
            f"titles ({len(titles)})."
        )

    n = len(designs)

    # Infer grid dimensions if not provided
    if nelx is None or nely is None:
        n_elem = _to_numpy(designs[0]).size
        # Default: assume square-ish domain
        nely_inf = int(np.round(np.sqrt(n_elem)))
        nelx_inf = n_elem // nely_inf
        nelx = nelx if nelx is not None else nelx_inf
        nely = nely if nely is not None else nely_inf

    aspect = _aspect(nelx, nely, lx, ly)

    panel_w = 4.0
    panel_h = panel_w / aspect
    fig_w = panel_w * n + 0.6 * (n - 1) + 1.2  # gaps + colorbar space
    fig_h = panel_h + 1.2

    fig, axes = plt.subplots(1, n, figsize=(fig_w, fig_h),
                             layout='constrained')
    if n == 1:
        axes = [axes]

    ims = []
    for ax, rho, ttl in zip(axes, designs, titles):
        grid = _elem_grid(rho, nelx, nely)
        im = ax.imshow(
            grid,
            cmap='binary',
            vmin=0.0,
            vmax=1.0,
            aspect='auto',
            extent=[0, nelx, 0, nely],
            interpolation='nearest',
        )
        ims.append(im)
        ax.set_title(ttl, fontsize=11, fontweight='bold')
        ax.set_xlabel('x [elements]', fontsize=10)
        ax.tick_params(labelsize=8)

    axes[0].set_ylabel('y [elements]', fontsize=10)
    for ax in axes[1:]:
        ax.set_yticks([])

    # Shared colorbar at the right edge
    cbar = fig.colorbar(ims[-1], ax=axes, fraction=0.02, pad=0.02)
    cbar.set_label('Density $\\rho$ [-]', fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    if suptitle is not None:
        fig.suptitle(suptitle, fontsize=13, fontweight='bold')

    _savefig(fig, save_path, dpi=300)


def plot_field(field_values, nelx, nely, title,
               cmap='jet', save_path=None,
               unit=None, lx=None, ly=None,
               vmin=None, vmax=None):
    """Generic element-level field plotter (stress, velocity magnitude, etc.).

    Args:
        field_values: (n_elem,) element-level scalar field.
        nelx:         Number of elements in x-direction.
        nely:         Number of elements in y-direction.
        title:        Plot title (also used as colorbar label prefix).
        cmap:         Matplotlib colormap name.  Default 'jet'.
        save_path:    Save path; if None, displays interactively.
        unit:         Physical unit string for colorbar label, e.g. 'MPa'.
        lx:           Physical domain length x (optional).
        ly:           Physical domain length y (optional).
        vmin:         Colorscale minimum (auto if None).
        vmax:         Colorscale maximum (auto if None).
    """
    grid = _elem_grid(field_values, nelx, nely)

    aspect = _aspect(nelx, nely, lx, ly)
    fig_w = 6.5
    fig_h = fig_w / aspect + 0.8
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    if lx is not None and ly is not None:
        extent = [0, lx, 0, ly]
        ax.set_xlabel('x [m]', fontsize=11)
        ax.set_ylabel('y [m]', fontsize=11)
    else:
        extent = [0, nelx, 0, nely]
        ax.set_xlabel('x [elements]', fontsize=11)
        ax.set_ylabel('y [elements]', fontsize=11)

    im = ax.imshow(
        grid,
        cmap=cmap,
        aspect='auto',
        extent=extent,
        interpolation='bilinear',
        vmin=vmin,
        vmax=vmax,
    )

    cbar_label = title if unit is None else f'{title} [{unit}]'
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=11)
    cbar.ax.tick_params(labelsize=9)
    ax.tick_params(labelsize=9)
    ax.set_title(title, fontsize=12, fontweight='bold')

    plt.tight_layout()
    _savefig(fig, save_path, dpi=300)
