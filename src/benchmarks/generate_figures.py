"""Generate paper-quality figures from benchmark results.

Creates:
1. Design topology comparison (2p vs 3p)
2. Pareto front plot
3. Convergence history
4. Mesh convergence study summary

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.generate_figures
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

os.makedirs('results/figures', exist_ok=True)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def elem_grid(rho_flat, nelx, nely):
    """Reshape flat element array to 2D grid for imshow."""
    vals = np.array(rho_flat).reshape(nelx, nely)
    return vals.T[::-1, :]


# ================================================================
# Figure 1: Design topology comparison (2p vs 3p) on 30x15
# ================================================================
def fig_design_comparison():
    data = load_json('results/benchmark_v3_30x15.json')
    nelx = data['config']['nelx']
    nely = data['config']['nely']

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))

    for ax, case, title in [
        (axes[0], data['case_2p'], '2-Physics (Thermal-Fluidic)'),
        (axes[1], data['case_3p'], '3-Physics (Thermal-Fluidic-Structural)'),
    ]:
        rho = elem_grid(case['rho'], nelx, nely)
        im = ax.imshow(rho, cmap='binary', vmin=0, vmax=1, aspect='equal',
                       extent=[0, 2, 0, 1])
        m = case['metrics']
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')

        # Annotate key metrics
        txt = (f"R_th = {m['thermal_resistance']:.1f} K\n"
               f"σ_max = {m['max_von_mises']/1e6:.1f} MPa\n"
               f"C = {m['compliance']:.0f}\n"
               f"VF = {m['volume_fraction']:.3f}")
        ax.text(0.02, 0.98, txt, transform=ax.transAxes,
                verticalalignment='top', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    plt.colorbar(im, ax=axes, label='Density ρ', shrink=0.8)
    plt.suptitle(f'Design Topology Comparison ({nelx}×{nely} mesh, VF=0.4)',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/figures/fig1_design_comparison.png', dpi=300,
                bbox_inches='tight')
    plt.close()
    print("Fig 1: Design comparison saved")


# ================================================================
# Figure 2: Pareto front (R_th vs max_von_mises)
# ================================================================
def fig_pareto_front():
    data = load_json('results/benchmark_pareto_30x15.json')
    points = data['pareto_points']

    w_values = [p['w_struct'] for p in points]
    r_th = [p['thermal_resistance'] for p in points]
    vm = [p['max_von_mises'] / 1e6 for p in points]

    fig, ax = plt.subplots(figsize=(7, 5))

    # Color by structural weight
    sc = ax.scatter(r_th, vm, c=w_values, cmap='viridis', s=120, zorder=5,
                    edgecolors='black', linewidth=1.0)

    # Label each point
    for i, w in enumerate(w_values):
        offset = (5, 5) if i != 4 else (5, -15)  # w=0.20 is special
        ax.annotate(f'w={w:.2f}', (r_th[i], vm[i]),
                   textcoords="offset points", xytext=offset,
                   fontsize=8, fontweight='bold' if w == 0.20 else 'normal')

    # Highlight best point
    best_idx = 4  # w=0.20
    ax.scatter([r_th[best_idx]], [vm[best_idx]], c='red', s=200, marker='*',
               zorder=10, label=f'Best (w=0.20)')

    ax.set_xlabel('Thermal Resistance (K)', fontsize=12)
    ax.set_ylabel('Max Von Mises Stress (MPa)', fontsize=12)
    ax.set_title('Pareto Sweep: Thermal vs Structural Trade-off\n'
                 f'30×15 mesh, 150 iterations, q_heat=5000 W/m²',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    cbar = plt.colorbar(sc, ax=ax, label='Structural Weight (w_struct)')
    plt.tight_layout()
    plt.savefig('results/figures/fig2_pareto_front.png', dpi=300,
                bbox_inches='tight')
    plt.close()
    print("Fig 2: Pareto front saved")


# ================================================================
# Figure 3: Convergence history (2p vs 3p)
# ================================================================
def fig_convergence():
    data = load_json('results/benchmark_v3_30x15.json')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for case_key, label, color in [
        ('case_2p', '2-Physics', '#2196F3'),
        ('case_3p', '3-Physics', '#F44336'),
    ]:
        hist = data[case_key]['history']
        iters = list(range(len(hist)))

        # Extract objective values
        objs = [h['objective'] for h in hist]
        vfs = [h['volume_fraction'] for h in hist]

        axes[0].plot(iters, objs, label=label, color=color, linewidth=1.5)
        axes[1].plot(iters, vfs, label=label, color=color, linewidth=1.5)

    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Objective Value')
    axes[0].set_title('Objective Convergence')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale('log')

    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Volume Fraction')
    axes[1].set_title('Volume Fraction History')
    axes[1].axhline(y=0.4, color='gray', linestyle='--', alpha=0.5, label='Target')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Optimization Convergence (30×15 mesh)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/figures/fig3_convergence.png', dpi=300,
                bbox_inches='tight')
    plt.close()
    print("Fig 3: Convergence saved")


# ================================================================
# Figure 4: Metrics comparison bar chart
# ================================================================
def fig_metrics_comparison():
    data = load_json('results/benchmark_v3_30x15.json')
    m2 = data['case_2p']['metrics']
    m3 = data['case_3p']['metrics']

    metrics = ['thermal_resistance', 'compliance', 'max_von_mises', 'pressure_drop']
    labels = ['R_thermal (K)', 'Compliance (N·m)', 'Max σ_vm (Pa)', 'ΔP']

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes = axes.flatten()

    for i, (key, label) in enumerate(zip(metrics, labels)):
        v2 = m2[key]
        v3 = m3[key]
        change = (v3 - v2) / abs(v2) * 100

        bars = axes[i].bar(['2-Physics', '3-Physics'], [v2, v3],
                          color=['#2196F3', '#F44336'], edgecolor='black',
                          linewidth=0.8)
        axes[i].set_ylabel(label)
        axes[i].set_title(f'{label}\n({change:+.1f}%)',
                         fontsize=10, fontweight='bold')

        # Add value labels
        for bar, val in zip(bars, [v2, v3]):
            axes[i].text(bar.get_x() + bar.get_width()/2., bar.get_height() * 1.01,
                        f'{val:.4g}', ha='center', va='bottom', fontsize=8)

    plt.suptitle('Performance Metrics: 2-Physics vs 3-Physics (30×15)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/figures/fig4_metrics_comparison.png', dpi=300,
                bbox_inches='tight')
    plt.close()
    print("Fig 4: Metrics comparison saved")


# ================================================================
# Figure 5: Pareto sweep designs (all 6 weight values)
# ================================================================
def fig_pareto_designs():
    data = load_json('results/benchmark_pareto_30x15.json')
    nelx = data['config']['nelx']
    nely = data['config']['nely']
    points = data['pareto_points']

    fig, axes = plt.subplots(2, 3, figsize=(12, 5.5))
    axes = axes.flatten()

    for i, (ax, pt) in enumerate(zip(axes, points)):
        rho = elem_grid(pt['rho'], nelx, nely)
        ax.imshow(rho, cmap='binary', vmin=0, vmax=1, aspect='equal',
                 extent=[0, 2, 0, 1])
        w = pt['w_struct']
        rth = pt['thermal_resistance']
        vm = pt['max_von_mises'] / 1e6
        best = " *" if w == 0.20 else ""
        ax.set_title(f'w={w:.2f}{best}\nR_th={rth:.1f} K, σ={vm:.0f} MPa',
                    fontsize=9, fontweight='bold' if w == 0.20 else 'normal')
        if i >= 3:
            ax.set_xlabel('x (m)')
        if i % 3 == 0:
            ax.set_ylabel('y (m)')

    plt.suptitle('Design Topologies for Different Structural Weights\n'
                 '(30×15 mesh, *=best trade-off point)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/figures/fig5_pareto_designs.png', dpi=300,
                bbox_inches='tight')
    plt.close()
    print("Fig 5: Pareto designs saved")


if __name__ == '__main__':
    print("Generating paper-quality figures...")
    fig_design_comparison()
    fig_pareto_front()
    fig_convergence()
    fig_metrics_comparison()
    fig_pareto_designs()
    print("\nAll figures saved to results/figures/")
