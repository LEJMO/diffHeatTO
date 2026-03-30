"""Visualize 2p vs 3p benchmark results.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.visualize_benchmark
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    with open('results/benchmark_2p_vs_3p.json') as f:
        data = json.load(f)

    cfg = data['config']
    nelx, nely = cfg['nelx'], cfg['nely']

    os.makedirs('results/figures', exist_ok=True)

    # --- 1. Design comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, case, title in zip(axes, ['case_2p', 'case_3p'],
                                ['2-Physics (Thermal-Fluidic)',
                                 '3-Physics (Thermal-Fluidic-Structural)']):
        rho = np.array(data[case]['rho']).reshape(nely, nelx)
        im = ax.imshow(1 - rho, cmap='gray', vmin=0, vmax=1,
                       origin='lower', aspect='equal')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('x elements')
        ax.set_ylabel('y elements')
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Density (dark=solid)')

    plt.tight_layout()
    plt.savefig('results/figures/design_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved design_comparison.png")

    # --- 2. Convergence ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, case, title, color in zip(axes, ['case_2p', 'case_3p'],
                                       ['2-Physics', '3-Physics'],
                                       ['#2196F3', '#F44336']):
        hist = data[case]['history']
        iters = [h['iteration'] for h in hist]
        objs = [h['objective'] for h in hist]
        vfs = [h['volume_fraction'] for h in hist]

        ax.plot(iters, objs, color=color, linewidth=1.5, label='Objective')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Objective', color=color)
        ax.tick_params(axis='y', labelcolor=color)
        ax.set_title(f'{title} Convergence', fontweight='bold')

        ax2 = ax.twinx()
        ax2.plot(iters, vfs, color='#4CAF50', linewidth=1.5, linestyle='--', label='Volume frac.')
        ax2.set_ylabel('Volume Fraction', color='#4CAF50')
        ax2.tick_params(axis='y', labelcolor='#4CAF50')
        ax2.axhline(y=cfg['volfrac'], color='#4CAF50', linestyle=':', alpha=0.5)

    plt.tight_layout()
    plt.savefig('results/figures/convergence.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved convergence.png")

    # --- 3. Metrics bar chart ---
    m2 = data['case_2p']['metrics']
    m3 = data['case_3p']['metrics']

    metrics_to_plot = [
        ('thermal_resistance', 'Thermal\nResistance (K)', 1.0),
        ('T_max', 'T_max (K)', 1.0),
        ('pressure_drop', 'Pressure\nDrop', 1.0),
        ('compliance', 'Compliance', 1.0),
        ('max_von_mises', 'Max von\nMises (Pa)', 1e-6),  # scale to MPa
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(metrics_to_plot))
    width = 0.35

    vals_2p = [m2[k] * s for k, _, s in metrics_to_plot]
    vals_3p = [m3[k] * s for k, _, s in metrics_to_plot]
    labels = [l for _, l, _ in metrics_to_plot]

    # Normalize for comparison
    vals_2p_norm = np.array(vals_2p)
    vals_3p_norm = np.array(vals_3p)
    maxvals = np.maximum(vals_2p_norm, vals_3p_norm)
    maxvals[maxvals == 0] = 1
    vals_2p_norm = vals_2p_norm / maxvals
    vals_3p_norm = vals_3p_norm / maxvals

    bars1 = ax.bar(x - width/2, vals_2p_norm, width, label='2-Physics', color='#2196F3', alpha=0.8)
    bars2 = ax.bar(x + width/2, vals_3p_norm, width, label='3-Physics', color='#F44336', alpha=0.8)

    ax.set_ylabel('Normalized Value')
    ax.set_title('2-Physics vs 3-Physics: Metric Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.legend()
    ax.set_ylim(0, 1.3)

    # Add actual values on bars
    for bar, val in zip(bars1, vals_2p):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                f'{val:.1f}', ha='center', va='bottom', fontsize=7)
    for bar, val in zip(bars2, vals_3p):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                f'{val:.1f}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    plt.savefig('results/figures/metrics_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved metrics_comparison.png")

    # --- 4. Summary table ---
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"{'Metric':>25s} {'2-Physics':>15s} {'3-Physics':>15s} {'Change':>10s}")
    print("-" * 65)
    for key in ['thermal_resistance', 'T_max', 'pressure_drop',
                'compliance', 'max_von_mises', 'volume_fraction']:
        v2 = m2[key]
        v3 = m3[key]
        if abs(v2) > 1e-10:
            change = (v3 - v2) / abs(v2) * 100
            print(f"  {key:>23s}: {v2:13.4g}  {v3:13.4g}  {change:+8.1f}%")
    print("-" * 65)
    print(f"  2p time: {data['case_2p']['time_s']:.1f}s, 3p time: {data['case_3p']['time_s']:.1f}s")


if __name__ == '__main__':
    main()
