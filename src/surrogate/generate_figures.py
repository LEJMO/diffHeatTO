"""Generate paper figures for the surrogate training demonstration.

Produces:
  - fig_surrogate_examples.png: Ground truth vs predicted topologies (4 examples)
  - fig_surrogate_learning.png: Training curves + physical error summary

Usage:
    python -m src.surrogate.generate_figures
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Wong 2011 colorblind-friendly palette
WONG = {
    'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73',
    'red': '#D55E00', 'purple': '#CC79A7', 'cyan': '#56B4E9',
    'yellow': '#F0E442', 'black': '#000000',
}


def fig_surrogate_examples(predictions_path, results_path, outdir='paper/figures'):
    """4 examples: params | ground truth | predicted | difference."""
    pred_data = np.load(predictions_path, allow_pickle=True)
    test_params = pred_data['test_params']
    test_rho_gt = pred_data['test_rho_gt']
    test_rho_pred = pred_data['test_rho_pred']

    with open(results_path) as f:
        results = json.load(f)
    nelx = results['mesh']['nelx']
    nely = results['mesh']['nely']

    # Select 4 diverse examples (spread across parameter space)
    n_test = len(test_params)
    # Sort by volume fraction and pick evenly spaced
    sort_idx = np.argsort(test_params[:, 0])
    pick = [sort_idx[int(n_test * f)] for f in [0.1, 0.35, 0.65, 0.9]]

    fig, axes = plt.subplots(4, 3, figsize=(10, 10))
    col_titles = ['Ground Truth', 'CNN Prediction', 'Absolute Difference']

    for row, idx in enumerate(pick):
        gt = test_rho_gt[idx].reshape(nely, nelx)
        pr = test_rho_pred[idx].reshape(nely, nelx)
        diff = np.abs(gt - pr)

        vf = test_params[idx, 0]
        q = test_params[idx, 1]

        # Ground truth
        im0 = axes[row, 0].imshow(gt, cmap='RdYlBu_r', vmin=0, vmax=1,
                                    aspect='equal', origin='lower')
        axes[row, 0].set_ylabel(f'$V_f$={vf:.2f}, $q$={q:.0f}', fontsize=9)

        # Prediction
        axes[row, 1].imshow(pr, cmap='RdYlBu_r', vmin=0, vmax=1,
                             aspect='equal', origin='lower')

        # Difference
        im2 = axes[row, 2].imshow(diff, cmap='hot', vmin=0, vmax=0.5,
                                    aspect='equal', origin='lower')

        # Compute per-sample metrics
        mae = np.mean(diff)
        gt_bin = (gt > 0.5).astype(float)
        pr_bin = (pr > 0.5).astype(float)
        intersection = (gt_bin * pr_bin).sum()
        union = ((gt_bin + pr_bin) > 0).sum()
        iou = intersection / (union + 1e-10)
        axes[row, 2].text(0.95, 0.05, f'MAE={mae:.3f}\nIoU={iou:.2f}',
                           transform=axes[row, 2].transAxes, fontsize=7,
                           va='bottom', ha='right', color='white',
                           bbox=dict(boxstyle='round,pad=0.2', fc='black', alpha=0.6))

        for col in range(3):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    # Column labels
    for col, title in enumerate(col_titles):
        axes[0, col].text(0.5, 1.08, f'({chr(97+col)}) {title}',
                           transform=axes[0, col].transAxes,
                           fontsize=10, ha='center', fontweight='bold')

    # Row labels
    for row in range(4):
        axes[row, 0].text(-0.02, 0.5, f'Sample {row+1}',
                           transform=axes[row, 0].transAxes,
                           fontsize=9, ha='right', va='center', rotation=90)

    plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.96])
    os.makedirs(outdir, exist_ok=True)
    for ext in ['png', 'pdf']:
        fig.savefig(f'{outdir}/fig_surrogate_examples.{ext}', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {outdir}/fig_surrogate_examples.png/pdf")


def fig_surrogate_learning(results_path, outdir='paper/figures'):
    """Training curves + physical error bar chart."""
    with open(results_path) as f:
        results = json.load(f)

    history = results['history']
    phys_errors = results['physical_errors']

    fig = plt.figure(figsize=(12, 4))
    gs = GridSpec(1, 3, width_ratios=[1, 1, 1.2], wspace=0.35)

    # (a) Training loss
    ax0 = fig.add_subplot(gs[0])
    epochs = range(1, len(history['train_loss']) + 1)
    ax0.semilogy(epochs, history['train_loss'], color=WONG['blue'], label='Train', linewidth=1.5)
    ax0.semilogy(epochs, history['test_loss'], color=WONG['orange'], label='Test', linewidth=1.5)
    ax0.set_xlabel('Epoch')
    ax0.set_ylabel('MSE Loss')
    ax0.legend(fontsize=9)
    ax0.text(0.05, 0.95, '(a)', transform=ax0.transAxes, fontsize=11, fontweight='bold', va='top')

    # (b) IoU over training
    ax1 = fig.add_subplot(gs[1])
    ax1.plot(epochs, history['test_iou'], color=WONG['green'], linewidth=1.5)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Test IoU')
    ax1.set_ylim([0, 1])
    ax1.axhline(y=0.9, color='gray', linestyle='--', alpha=0.5, label='IoU=0.9')
    ax1.legend(fontsize=9)
    ax1.text(0.05, 0.95, '(b)', transform=ax1.transAxes, fontsize=11, fontweight='bold', va='top')

    # (c) Physical metric errors
    ax2 = fig.add_subplot(gs[2])
    metric_labels = {
        'thermal_resistance': '$R_{th}$',
        'pressure_drop': '$\\Delta P$',
        'compliance': '$C$',
        'max_von_mises': '$\\sigma_{max}$',
        'pnorm_von_mises': '$\\sigma_{pn}$',
    }
    names = []
    means = []
    stds = []
    for k, label in metric_labels.items():
        if k in phys_errors:
            names.append(label)
            means.append(phys_errors[k]['mean_pct'])
            stds.append(phys_errors[k]['std_pct'])

    x = np.arange(len(names))
    bars = ax2.bar(x, means, yerr=stds, capsize=4,
                    color=[WONG['blue'], WONG['orange'], WONG['green'],
                           WONG['red'], WONG['purple']][:len(names)],
                    alpha=0.8, edgecolor='black', linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=10)
    ax2.set_ylabel('Relative Error (%)')
    ax2.axhline(y=10, color='gray', linestyle='--', alpha=0.5)
    ax2.text(0.05, 0.95, '(c)', transform=ax2.transAxes, fontsize=11, fontweight='bold', va='top')

    # Add value labels on bars
    for bar, mean in zip(bars, means):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f'{mean:.1f}%', ha='center', va='bottom', fontsize=8)

    os.makedirs(outdir, exist_ok=True)
    for ext in ['png', 'pdf']:
        fig.savefig(f'{outdir}/fig_surrogate_learning.{ext}', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {outdir}/fig_surrogate_learning.png/pdf")


if __name__ == '__main__':
    results_path = 'results/surrogate/surrogate_results.json'
    predictions_path = 'results/surrogate/predictions.npz'

    if os.path.exists(results_path):
        fig_surrogate_learning(results_path)
    if os.path.exists(predictions_path):
        fig_surrogate_examples(predictions_path, results_path)
