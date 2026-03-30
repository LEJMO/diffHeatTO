"""Train and evaluate a CNN surrogate for topology prediction.

Input: design parameters (vf, q_heat, alpha_max, u_in) -> Output: optimal density field.
Evaluates physical metric accuracy by running forward solver on predicted designs.

Usage:
    python -m src.surrogate.train_surrogate --dataset results/surrogate/dataset_40x20_500.npz
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# Dataset
# ============================================================
class TopologyDataset(Dataset):
    def __init__(self, params, rho, nelx, nely):
        """
        params: (N, n_params) normalized to [0,1]
        rho: (N, nelx*nely) density fields
        """
        self.params = torch.FloatTensor(params)
        self.rho = torch.FloatTensor(rho).view(-1, 1, nely, nelx)
        self.nelx = nelx
        self.nely = nely

    def __len__(self):
        return len(self.params)

    def __getitem__(self, idx):
        return self.params[idx], self.rho[idx]


# ============================================================
# CNN Decoder: params -> density field
# ============================================================
class TopologySurrogate(nn.Module):
    """Simple CNN decoder: design parameters -> density field."""

    def __init__(self, n_params=4, nely=20, nelx=40):
        super().__init__()
        self.nely = nely
        self.nelx = nelx

        # FC encoder: params -> spatial feature map
        self.fc = nn.Sequential(
            nn.Linear(n_params, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 32 * (nely // 4) * (nelx // 4)),
            nn.ReLU(),
        )

        # CNN decoder: feature map -> density
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 64, 4, stride=2, padding=1),  # 5x10 -> 10x20
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  # 10x20 -> 20x40
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        h = self.fc(x)
        h = h.view(-1, 32, self.nely // 4, self.nelx // 4)
        return self.decoder(h)


# ============================================================
# Training
# ============================================================
def train_surrogate(dataset_path, n_epochs=200, batch_size=32, lr=1e-3,
                    train_ratio=0.8, seed=42):
    """Train surrogate and return results."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load dataset
    data = np.load(dataset_path, allow_pickle=True)
    params_raw = data['params']
    rho = data['rho']
    converged = data['converged']
    nelx, nely = int(data['nelx']), int(data['nely'])
    param_names = list(data['param_names'])

    # Filter converged only
    mask = converged.astype(bool)
    params_raw = params_raw[mask]
    rho = rho[mask]
    n_total = len(params_raw)
    print(f"Loaded {n_total} converged samples from {dataset_path}")
    print(f"Mesh: {nelx}x{nely} = {nelx*nely} elements")

    # Load metrics for evaluation
    metric_keys = ['thermal_resistance', 'pressure_drop', 'compliance',
                   'max_von_mises', 'pnorm_von_mises']
    metrics_gt = {}
    for k in metric_keys:
        key = f'metric_{k}'
        if key in data:
            metrics_gt[k] = data[key][mask]

    # Normalize parameters to [0, 1]
    p_min = params_raw.min(axis=0)
    p_max = params_raw.max(axis=0)
    params_norm = (params_raw - p_min) / (p_max - p_min + 1e-10)

    # Train/test split
    n_train = int(n_total * train_ratio)
    indices = np.random.permutation(n_total)
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    train_ds = TopologyDataset(params_norm[train_idx], rho[train_idx], nelx, nely)
    test_ds = TopologyDataset(params_norm[test_idx], rho[test_idx], nelx, nely)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    print(f"Train: {len(train_ds)}, Test: {len(test_ds)}")

    # Model
    model = TopologySurrogate(n_params=len(param_names), nely=nely, nelx=nelx).to(device)
    n_params_model = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params_model:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs)

    # Training loop
    history = {'train_loss': [], 'test_loss': [], 'test_mae': [], 'test_iou': []}
    best_test_loss = float('inf')
    best_state = None

    t0 = time.time()
    for epoch in range(n_epochs):
        # Train
        model.train()
        train_loss = 0
        for params_batch, rho_batch in train_loader:
            params_batch = params_batch.to(device)
            rho_batch = rho_batch.to(device)

            pred = model(params_batch)
            # Combined loss: MSE + binary cross-entropy
            loss = F.mse_loss(pred, rho_batch) + 0.1 * F.binary_cross_entropy(pred, rho_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(params_batch)

        train_loss /= len(train_ds)
        scheduler.step()

        # Evaluate
        model.eval()
        test_loss = 0
        test_mae = 0
        test_iou = 0
        with torch.no_grad():
            for params_batch, rho_batch in test_loader:
                params_batch = params_batch.to(device)
                rho_batch = rho_batch.to(device)
                pred = model(params_batch)

                test_loss += F.mse_loss(pred, rho_batch).item() * len(params_batch)
                test_mae += torch.mean(torch.abs(pred - rho_batch)).item() * len(params_batch)

                # IoU (threshold at 0.5)
                pred_bin = (pred > 0.5).float()
                gt_bin = (rho_batch > 0.5).float()
                intersection = (pred_bin * gt_bin).sum(dim=(1, 2, 3))
                union = ((pred_bin + gt_bin) > 0).float().sum(dim=(1, 2, 3))
                test_iou += (intersection / (union + 1e-10)).sum().item()

        test_loss /= len(test_ds)
        test_mae /= len(test_ds)
        test_iou /= len(test_ds)

        history['train_loss'].append(train_loss)
        history['test_loss'].append(test_loss)
        history['test_mae'].append(test_mae)
        history['test_iou'].append(test_iou)

        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{n_epochs}: train={train_loss:.5f} "
                  f"test_mse={test_loss:.5f} mae={test_mae:.4f} IoU={test_iou:.3f}")

    train_time = time.time() - t0
    print(f"\nTraining complete: {train_time:.1f}s")

    # Load best model
    model.load_state_dict(best_state)
    model.eval()

    # ============================================================
    # Physical evaluation: forward solve on predicted designs
    # ============================================================
    print("\nEvaluating physical metrics on predicted designs...")
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    from src.solvers.heat_sink_solver import setup_heat_sink_problem, forward_solve as fwd_solve

    prob = setup_heat_sink_problem(nelx, nely, lx=2.0, ly=1.0)

    # Predict all test samples
    test_params_norm = params_norm[test_idx]
    test_params_raw = params_raw[test_idx]
    test_rho_gt = rho[test_idx]

    with torch.no_grad():
        test_input = torch.FloatTensor(test_params_norm).to(device)
        pred_all = model(test_input).cpu().numpy().reshape(-1, nelx * nely)

    # Forward solve on predicted designs
    n_test = len(test_idx)
    pred_metrics = {k: np.zeros(n_test) for k in metric_keys}
    gt_metrics = {k: metrics_gt[k][test_idx] for k in metric_keys if k in metrics_gt}

    base_phys = {
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0, 'T_in': 300.0,
        'E0': 200e9, 'E_min': 1e-3, 'nu': 0.3,
        'alpha_th': 12e-6, 'T_ref': 300.0,
        'q_brink': 0.1, 'mu': 1.0,
        'w_pressure': 0.01, 'w_compliance': 0, 'w_stress': 0,
    }

    for i in range(n_test):
        phys = base_phys.copy()
        phys['q_heat'] = test_params_raw[i, 1]
        phys['alpha_max'] = test_params_raw[i, 2]
        phys['u_in'] = test_params_raw[i, 3]

        rho_pred = jnp.array(np.clip(pred_all[i], 0.001, 0.999))
        try:
            m = fwd_solve(rho_pred, prob, phys)
            for k in metric_keys:
                pred_metrics[k][i] = float(m[k])
        except Exception:
            for k in metric_keys:
                pred_metrics[k][i] = float('nan')

        if (i + 1) % 20 == 0:
            print(f"  Evaluated {i+1}/{n_test}")

    # Compute relative errors
    rel_errors = {}
    for k in metric_keys:
        if k in gt_metrics:
            valid = ~np.isnan(pred_metrics[k])
            if valid.sum() > 0:
                err = np.abs(pred_metrics[k][valid] - gt_metrics[k][valid]) / (np.abs(gt_metrics[k][valid]) + 1e-10)
                rel_errors[k] = {
                    'mean_pct': float(err.mean() * 100),
                    'median_pct': float(np.median(err) * 100),
                    'max_pct': float(err.max() * 100),
                    'std_pct': float(err.std() * 100),
                }

    print(f"\n{'='*60}")
    print("PHYSICAL METRIC PREDICTION ERRORS (test set):")
    print(f"{'='*60}")
    for k, v in rel_errors.items():
        print(f"  {k:25s}: mean={v['mean_pct']:.1f}%  median={v['median_pct']:.1f}%")

    # ============================================================
    # Save results
    # ============================================================
    results = {
        'dataset': dataset_path,
        'mesh': {'nelx': nelx, 'nely': nely},
        'n_train': int(n_train),
        'n_test': int(n_test),
        'n_model_params': int(n_params_model),
        'n_epochs': n_epochs,
        'train_time_s': train_time,
        'best_test_mse': float(best_test_loss),
        'final_test_mae': float(history['test_mae'][-1]),
        'final_test_iou': float(history['test_iou'][-1]),
        'physical_errors': rel_errors,
        'history': {
            'train_loss': [float(x) for x in history['train_loss']],
            'test_loss': [float(x) for x in history['test_loss']],
            'test_mae': [float(x) for x in history['test_mae']],
            'test_iou': [float(x) for x in history['test_iou']],
        },
        'normalization': {
            'param_min': p_min.tolist(),
            'param_max': p_max.tolist(),
            'param_names': param_names,
        }
    }

    outfile = 'results/surrogate/surrogate_results.json'
    with open(outfile, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {outfile}")

    # Save predictions for figure generation
    np.savez('results/surrogate/predictions.npz',
             test_params=test_params_raw,
             test_rho_gt=test_rho_gt,
             test_rho_pred=pred_all,
             test_idx=test_idx,
             pred_metrics={k: v for k, v in pred_metrics.items()},
             gt_metrics={k: v for k, v in gt_metrics.items()})

    # Save model
    torch.save(best_state, 'results/surrogate/surrogate_model.pth')

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--n_epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()

    train_surrogate(args.dataset, args.n_epochs, args.batch_size, args.lr)
