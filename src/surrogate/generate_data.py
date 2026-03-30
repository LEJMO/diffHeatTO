"""Generate surrogate training dataset via batch 2-physics topology optimization.

Varies design parameters (volume fraction, heat flux, Darcy number, inlet velocity)
using Latin Hypercube Sampling, runs 2P optimization for each, and saves results.

Usage:
    python -m src.surrogate.generate_data --n_samples 500 --mesh 40 20
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64', True)

from src.solvers.heat_sink_solver import (
    setup_heat_sink_problem, forward_solve, objective_2physics
)
from src.optimization.optimizer import run_topology_optimization


def latin_hypercube_sample(n_samples, n_dims, seed=42):
    """Generate LHS samples in [0, 1]^n_dims."""
    rng = np.random.RandomState(seed)
    samples = np.zeros((n_samples, n_dims))
    for d in range(n_dims):
        perm = rng.permutation(n_samples)
        samples[:, d] = (perm + rng.uniform(size=n_samples)) / n_samples
    return samples


def _checkpoint_path(nelx, nely, n_samples):
    return f'results/surrogate/checkpoint_{nelx}x{nely}_{n_samples}.npz'


def _save_checkpoint(path, idx_done, params_all, rho_all, metrics_all,
                     converged, timing, nelx, nely, param_names, t_elapsed):
    np.savez(path,
             idx_done=idx_done,
             params=params_all,
             param_names=np.array(param_names),
             rho=rho_all,
             converged=converged,
             timing=timing,
             nelx=nelx, nely=nely,
             t_elapsed=t_elapsed,
             **{f'metric_{k}': v for k, v in metrics_all.items()})


def generate_dataset(nelx=40, nely=20, n_samples=500, n_iter=100, seed=42):
    """Generate batch optimization dataset with checkpoint/resume support."""
    os.makedirs('results/surrogate', exist_ok=True)

    # Parameter ranges (4 design parameters)
    param_ranges = {
        'volfrac':   (0.25, 0.55),
        'q_heat':    (2000.0, 10000.0),
        'alpha_max': (1e4, 1e5),      # log-scale
        'u_in':      (0.5, 2.0),
    }
    param_names = list(param_ranges.keys())
    n_params = len(param_names)

    # Latin Hypercube Sampling
    lhs = latin_hypercube_sample(n_samples, n_params, seed)

    # Scale to parameter ranges
    params_all = np.zeros((n_samples, n_params))
    for i, name in enumerate(param_names):
        lo, hi = param_ranges[name]
        if name == 'alpha_max':  # log-scale
            params_all[:, i] = 10 ** (np.log10(lo) + lhs[:, i] * (np.log10(hi) - np.log10(lo)))
        else:
            params_all[:, i] = lo + lhs[:, i] * (hi - lo)

    # Pre-compute problem setup (shared for all samples)
    prob = setup_heat_sink_problem(nelx, nely, lx=2.0, ly=1.0)
    n_elem = nelx * nely

    # Storage
    metric_keys = ['thermal_resistance', 'pressure_drop', 'compliance',
                   'max_von_mises', 'pnorm_von_mises']
    rho_all = np.zeros((n_samples, n_elem))
    metrics_all = {k: np.zeros(n_samples) for k in metric_keys}
    timing = np.zeros(n_samples)
    converged = np.zeros(n_samples, dtype=bool)

    # Resume from checkpoint if available
    ckpt_path = _checkpoint_path(nelx, nely, n_samples)
    start_idx = 0
    t_prev_elapsed = 0.0
    if os.path.exists(ckpt_path):
        ckpt = np.load(ckpt_path, allow_pickle=True)
        start_idx = int(ckpt['idx_done'])
        t_prev_elapsed = float(ckpt['t_elapsed'])
        rho_all[:start_idx] = ckpt['rho'][:start_idx]
        converged[:start_idx] = ckpt['converged'][:start_idx]
        timing[:start_idx] = ckpt['timing'][:start_idx]
        for k in metric_keys:
            key = f'metric_{k}'
            if key in ckpt:
                metrics_all[k][:start_idx] = ckpt[key][:start_idx]
        print(f"Resumed from checkpoint: {start_idx}/{n_samples} done "
              f"({t_prev_elapsed/60:.1f}min elapsed previously)")

    base_phys = {
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0, 'T_in': 300.0,
        'E0': 200e9, 'E_min': 1e-3, 'nu': 0.3,
        'alpha_th': 12e-6, 'T_ref': 300.0,
        'q_brink': 0.1, 'mu': 1.0,
        'w_pressure': 0.01,
        'w_compliance': 0, 'w_stress': 0,
    }

    remaining = n_samples - start_idx
    print(f"Generating {remaining} samples on {nelx}x{nely} mesh ({n_elem} elements)")
    print(f"Parameters: {param_names}")
    print(f"Estimated time: ~{remaining * 20 / 60:.0f} min")
    print("=" * 60)

    t_total_start = time.time()

    for idx in range(start_idx, n_samples):
        vf = params_all[idx, 0]
        q_heat = params_all[idx, 1]
        alpha_max = params_all[idx, 2]
        u_in = params_all[idx, 3]

        # Set physics params for this sample
        phys = base_phys.copy()
        phys['q_heat'] = q_heat
        phys['alpha_max'] = alpha_max
        phys['u_in'] = u_in

        # Initial density
        rho_init = jnp.ones(n_elem) * vf

        # Build objective
        def obj_fn(rho, _prob=prob, _phys=phys):
            return objective_2physics(rho, _prob, _phys)

        t0 = time.time()
        try:
            rho_opt, history = run_topology_optimization(
                obj_fn, rho_init, nelx, nely,
                volfrac=vf, n_iter=n_iter, filter_radius=1.5,
                move=0.2, beta_init=1.0, beta_max=16.0,
                beta_interval=25, method='mma',
            )

            # Evaluate full metrics
            m = forward_solve(rho_opt, prob, phys)
            rho_all[idx] = np.array(rho_opt)
            for k in metrics_all:
                metrics_all[k][idx] = float(m[k])
            converged[idx] = True

        except Exception as e:
            print(f"  [FAIL] Sample {idx}: {e}")
            rho_all[idx] = np.ones(n_elem) * vf  # fallback
            converged[idx] = False

        dt = time.time() - t0
        timing[idx] = dt

        if (idx + 1) % 10 == 0 or idx == 0:
            elapsed = time.time() - t_total_start
            total_done = idx + 1 - start_idx
            rate = total_done / elapsed if elapsed > 0 else 1
            eta = (n_samples - idx - 1) / rate
            print(f"  [{idx+1:4d}/{n_samples}] vf={vf:.2f} q={q_heat:.0f} alpha={alpha_max:.0e} "
                  f"u_in={u_in:.2f} | R_th={metrics_all['thermal_resistance'][idx]:.3f} "
                  f"| {dt:.1f}s | ETA: {eta/60:.0f}min")

        # Checkpoint every 50 samples
        if (idx + 1) % 50 == 0:
            elapsed = time.time() - t_total_start
            _save_checkpoint(ckpt_path, idx + 1, params_all, rho_all,
                             metrics_all, converged, timing, nelx, nely,
                             param_names, t_prev_elapsed + elapsed)
            print(f"  [CHECKPOINT] Saved at {idx+1}/{n_samples}")

    t_total = time.time() - t_total_start + t_prev_elapsed
    n_ok = converged.sum()

    print(f"\n{'='*60}")
    print(f"DONE: {n_ok}/{n_samples} converged in {t_total:.0f}s ({t_total/60:.1f}min)")
    print(f"Average: {t_total/n_samples:.1f}s per sample")

    # Save final dataset
    outfile = f'results/surrogate/dataset_{nelx}x{nely}_{n_samples}.npz'
    np.savez(outfile,
             params=params_all,
             param_names=np.array(param_names),
             rho=rho_all,
             converged=converged,
             timing=timing,
             nelx=nelx, nely=nely,
             **{f'metric_{k}': v for k, v in metrics_all.items()})
    print(f"Saved: {outfile}")

    # Remove checkpoint
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    # Summary JSON
    summary = {
        'nelx': nelx, 'nely': nely, 'n_elem': n_elem,
        'n_samples': int(n_samples), 'n_converged': int(n_ok),
        'total_time_s': t_total,
        'avg_time_per_sample_s': t_total / n_samples,
        'param_ranges': {k: list(v) for k, v in param_ranges.items()},
        'metrics_summary': {
            k: {'mean': float(v[converged].mean()),
                'std': float(v[converged].std()),
                'min': float(v[converged].min()),
                'max': float(v[converged].max())}
            for k, v in metrics_all.items()
        }
    }
    with open(f'results/surrogate/dataset_summary_{nelx}x{nely}_{n_samples}.json', 'w') as f:
        json.dump(summary, f, indent=2)

    return outfile


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_samples', type=int, default=500)
    parser.add_argument('--mesh', nargs=2, type=int, default=[40, 20])
    parser.add_argument('--n_iter', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    generate_dataset(args.mesh[0], args.mesh[1], args.n_samples, args.n_iter, args.seed)
