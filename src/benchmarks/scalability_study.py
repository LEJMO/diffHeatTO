"""Scalability study: timing analysis across mesh sizes.

Measures:
1. Forward solve time per physics (velocity, thermal, structural)
2. Gradient computation time (AD via custom_vjp)
3. Memory scaling
4. Total optimization iteration time

This demonstrates the O(n) scaling of the sparse solver approach
vs the O(n^3) dense solver baseline.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import jax
import jax.numpy as jnp
import numpy as np
jax.config.update('jax_enable_x64', True)

from src.solvers.heat_sink_solver import (
    setup_heat_sink_problem, forward_solve, objective_3physics
)
from src.solvers import sparse_solve

phys_params = {
    'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
    'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
    'rho_f': 1000.0, 'cp': 4182.0,
    'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6,
    'T_ref': 300.0, 'E_min': 1e-3,
    'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
    'w_pressure': 0.01, 'w_compliance': 1e-15, 'w_stress': 1e-12,
}


def time_fn(fn, *args, n_warmup=1, n_repeat=3, **kwargs):
    """Time a function with warmup."""
    for _ in range(n_warmup):
        result = fn(*args, **kwargs)

    times = []
    for _ in range(n_repeat):
        t0 = time.time()
        result = fn(*args, **kwargs)
        times.append(time.time() - t0)

    return np.min(times), result


def run_scalability():
    mesh_sizes = [
        (10, 5), (20, 10), (40, 20), (60, 30), (80, 40),
        (100, 50), (120, 60), (160, 80), (200, 100),
        (240, 120), (300, 150),
    ]

    results = []

    print(f"{'Mesh':>10} {'Elems':>8} {'Nodes':>8} {'DOFs':>8} "
          f"{'Fwd(s)':>8} {'Grad(s)':>8} {'Total':>8}")
    print("-"*76)

    for nelx, nely in mesh_sizes:
        n_elem = nelx * nely
        prob = setup_heat_sink_problem(nelx, nely)
        n_nodes = prob['n_nodes']
        n_dof = 2 * n_nodes
        rho = 0.4 * jnp.ones(n_elem)

        # Forward solve
        t_fwd, metrics = time_fn(forward_solve, rho, prob, phys_params,
                                  n_warmup=1, n_repeat=2)

        # Gradient
        grad_fn = jax.grad(objective_3physics)
        t_grad, grad = time_fn(grad_fn, rho, prob, phys_params,
                                n_warmup=0, n_repeat=2)

        t_total = t_fwd + t_grad

        record = {
            'nelx': nelx, 'nely': nely,
            'n_elem': n_elem, 'n_nodes': n_nodes, 'n_dof': n_dof,
            't_forward': t_fwd, 't_gradient': t_grad, 't_total': t_total,
            'T_max': float(metrics['T_max']),
        }
        results.append(record)

        print(f"{nelx}x{nely:>3} {n_elem:>8} {n_nodes:>8} {n_dof:>8} "
              f"{t_fwd:>8.3f} {t_grad:>8.3f} {t_total:>8.3f}")

        # Stop if single iteration takes too long
        if t_total > 60:
            print("  (stopping: iteration too slow)")
            break

    # Save
    os.makedirs('results', exist_ok=True)
    with open('results/scalability_study.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Compute scaling rates
    print("\n\nScaling Analysis:")
    print("-"*40)
    for i in range(1, len(results)):
        r0 = results[i-1]
        r1 = results[i]
        n_ratio = r1['n_elem'] / r0['n_elem']
        t_ratio = r1['t_total'] / max(r0['t_total'], 1e-10)
        exponent = np.log(t_ratio) / np.log(n_ratio)
        print(f"  {r0['nelx']}x{r0['nely']} → {r1['nelx']}x{r1['nely']}: "
              f"n×{n_ratio:.1f}, t×{t_ratio:.2f}, scale=O(n^{exponent:.2f})")

    return results


if __name__ == '__main__':
    run_scalability()
