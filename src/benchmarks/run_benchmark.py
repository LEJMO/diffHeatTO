"""Multi-physics heat sink topology optimization benchmark.

Runs 2-physics (thermal-fluidic) and 3-physics (thermal-fluidic-structural)
optimization at multiple mesh resolutions for mesh convergence study.

Results saved to results/ directory as JSON + numpy arrays.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import jax
import jax.numpy as jnp
import numpy as np
jax.config.update('jax_enable_x64', True)

from src.solvers.heat_sink_solver import (
    setup_heat_sink_problem, forward_solve,
    objective_2physics, objective_3physics
)
from src.optimization.optimizer import run_topology_optimization
from src.optimization.filters import density_filter, heaviside_projection


def run_case(nelx, nely, case_name, n_iter=150, volfrac=0.4):
    """Run single optimization case and return results."""
    print(f"\n{'='*70}")
    print(f"Case: {case_name} | Mesh: {nelx}x{nely} | "
          f"Elements: {nelx*nely} | Iter: {n_iter}")
    print(f"{'='*70}")

    prob = setup_heat_sink_problem(nelx, nely)
    n_elem = nelx * nely

    phys_params = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6,
        'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
        'w_pressure': 0.01, 'w_compliance': 1e-15, 'w_stress': 1e-12,
    }

    # Select objective
    if '3physics' in case_name:
        obj_fn = lambda rho: objective_3physics(rho, prob, phys_params)
    else:
        obj_fn = lambda rho: objective_2physics(rho, prob, phys_params)

    # Initial design
    rho_init = volfrac * jnp.ones(n_elem)

    # Callback for logging
    log_interval = max(1, n_iter // 20)
    def callback(it, rho_phys, obj, grad):
        if it % log_interval == 0 or it == n_iter - 1:
            metrics = forward_solve(rho_phys, prob, phys_params)
            print(f"  iter {it:>4d}: obj={float(obj):>10.2f}, "
                  f"T_max={float(metrics['T_max']):>8.2f}, "
                  f"compliance={float(metrics['compliance']):>10.2e}, "
                  f"VM_max={float(metrics['max_von_mises']):>10.2e}, "
                  f"vol={float(jnp.mean(rho_phys)):>6.4f}")

    # Run optimization
    t_start = time.time()
    rho_opt, history = run_topology_optimization(
        obj_fn, rho_init, nelx, nely,
        volfrac=volfrac, n_iter=n_iter,
        filter_radius=1.5, move=0.2,
        beta_init=1.0, beta_max=16.0, beta_interval=40,
        method='mma', callback=callback
    )
    t_total = time.time() - t_start

    # Final metrics
    final_metrics = forward_solve(rho_opt, prob, phys_params)

    results = {
        'case_name': case_name,
        'nelx': nelx, 'nely': nely,
        'n_elem': n_elem,
        'n_nodes': int(prob['n_nodes']),
        'n_dof': int(2 * prob['n_nodes']),
        'volfrac': volfrac,
        'n_iter': len(history),
        'total_time_s': t_total,
        'time_per_iter': t_total / len(history),
        'final_objective': float(history[-1]['objective']),
        'final_T_max': float(final_metrics['T_max']),
        'final_thermal_resistance': float(final_metrics['thermal_resistance']),
        'final_T_mean': float(final_metrics['T_mean']),
        'final_pressure_drop': float(final_metrics['pressure_drop']),
        'final_compliance': float(final_metrics['compliance']),
        'final_max_von_mises': float(final_metrics['max_von_mises']),
        'final_mean_von_mises': float(final_metrics['mean_von_mises']),
        'final_pnorm_von_mises': float(final_metrics['pnorm_von_mises']),
        'final_volume_fraction': float(jnp.mean(rho_opt)),
        'convergence_history': history,
    }

    print(f"\n  Final: T_max={results['final_T_max']:.2f} K, "
          f"R_th={results['final_thermal_resistance']:.2f} K, "
          f"compliance={results['final_compliance']:.2e}, "
          f"VM_max={results['final_max_von_mises']:.2e}")
    print(f"  Time: {t_total:.1f}s ({t_total/len(history):.2f}s/iter)")

    return results, rho_opt


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)

    all_results = {}
    mesh_sizes = [(40, 20), (80, 40), (100, 50), (160, 80)]
    n_iters = [150, 150, 150, 200]

    for (nelx, nely), n_iter in zip(mesh_sizes, n_iters):
        # 2-physics
        key = f'2physics_{nelx}x{nely}'
        res, rho = run_case(nelx, nely, key, n_iter=n_iter)
        all_results[key] = res
        np.save(f'results/rho_{key}.npy', np.asarray(rho))

        # 3-physics
        key = f'3physics_{nelx}x{nely}'
        res, rho = run_case(nelx, nely, key, n_iter=n_iter)
        all_results[key] = res
        np.save(f'results/rho_{key}.npy', np.asarray(rho))

    # Save summary
    # Remove convergence_history for summary (too large)
    summary = {}
    for k, v in all_results.items():
        summary[k] = {kk: vv for kk, vv in v.items()
                      if kk != 'convergence_history'}

    with open('results/benchmark_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # Print comparison table
    print("\n\n" + "="*100)
    print("BENCHMARK RESULTS SUMMARY")
    print("="*100)
    print(f"{'Case':<20} {'Elems':>8} {'T_max':>8} {'R_th':>8} "
          f"{'Compl':>12} {'VM_max':>12} {'Time':>8}")
    print("-"*100)
    for k in sorted(all_results.keys()):
        r = all_results[k]
        print(f"{k:<20} {r['n_elem']:>8} {r['final_T_max']:>8.1f} "
              f"{r['final_thermal_resistance']:>8.1f} "
              f"{r['final_compliance']:>12.2e} "
              f"{r['final_max_von_mises']:>12.2e} "
              f"{r['total_time_s']:>7.1f}s")
