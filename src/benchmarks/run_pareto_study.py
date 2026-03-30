"""Pareto front analysis: thermal resistance vs structural compliance.

Instead of a single combined objective, sweep the structural weight
to trace out the Pareto front. This is the scientifically correct
way to present multi-objective results.

For each weight w_c:
  minimize  R_th + w_p * DP + w_c * compliance
  subject to  volume fraction <= vf_target

The Pareto front shows achievable trade-offs between thermal performance
and structural compliance.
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


def run_pareto_sweep(nelx, nely, n_iter=150, volfrac=0.4):
    """Run Pareto sweep at given mesh size."""
    print(f"\n{'='*70}", flush=True)
    print(f"Pareto Sweep: {nelx}x{nely} ({nelx*nely} elements)", flush=True)
    print(f"{'='*70}", flush=True)

    n_elem = nelx * nely
    prob = setup_heat_sink_problem(nelx, nely)

    phys_base = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6,
        'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
    }

    # First calibrate pressure weight
    rho_test = volfrac * jnp.ones(n_elem)
    m0 = forward_solve(rho_test, prob, phys_base)
    R_th_ref = float(m0['thermal_resistance'])
    DP_ref = float(m0['pressure_drop'])
    C_ref = float(m0['compliance'])
    sigma_ref = float(m0['pnorm_von_mises'])

    w_p = 0.1 * R_th_ref / DP_ref  # pressure weight (fixed)
    print(f"  Reference: R_th={R_th_ref:.1f}, C={C_ref:.2e}", flush=True)
    print(f"  w_pressure = {w_p:.2e}", flush=True)

    # Sweep structural weight from 0 (pure thermal) to large (structural-dominated)
    # Use compliance weight; stress is correlated
    w_c_values = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]

    pareto_points = []

    for w_c in w_c_values:
        # Also set stress weight proportional to compliance weight
        w_s = w_c * C_ref / sigma_ref if w_c > 0 else 0.0

        phys = {**phys_base,
                'w_pressure': w_p,
                'w_compliance': w_c,
                'w_stress': w_s}

        obj_fn = lambda rho, p=phys: objective_3physics(rho, prob, p)
        rho_init = volfrac * jnp.ones(n_elem)

        t0 = time.time()
        rho_opt, history = run_topology_optimization(
            obj_fn, rho_init, nelx, nely,
            volfrac=volfrac, n_iter=n_iter,
            filter_radius=1.5, move=0.2,
            beta_init=1.0, beta_max=16.0, beta_interval=40,
            method='mma')
        t_total = time.time() - t0

        # Evaluate with base params (comparable metrics)
        final = forward_solve(rho_opt, prob, phys_base)
        point = {
            'w_compliance': w_c,
            'w_stress': w_s,
            'thermal_resistance': float(final['thermal_resistance']),
            'T_max': float(final['T_max']),
            'compliance': float(final['compliance']),
            'max_von_mises': float(final['max_von_mises']),
            'pnorm_von_mises': float(final['pnorm_von_mises']),
            'pressure_drop': float(final['pressure_drop']),
            'volume_fraction': float(jnp.mean(rho_opt)),
            'n_iter': len(history),
            'time_s': t_total,
        }
        pareto_points.append(point)

        print(f"  w_c={w_c:.3f}: R_th={point['thermal_resistance']:.2f}, "
              f"C={point['compliance']:.2e}, "
              f"σ={point['pnorm_von_mises']:.2e}, "
              f"DP={point['pressure_drop']:.2e}, "
              f"vol={point['volume_fraction']:.4f}, "
              f"t={t_total:.1f}s", flush=True)

        np.save(f'results/rho_pareto_{nelx}x{nely}_wc{w_c:.3f}.npy',
                np.asarray(rho_opt))

    return pareto_points


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)

    all_pareto = {}

    for nelx, nely in [(60, 30), (80, 40)]:
        points = run_pareto_sweep(nelx, nely, n_iter=150)
        key = f'{nelx}x{nely}'
        all_pareto[key] = points

    with open('results/pareto_study_results.json', 'w') as f:
        json.dump(all_pareto, f, indent=2, default=float)

    # Print summary
    print("\n\n" + "="*90, flush=True)
    print("PARETO STUDY RESULTS", flush=True)
    print("="*90, flush=True)
    for key, points in all_pareto.items():
        print(f"\n--- {key} ---", flush=True)
        print(f"  {'w_c':>6} {'R_th':>8} {'Compl':>12} {'σ_pnorm':>12} {'DP':>12} {'Vol':>6}",
              flush=True)
        for p in points:
            print(f"  {p['w_compliance']:>6.3f} {p['thermal_resistance']:>8.2f} "
                  f"{p['compliance']:>12.2e} {p['pnorm_von_mises']:>12.2e} "
                  f"{p['pressure_drop']:>12.2e} {p['volume_fraction']:>6.4f}",
                  flush=True)
