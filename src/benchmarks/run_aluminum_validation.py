"""Aluminum 6061-T6 material validation: 2P vs 3P comparison.

Key difference from generic benchmark: aluminum has alpha_th=23.1e-6 (nearly 2x
the generic 12e-6), k_solid=167 W/(m·K), E0=68.9 GPa, nu=0.33.
This higher CTE should amplify the benefit of 3-physics optimization.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

from src.solvers.heat_sink_solver import (
    setup_heat_sink_problem, forward_solve,
    objective_2physics, objective_3physics
)
from src.optimization.optimizer import run_topology_optimization


def main():
    nelx, nely = 80, 40
    n_elem = nelx * nely
    volfrac = 0.4

    print("Setting up problem...")
    prob = setup_heat_sink_problem(nelx, nely)

    # Aluminum 6061-T6 properties
    phys_params_base = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 167.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 68.9e9, 'nu': 0.33, 'alpha_th': 23.1e-6,
        'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
    }

    # Calibrate weights
    print("\nCalibrating weights...")
    rho_test = volfrac * jnp.ones(n_elem)
    metrics_cal = forward_solve(rho_test, prob, phys_params_base)

    R_th = float(metrics_cal['thermal_resistance'])
    dp = float(metrics_cal['pressure_drop'])
    C = float(metrics_cal['compliance'])
    sigma = float(metrics_cal['pnorm_von_mises'])

    target_ratio = 0.2
    phys_params_base['w_pressure'] = target_ratio * R_th / max(dp, 1e-10)
    phys_params_base['w_compliance'] = target_ratio * R_th / max(C, 1e-10)
    phys_params_base['w_stress'] = target_ratio * R_th / max(sigma, 1e-10)

    print(f"  R_th = {R_th:.2f} K")
    print(f"  DP   = {dp:.2e}  -> w_pressure = {phys_params_base['w_pressure']:.2e}")
    print(f"  C    = {C:.2e}  -> w_compliance = {phys_params_base['w_compliance']:.2e}")
    print(f"  sigma = {sigma:.2e} -> w_stress = {phys_params_base['w_stress']:.2e}")

    # === 2-physics run ===
    print("\n--- 2-physics optimization ---")
    phys_2p = {**phys_params_base}
    phys_2p['w_compliance'] = 0.0
    phys_2p['w_stress'] = 0.0

    rho_init = volfrac * jnp.ones(n_elem)
    obj_2p = lambda rho: objective_2physics(rho, prob, phys_2p)

    t0 = time.time()
    rho_2p, history_2p = run_topology_optimization(
        obj_2p, rho_init, nelx, nely,
        volfrac=volfrac, n_iter=200,
        filter_radius=1.5, move=0.2,
        beta_init=1.0, beta_max=16.0, beta_interval=40,
        method='mma',
    )
    t_2p = time.time() - t0
    print(f"  Completed in {t_2p:.1f}s ({len(history_2p)} iterations)")

    metrics_2p = forward_solve(rho_2p, prob, phys_params_base)

    # === 3-physics warm-start ===
    print("\n--- 3-physics warm-start optimization ---")
    phys_3p = {**phys_params_base}
    obj_3p = lambda rho: objective_3physics(rho, prob, phys_3p)

    t0 = time.time()
    rho_3p, history_3p = run_topology_optimization(
        obj_3p, rho_2p, nelx, nely,
        volfrac=volfrac, n_iter=100,
        filter_radius=1.5, move=0.2,
        beta_init=8.0, beta_max=16.0, beta_interval=40,
        method='mma',
    )
    t_3p = time.time() - t0
    print(f"  Completed in {t_3p:.1f}s ({len(history_3p)} iterations)")

    metrics_3p = forward_solve(rho_3p, prob, phys_params_base)

    # Save density fields
    np.save('results/rho_2p_aluminum_80x40.npy', np.asarray(rho_2p))
    np.save('results/rho_3p_aluminum_80x40.npy', np.asarray(rho_3p))

    # Print comparison
    print("\n\nALUMINUM MATERIAL VALIDATION (80x40)")
    print("=" * 60)
    print(f"{'Metric':<25} {'2P Baseline':>15} {'3P Warm-start':>15} {'Change':>10}")
    print("-" * 65)
    for name, key in [('Thermal Res [K]', 'thermal_resistance'),
                       ('Compliance', 'compliance'),
                       ('P-norm stress', 'pnorm_von_mises'),
                       ('Max von Mises', 'max_von_mises'),
                       ('Pressure drop', 'pressure_drop')]:
        v2 = float(metrics_2p[key])
        v3 = float(metrics_3p[key])
        pct = (v3 - v2) / abs(v2) * 100 if v2 != 0 else 0
        print(f"{name:<25} {v2:>15.4f} {v3:>15.4f} {pct:>+9.1f}%")
    print(f"\n2P time: {t_2p:.1f}s ({len(history_2p)} iter), "
          f"3P time: {t_3p:.1f}s ({len(history_3p)} iter)")

    # Compare thermal strain with generic material
    print("\n\nCOMPARISON: Generic vs Aluminum (thermal strain)")
    eps_th_generic = 12e-6 * float(metrics_2p['thermal_resistance'])
    eps_th_aluminum = 23.1e-6 * float(metrics_2p['thermal_resistance'])
    print(f"  Generic  (alpha=12e-6): eps_th = {eps_th_generic:.6f}")
    print(f"  Aluminum (alpha=23.1e-6): eps_th = {eps_th_aluminum:.6f}")
    print(f"  Ratio: {eps_th_aluminum / eps_th_generic:.2f}x")

    # Save results
    os.makedirs('results', exist_ok=True)
    results = {
        'material': 'aluminum_6061_T6',
        'mesh': '80x40',
        'properties': {k: float(v) if isinstance(v, (int, float)) else v
                       for k, v in phys_params_base.items()},
        'calibration': {
            'R_th': R_th, 'dp': dp, 'C': C, 'sigma': sigma,
        },
        '2p': {k: float(v) for k, v in metrics_2p.items()
               if k not in ['velocity_u', 'velocity_v', 'temperature',
                            'displacement', 'von_mises']},
        '3p': {k: float(v) for k, v in metrics_3p.items()
               if k not in ['velocity_u', 'velocity_v', 'temperature',
                            'displacement', 'von_mises']},
        'time_2p': t_2p,
        'time_3p': t_3p,
        'n_iter_2p': len(history_2p),
        'n_iter_3p': len(history_3p),
    }
    with open('results/aluminum_validation.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to results/aluminum_validation.json")


if __name__ == '__main__':
    main()
