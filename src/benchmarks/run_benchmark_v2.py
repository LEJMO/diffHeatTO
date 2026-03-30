"""Large-scale 2P vs 3P benchmark with properly calibrated weights.

The key insight: structural penalty weights must be calibrated so that
structural terms actually influence the optimization. The original weights
(w_compliance=1e-15, w_stress=1e-12) were effectively zero.

Calibration strategy:
1. Run one forward solve with uniform rho=0.4
2. Measure magnitudes of each metric
3. Set weights so each term contributes ~10-30% of thermal resistance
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


def calibrate_weights(prob, phys_params_base):
    """Measure metric magnitudes and set balanced weights."""
    n_elem = prob['n_elem']
    rho_test = 0.4 * jnp.ones(n_elem)
    metrics = forward_solve(rho_test, prob, phys_params_base)

    R_th = float(metrics['thermal_resistance'])
    dp = float(metrics['pressure_drop'])
    C = float(metrics['compliance'])
    sigma = float(metrics['pnorm_von_mises'])

    # Target: each penalty contributes ~20% of R_th
    target_ratio = 0.2
    w_pressure = target_ratio * R_th / max(dp, 1e-10)
    w_compliance = target_ratio * R_th / max(C, 1e-10)
    w_stress = target_ratio * R_th / max(sigma, 1e-10)

    print(f"  Calibration at rho=0.4:")
    print(f"    R_th = {R_th:.2f} K")
    print(f"    DP   = {dp:.2e}  -> w_pressure = {w_pressure:.2e}")
    print(f"    C    = {C:.2e}  -> w_compliance = {w_compliance:.2e}")
    print(f"    σ_pn = {sigma:.2e} -> w_stress = {w_stress:.2e}")

    return {
        'w_pressure': w_pressure,
        'w_compliance': w_compliance,
        'w_stress': w_stress,
    }


def run_comparison(nelx, nely, n_iter=150, volfrac=0.4):
    """Run 2P vs 3P at given mesh size with calibrated weights."""
    print(f"\n{'='*70}")
    print(f"Mesh: {nelx}x{nely} ({nelx*nely} elements)")
    print(f"{'='*70}")

    n_elem = nelx * nely
    prob = setup_heat_sink_problem(nelx, nely)

    phys_params_base = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6,
        'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
    }

    # Calibrate weights
    weights = calibrate_weights(prob, phys_params_base)

    # 2-physics parameters (no structural)
    phys_2p = {**phys_params_base, **weights}
    phys_2p['w_compliance'] = 0.0
    phys_2p['w_stress'] = 0.0

    # 3-physics parameters (with structural)
    phys_3p = {**phys_params_base, **weights}

    results = {}
    rho_init = volfrac * jnp.ones(n_elem)

    for label, obj_fn_maker, phys in [
        ('2-physics', lambda p: (lambda rho: objective_2physics(rho, prob, p)), phys_2p),
        ('3-physics', lambda p: (lambda rho: objective_3physics(rho, prob, p)), phys_3p),
    ]:
        print(f"\n  --- {label} ---")
        obj_fn = obj_fn_maker(phys)

        t0 = time.time()
        rho_opt, history = run_topology_optimization(
            obj_fn, rho_init, nelx, nely,
            volfrac=volfrac, n_iter=n_iter,
            filter_radius=1.5, move=0.2,
            beta_init=1.0, beta_max=16.0, beta_interval=40,
            method='mma',
        )
        t_total = time.time() - t0

        # Evaluate both designs with 3P metrics (to compare apples to apples)
        final = forward_solve(rho_opt, prob, phys_params_base)

        record = {
            'thermal_resistance': float(final['thermal_resistance']),
            'T_max': float(final['T_max']),
            'pressure_drop': float(final['pressure_drop']),
            'compliance': float(final['compliance']),
            'max_von_mises': float(final['max_von_mises']),
            'pnorm_von_mises': float(final['pnorm_von_mises']),
            'volume_fraction': float(jnp.mean(rho_opt)),
            'n_iter': len(history),
            'time_s': t_total,
        }
        results[label] = record

        print(f"    R_th = {record['thermal_resistance']:.2f} K")
        print(f"    Compliance = {record['compliance']:.2e}")
        print(f"    σ_max = {record['max_von_mises']:.2e}")
        print(f"    σ_pnorm = {record['pnorm_von_mises']:.2e}")
        print(f"    ΔP = {record['pressure_drop']:.2e}")
        print(f"    Vol = {record['volume_fraction']:.4f}")
        print(f"    Time = {t_total:.1f}s ({len(history)} iter)")

        np.save(f'results/rho_{label.replace("-", "")}_{nelx}x{nely}_v2.npy',
                np.asarray(rho_opt))

    # Compare
    r2 = results['2-physics']
    r3 = results['3-physics']
    print(f"\n  Comparison (3P vs 2P):")
    for key in ['thermal_resistance', 'compliance', 'max_von_mises',
                'pnorm_von_mises', 'pressure_drop']:
        v2, v3 = r2[key], r3[key]
        change = (v3 - v2) / abs(v2) * 100 if abs(v2) > 1e-20 else 0
        print(f"    {key:>20s}: 2P={v2:.3e}, 3P={v3:.3e}, change={change:+.1f}%")

    return results, weights


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)

    all_results = {}
    mesh_sizes = [(40, 20), (60, 30), (80, 40), (100, 50)]

    for nelx, nely in mesh_sizes:
        results, weights = run_comparison(nelx, nely, n_iter=150)
        key = f'{nelx}x{nely}'
        all_results[key] = {
            'results': results,
            'weights': {k: float(v) for k, v in weights.items()},
            'n_elem': nelx * nely,
        }

    # Save
    with open('results/benchmark_v2_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    # Summary table
    print("\n\n" + "="*100)
    print("BENCHMARK V2 RESULTS SUMMARY")
    print("="*100)
    print(f"{'Mesh':<10} {'Physics':<10} {'R_th':>8} {'Compl':>12} "
          f"{'σ_pnorm':>12} {'ΔP':>12} {'Vol':>6} {'Time':>8}")
    print("-"*100)
    for key, data in all_results.items():
        for phys_label in ['2-physics', '3-physics']:
            r = data['results'][phys_label]
            print(f"{key:<10} {phys_label:<10} {r['thermal_resistance']:>8.2f} "
                  f"{r['compliance']:>12.2e} {r['pnorm_von_mises']:>12.2e} "
                  f"{r['pressure_drop']:>12.2e} {r['volume_fraction']:>6.4f} "
                  f"{r['time_s']:>7.1f}s")

    # Change summary
    print("\n\nCHANGE SUMMARY (3P vs 2P):")
    print("-"*70)
    print(f"{'Mesh':<10} {'ΔR_th':>10} {'ΔCompl':>10} {'Δσ_pnorm':>10} {'ΔΔP':>10}")
    print("-"*70)
    for key, data in all_results.items():
        r2 = data['results']['2-physics']
        r3 = data['results']['3-physics']
        d_rth = (r3['thermal_resistance'] - r2['thermal_resistance']) / r2['thermal_resistance'] * 100
        d_c = (r3['compliance'] - r2['compliance']) / abs(r2['compliance']) * 100
        d_s = (r3['pnorm_von_mises'] - r2['pnorm_von_mises']) / r2['pnorm_von_mises'] * 100
        d_p = (r3['pressure_drop'] - r2['pressure_drop']) / r2['pressure_drop'] * 100
        print(f"{key:<10} {d_rth:>+9.1f}% {d_c:>+9.1f}% {d_s:>+9.1f}% {d_p:>+9.1f}%")
