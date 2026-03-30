"""Pareto sweep: thermal vs structural trade-off with p-norm stress.

Runs multiple optimizations with different structural weights to trace
the Pareto front between thermal resistance and structural performance.
Uses p-norm stress (P=8), qp-relaxation (q=0.5), physical filter radius.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.benchmark_pareto
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp
import json
import time

jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_solver import setup_heat_sink_problem, forward_solve
from src.optimization.mma_optimizer import run_mma_optimization


def run_pareto_sweep(nelx=30, nely=15, n_iter=150, volfrac=0.4,
                     w_values=None, lx=2.0, ly=1.0,
                     filter_radius_phys=0.1, q_heat=5000.0):
    """Sweep structural weight to trace Pareto front."""
    if w_values is None:
        w_values = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]

    he = lx / nelx
    filter_radius_elem = filter_radius_phys / he

    print("=" * 70)
    print(f"Pareto Sweep: Thermal vs Structural Trade-off")
    print(f"Mesh: {nelx}x{nely} = {nelx*nely} elements (he={he:.4f})")
    print(f"Filter: R_phys={filter_radius_phys}, R_elem={filter_radius_elem:.2f}")
    print(f"q_heat: {q_heat:.0f} W/m^2")
    print(f"Structural weights: {w_values}")
    print(f"n_iter: {n_iter}, volfrac: {volfrac}")
    print(f"JAX backend: {jax.default_backend()}")
    print("=" * 70)

    t0 = time.time()
    prob = setup_heat_sink_problem(nelx, nely, lx=lx, ly=ly)
    setup_time = time.time() - t0
    print(f"Setup time: {setup_time:.1f}s")

    phys = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': q_heat,
        'w_pressure': 0.01, 'w_compliance': 0, 'w_stress': 0,
        'q_stress': 0.5,
        'p_stress_norm': 8.0,
    }

    rho_init = volfrac * jnp.ones(nelx * nely)

    # Normalization constants
    from src.optimization.filters import density_filter, heaviside_projection
    rho_phys_init = heaviside_projection(
        density_filter(rho_init, nelx, nely, filter_radius_elem), 1.0)
    m0 = forward_solve(rho_phys_init, prob, phys)
    R_th_0 = float(m0['thermal_resistance'])
    dp_0 = max(float(m0['pressure_drop']), 1.0)
    C_0 = float(m0['compliance'])
    pn_0 = float(m0['pnorm_von_mises'])
    print(f"\nNormalization: R_th_0={R_th_0:.1f}, C_0={C_0:.1f}, pn_0={pn_0:.1e}")

    def vol_upper(rho_phys):
        return jnp.mean(rho_phys) / volfrac - 1.0

    def vol_lower(rho_phys):
        return 0.95 - jnp.mean(rho_phys) / volfrac

    constraints = [(vol_upper, 'vol_upper'), (vol_lower, 'vol_lower')]
    pareto_results = []

    for i, w_struct in enumerate(w_values):
        print(f"\n{'='*70}")
        print(f"Pareto point {i+1}/{len(w_values)}: w_struct={w_struct:.2f}")
        print(f"{'='*70}")

        w_c = w_struct / 2
        w_s = w_struct / 2

        def make_objective(wc, ws):
            def obj(rho_phys):
                metrics = forward_solve(rho_phys, prob, phys)
                return (metrics['thermal_resistance'] / R_th_0
                        + 0.01 * metrics['pressure_drop'] / dp_0
                        + wc * metrics['compliance'] / C_0
                        + ws * metrics['pnorm_von_mises'] / pn_0)
            return obj

        obj_fn = make_objective(w_c, w_s)

        def cb(it, rho_phys, obj_val, record):
            if it % 50 == 0 or it == n_iter - 1:
                print(f"  iter {it:3d}: obj={obj_val:.4f}, "
                      f"vf={record['volume_fraction']:.4f}")

        t0 = time.time()
        rho_opt, hist = run_mma_optimization(
            obj_fn, constraints, rho_init,
            nelx, nely, n_iter=n_iter, filter_radius=filter_radius_elem, move=0.2,
            beta_init=1.0, beta_max=32.0, beta_interval=25,
            callback=cb
        )
        opt_time = time.time() - t0

        metrics = forward_solve(rho_opt, prob, phys)
        result = {
            'w_struct': w_struct,
            'thermal_resistance': float(metrics['thermal_resistance']),
            'T_max': float(metrics['T_max']),
            'compliance': float(metrics['compliance']),
            'max_von_mises': float(metrics['max_von_mises']),
            'mean_von_mises': float(metrics['mean_von_mises']),
            'pnorm_von_mises': float(metrics['pnorm_von_mises']),
            'pressure_drop': float(metrics['pressure_drop']),
            'volume_fraction': float(jnp.mean(rho_opt)),
            'time_s': opt_time,
            'n_iters': len(hist),
            'rho': rho_opt.tolist(),
        }
        pareto_results.append(result)

        print(f"  Result: R_th={result['thermal_resistance']:.2f}, "
              f"C={result['compliance']:.1f}, "
              f"vm={result['max_von_mises']/1e6:.1f} MPa, "
              f"pn_vm={result['pnorm_von_mises']/1e6:.1f} MPa, "
              f"vf={result['volume_fraction']:.4f}, "
              f"t={opt_time:.0f}s")

    # Summary table
    print("\n" + "=" * 70)
    print("PARETO SWEEP SUMMARY")
    print("=" * 70)
    print(f"{'w_struct':>8s} {'R_th':>10s} {'Compliance':>12s} "
          f"{'max_vm (MPa)':>14s} {'pnorm_vm (MPa)':>16s} {'VF':>8s}")
    print("-" * 72)
    for r in pareto_results:
        print(f"  {r['w_struct']:6.2f}  {r['thermal_resistance']:10.2f}  "
              f"{r['compliance']:12.1f}  "
              f"{r['max_von_mises']/1e6:14.1f}  "
              f"{r['pnorm_von_mises']/1e6:16.1f}  "
              f"{r['volume_fraction']:8.4f}")

    # Trade-off from w=0 baseline
    r0 = pareto_results[0]
    if r0['w_struct'] == 0.0:
        print(f"\nTrade-off relative to w=0.0:")
        for r in pareto_results[1:]:
            print(f"\n  w={r['w_struct']:.2f}:")
            for k in ['thermal_resistance', 'compliance', 'max_von_mises', 'pnorm_von_mises']:
                v0 = r0[k]
                vw = r[k]
                change = (vw - v0) / abs(v0) * 100
                print(f"    {k:>20s}: {v0:12.4g} → {vw:12.4g} ({change:+.1f}%)")

    # Save
    results = {
        'config': {
            'nelx': nelx, 'nely': nely, 'n_iter': n_iter,
            'volfrac': volfrac, 'w_values': w_values,
            'q_heat': q_heat,
            'filter_radius_phys': filter_radius_phys,
            'filter_radius_elem': filter_radius_elem,
            'q_stress': 0.5, 'p_stress_norm': 8.0,
            'normalization': {'R_th_0': R_th_0, 'dp_0': dp_0, 'C_0': C_0, 'pn_0': pn_0},
        },
        'pareto_points': pareto_results,
    }

    os.makedirs('results', exist_ok=True)
    fname = f'results/benchmark_pareto_{nelx}x{nely}.json'
    with open(fname, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {fname}")

    return results


if __name__ == '__main__':
    run_pareto_sweep(nelx=30, nely=15, n_iter=150, volfrac=0.4,
                     w_values=[0.0, 0.05, 0.10, 0.15, 0.20, 0.30],
                     filter_radius_phys=0.1)
