"""Mesh convergence study: 2p vs 3p across mesh sizes.

Tests whether the 3p advantage is mesh-dependent.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.benchmark_mesh_convergence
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
from src.optimization.filters import density_filter, heaviside_projection


def run_single_case(nelx, nely, n_iter, volfrac, lx, ly, filter_radius_phys,
                    w_struct, phys_base):
    """Run one 2p vs 3p comparison."""
    he = lx / nelx
    filter_radius_elem = filter_radius_phys / he

    prob = setup_heat_sink_problem(nelx, nely, lx=lx, ly=ly)
    phys = {**phys_base, 'q_stress': 0.5, 'p_stress_norm': 8.0}

    rho_init = volfrac * jnp.ones(nelx * nely)
    rho_phys_init = heaviside_projection(
        density_filter(rho_init, nelx, nely, filter_radius_elem), 1.0)
    m0 = forward_solve(rho_phys_init, prob, phys)
    R_th_0 = float(m0['thermal_resistance'])
    dp_0 = max(float(m0['pressure_drop']), 1.0)
    C_0 = float(m0['compliance'])
    pn_0 = float(m0['pnorm_von_mises'])

    def vol_upper(rho_phys):
        return jnp.mean(rho_phys) / volfrac - 1.0
    def vol_lower(rho_phys):
        return 0.95 - jnp.mean(rho_phys) / volfrac
    constraints = [(vol_upper, 'vu'), (vol_lower, 'vl')]

    def cb(it, rho_phys, obj_val, record):
        if it % 50 == 0 or it == n_iter - 1:
            print(f"    iter {it:3d}: obj={obj_val:.4f}, vf={record['volume_fraction']:.4f}")

    results = {}

    # 2-Physics
    print(f"  2-Physics...")
    def obj_2p(rho_phys):
        metrics = forward_solve(rho_phys, prob, phys)
        return (metrics['thermal_resistance'] / R_th_0
                + 0.01 * metrics['pressure_drop'] / dp_0)

    t0 = time.time()
    rho_2p, hist_2p = run_mma_optimization(
        obj_2p, constraints, rho_init,
        nelx, nely, n_iter=n_iter, filter_radius=filter_radius_elem, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=25, callback=cb)
    t_2p = time.time() - t0

    m2 = forward_solve(rho_2p, prob, phys)
    results['case_2p'] = {
        'thermal_resistance': float(m2['thermal_resistance']),
        'compliance': float(m2['compliance']),
        'max_von_mises': float(m2['max_von_mises']),
        'pnorm_von_mises': float(m2['pnorm_von_mises']),
        'volume_fraction': float(jnp.mean(rho_2p)),
        'time_s': t_2p,
    }

    # 3-Physics
    print(f"  3-Physics (w={w_struct})...")
    w_c = w_struct / 2
    w_s = w_struct / 2

    def obj_3p(rho_phys):
        metrics = forward_solve(rho_phys, prob, phys)
        return (metrics['thermal_resistance'] / R_th_0
                + 0.01 * metrics['pressure_drop'] / dp_0
                + w_c * metrics['compliance'] / C_0
                + w_s * metrics['pnorm_von_mises'] / pn_0)

    t0 = time.time()
    rho_3p, hist_3p = run_mma_optimization(
        obj_3p, constraints, rho_init,
        nelx, nely, n_iter=n_iter, filter_radius=filter_radius_elem, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=25, callback=cb)
    t_3p = time.time() - t0

    m3 = forward_solve(rho_3p, prob, phys)
    results['case_3p'] = {
        'thermal_resistance': float(m3['thermal_resistance']),
        'compliance': float(m3['compliance']),
        'max_von_mises': float(m3['max_von_mises']),
        'pnorm_von_mises': float(m3['pnorm_von_mises']),
        'volume_fraction': float(jnp.mean(rho_3p)),
        'time_s': t_3p,
    }

    # Improvements
    for key in ['thermal_resistance', 'compliance', 'max_von_mises', 'pnorm_von_mises']:
        v2 = results['case_2p'][key]
        v3 = results['case_3p'][key]
        results[f'change_{key}'] = (v3 - v2) / abs(v2) * 100

    return results


def run_mesh_convergence():
    meshes = [
        (20, 10, 100),   # Coarse, fewer iterations
        (30, 15, 150),   # Medium
    ]

    lx, ly = 2.0, 1.0
    volfrac = 0.4
    w_struct = 0.15
    filter_radius_phys = 0.1

    phys_base = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
        'w_pressure': 0.01, 'w_compliance': 0, 'w_stress': 0,
    }

    print("=" * 70)
    print("Mesh Convergence Study: 2p vs 3p")
    print(f"w_struct={w_struct}, filter_radius_phys={filter_radius_phys}")
    print(f"JAX backend: {jax.default_backend()}")
    print("=" * 70)

    all_results = []

    for nelx, nely, n_iter in meshes:
        he = lx / nelx
        n_elem = nelx * nely
        fr_elem = filter_radius_phys / he

        print(f"\n{'='*60}")
        print(f"Mesh: {nelx}x{nely} = {n_elem} elements (he={he:.4f}, "
              f"filter_R={fr_elem:.2f} elem)")
        print(f"{'='*60}")

        result = run_single_case(
            nelx, nely, n_iter, volfrac, lx, ly, filter_radius_phys,
            w_struct, phys_base)

        result['mesh'] = f'{nelx}x{nely}'
        result['n_elem'] = n_elem
        result['he'] = he
        result['filter_radius_elem'] = fr_elem
        all_results.append(result)

        print(f"\n  Summary {nelx}x{nely}:")
        for key in ['thermal_resistance', 'compliance', 'max_von_mises']:
            v2 = result['case_2p'][key]
            v3 = result['case_3p'][key]
            chg = result[f'change_{key}']
            label = 'BETTER' if chg < 0 else 'WORSE'
            if key == 'max_von_mises':
                print(f"    {key}: 2p={v2/1e6:.1f} MPa, 3p={v3/1e6:.1f} MPa ({chg:+.1f}% {label})")
            else:
                print(f"    {key}: 2p={v2:.1f}, 3p={v3:.1f} ({chg:+.1f}% {label})")

    # Summary table
    print("\n" + "=" * 70)
    print("MESH CONVERGENCE SUMMARY")
    print("=" * 70)
    print(f"{'Mesh':>8s} {'n_elem':>6s} {'R_th change':>12s} {'C change':>12s} "
          f"{'vm change':>12s}")
    print("-" * 55)
    for r in all_results:
        print(f"  {r['mesh']:>6s}  {r['n_elem']:5d}  "
              f"{r['change_thermal_resistance']:+10.1f}%  "
              f"{r['change_compliance']:+10.1f}%  "
              f"{r['change_max_von_mises']:+10.1f}%")

    # Save
    os.makedirs('results', exist_ok=True)
    with open('results/mesh_convergence.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to results/mesh_convergence.json")


if __name__ == '__main__':
    run_mesh_convergence()
