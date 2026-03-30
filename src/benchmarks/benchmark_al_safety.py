"""Safety benchmark with Augmented Lagrangian stress constraint.

Compares:
  - 2p: thermal-only optimization (no structural awareness)
  - 3p-AL: thermal + AL stress constraint (sigma_vm <= sigma_yield)

The AL approach enforces a HARD stress constraint, unlike the weighted-sum
approach in benchmark_safety.py which fundamentally cannot enforce limits.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.benchmark_al_safety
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
from src.optimization.al_optimizer import run_al_stress_optimization
from src.optimization.filters import density_filter, heaviside_projection


def run_al_safety_benchmark(nelx=30, nely=15, n_iter_2p=150,
                             n_outer_al=30, n_inner_al=5,
                             volfrac=0.4, q_heat=5000.0,
                             sigma_yield=276e6,
                             lx=2.0, ly=1.0,
                             filter_radius_phys=0.1):
    """Compare 2p (no stress awareness) vs 3p-AL (hard stress constraint)."""
    he = lx / nelx
    filter_radius_elem = filter_radius_phys / he

    print("=" * 70)
    print("AL Safety Benchmark: Hard Stress Constraint via Augmented Lagrangian")
    print(f"Mesh: {nelx}x{nely} = {nelx*nely} elements (he={he:.4f})")
    print(f"q_heat: {q_heat:.0f} W/m^2, sigma_yield: {sigma_yield/1e6:.0f} MPa")
    print(f"2p: {n_iter_2p} MMA iterations")
    print(f"3p-AL: {n_outer_al} outer x {n_inner_al} inner = {n_outer_al*n_inner_al} max MMA iter")
    print(f"JAX backend: {jax.default_backend()}")
    print("=" * 70)

    prob = setup_heat_sink_problem(nelx, nely, lx=lx, ly=ly)
    phys = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': q_heat,
        'w_pressure': 0.01, 'w_compliance': 0, 'w_stress': 0,
        'q_stress': 0.5, 'p_stress_norm': 8.0,
    }

    rho_init = volfrac * jnp.ones(nelx * nely)

    # Normalization
    rho_phys_init = heaviside_projection(
        density_filter(rho_init, nelx, nely, filter_radius_elem), 1.0)
    m0 = forward_solve(rho_phys_init, prob, phys)
    R_th_0 = float(m0['thermal_resistance'])
    dp_0 = max(float(m0['pressure_drop']), 1.0)

    print(f"\nNormalization: R_th_0={R_th_0:.1f}, dp_0={dp_0:.1f}")
    print(f"Initial max_vm: {float(jnp.max(m0['von_mises']))/1e6:.1f} MPa")

    # ============================================
    # Case 1: 2-Physics (no structural awareness)
    # ============================================
    print("\n" + "=" * 70)
    print("CASE 1: 2-Physics TO (thermal-fluidic only)")
    print("=" * 70)

    def obj_2p(rho_phys):
        metrics = forward_solve(rho_phys, prob, phys)
        return (metrics['thermal_resistance'] / R_th_0
                + 0.01 * metrics['pressure_drop'] / dp_0)

    def vol_upper(rho_phys):
        return jnp.mean(rho_phys) / volfrac - 1.0
    def vol_lower(rho_phys):
        return 0.95 - jnp.mean(rho_phys) / volfrac
    constraints_2p = [(vol_upper, 'vu'), (vol_lower, 'vl')]

    def cb_2p(it, rho_phys, obj_val, record):
        if it % 50 == 0 or it == n_iter_2p - 1:
            print(f"  iter {it:3d}: obj={obj_val:.4f}, vf={record['volume_fraction']:.4f}")

    t0 = time.time()
    rho_2p, hist_2p = run_mma_optimization(
        obj_2p, constraints_2p, rho_init,
        nelx, nely, n_iter=n_iter_2p, filter_radius=filter_radius_elem, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=25, callback=cb_2p)
    t_2p = time.time() - t0

    m2 = forward_solve(rho_2p, prob, phys)
    vm_2p = float(jnp.max(m2['von_mises']))
    rth_2p = float(m2['thermal_resistance'])
    safe_2p = "SAFE" if vm_2p <= sigma_yield else "UNSAFE"

    print(f"\n2p result: R_th={rth_2p:.1f}, max_vm={vm_2p/1e6:.1f} MPa → {safe_2p}")
    print(f"  Time: {t_2p:.0f}s")

    # ============================================
    # Case 2: 3-Physics with AL stress constraint
    # ============================================
    print("\n" + "=" * 70)
    print("CASE 2: 3-Physics TO with AL stress constraint")
    print(f"  sigma_lim = {sigma_yield/1e6:.0f} MPa (Al 6061-T6)")
    print("=" * 70)

    def base_obj_from_metrics(metrics):
        return (metrics['thermal_resistance'] / R_th_0
                + 0.01 * metrics['pressure_drop'] / dp_0)

    t0 = time.time()
    rho_al, hist_al = run_al_stress_optimization(
        base_objective_from_metrics_fn=base_obj_from_metrics,
        forward_solve_fn=forward_solve,
        rho_init=rho_init,
        nelx=nelx, nely=nely,
        prob=prob, phys_params=phys,
        sigma_lim=sigma_yield,
        volfrac=volfrac,
        n_outer=n_outer_al,
        n_inner=n_inner_al,
        mu_init=10.0,
        mu_max=10000.0,
        alpha_mu=1.1,
        filter_radius=filter_radius_elem,
        move=0.2,
        beta_init=1.0,
        beta_max=32.0,
        beta_interval=25,
    )
    t_al = time.time() - t0

    m3 = forward_solve(rho_al, prob, phys)
    vm_al = float(jnp.max(m3['von_mises']))
    rth_al = float(m3['thermal_resistance'])
    safe_al = "SAFE" if vm_al <= sigma_yield else "UNSAFE"

    print(f"\n3p-AL result: R_th={rth_al:.1f}, max_vm={vm_al/1e6:.1f} MPa → {safe_al}")
    print(f"  Time: {t_al:.0f}s")

    # ============================================
    # Comparison
    # ============================================
    print("\n" + "=" * 70)
    print("COMPARISON: 2p vs 3p-AL")
    print("=" * 70)

    metrics_2p = {
        'thermal_resistance': rth_2p,
        'compliance': float(m2['compliance']),
        'max_von_mises': vm_2p,
        'pnorm_von_mises': float(m2['pnorm_von_mises']),
        'volume_fraction': float(jnp.mean(rho_2p)),
        'safety': safe_2p,
        'time_s': t_2p,
    }
    metrics_al = {
        'thermal_resistance': rth_al,
        'compliance': float(m3['compliance']),
        'max_von_mises': vm_al,
        'pnorm_von_mises': float(m3['pnorm_von_mises']),
        'volume_fraction': float(jnp.mean(rho_al)),
        'safety': safe_al,
        'time_s': t_al,
    }

    print(f"{'Metric':>25s} {'2-Physics':>15s} {'3p-AL':>15s} {'Change':>10s}")
    print("-" * 68)
    for key in ['thermal_resistance', 'compliance', 'max_von_mises', 'volume_fraction']:
        v2 = metrics_2p[key]
        v3 = metrics_al[key]
        if abs(v2) > 1e-10:
            change = (v3 - v2) / abs(v2) * 100
            unit = " MPa" if 'mises' in key else ""
            if 'mises' in key:
                print(f"  {key:>23s}: {v2/1e6:13.1f}  {v3/1e6:13.1f}  {change:+8.1f}%")
            else:
                print(f"  {key:>23s}: {v2:13.4g}  {v3:13.4g}  {change:+8.1f}%")
    print(f"  {'safety':>23s}: {safe_2p:>13s}  {safe_al:>13s}")

    if safe_2p == "UNSAFE" and safe_al == "SAFE":
        thermal_cost = (rth_al - rth_2p) / abs(rth_2p) * 100
        stress_reduction = (vm_2p - vm_al) / vm_2p * 100
        print(f"\n  3p-AL ADVANTAGE:")
        print(f"    Stress reduction: {stress_reduction:.1f}%")
        print(f"    Thermal cost: {thermal_cost:+.1f}% R_thermal increase")
        print(f"    2p would FAIL (stress {vm_2p/1e6:.0f} > yield {sigma_yield/1e6:.0f} MPa)")
        print(f"    3p-AL achieves structural safety via hard constraint")

    # Save
    results = {
        'config': {
            'nelx': nelx, 'nely': nely,
            'n_iter_2p': n_iter_2p,
            'n_outer_al': n_outer_al, 'n_inner_al': n_inner_al,
            'volfrac': volfrac, 'q_heat': q_heat,
            'sigma_yield_MPa': sigma_yield / 1e6,
            'filter_radius_phys': filter_radius_phys,
        },
        'case_2p': {
            'metrics': metrics_2p,
            'rho': rho_2p.tolist(),
            'history': hist_2p,
        },
        'case_3p_al': {
            'metrics': metrics_al,
            'rho': rho_al.tolist(),
            'al_history': hist_al,
        },
    }

    os.makedirs('results', exist_ok=True)
    fname = f'results/benchmark_al_safety_{nelx}x{nely}.json'
    with open(fname, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {fname}")

    return results


if __name__ == '__main__':
    # Fair comparison: same total iterations (150)
    run_al_safety_benchmark(
        nelx=30, nely=15,
        n_iter_2p=150,
        n_outer_al=15, n_inner_al=10,  # 15*10=150 total
        volfrac=0.4,
        q_heat=5000.0,
        sigma_yield=276e6,
        filter_radius_phys=0.1,
    )
