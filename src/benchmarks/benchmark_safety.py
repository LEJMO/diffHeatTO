"""Safety benchmark: 2p vs 3p at high heat flux where structural safety matters.

At q_heat=20000 W/m^2, the 2p-optimal design may have stress near/above
aluminum yield (276 MPa). The 3p design uses structural awareness to
find a design that balances thermal performance with structural safety.

The 3p design trades some thermal performance for structural safety,
quantifying the cost of safety in terms of thermal resistance increase.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.benchmark_safety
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


def evaluate_design(rho, prob, phys):
    """Evaluate all metrics for a given design."""
    metrics = forward_solve(rho, prob, phys)
    return {
        'thermal_resistance': float(metrics['thermal_resistance']),
        'T_max': float(metrics['T_max']),
        'T_mean': float(metrics['T_mean']),
        'pressure_drop': float(metrics['pressure_drop']),
        'compliance': float(metrics['compliance']),
        'max_von_mises': float(metrics['max_von_mises']),
        'mean_von_mises': float(metrics['mean_von_mises']),
        'pnorm_von_mises': float(metrics['pnorm_von_mises']),
        'volume_fraction': float(jnp.mean(rho)),
    }


def run_safety_benchmark(nelx=30, nely=15, n_iter=150, volfrac=0.4,
                          q_heat=20000.0, sigma_yield=276e6,
                          w_struct=0.15, lx=2.0, ly=1.0,
                          filter_radius_phys=0.1):
    """Run benchmark comparing 2p and 3p at high heat flux.

    Args:
        q_heat: Heat flux (W/m^2). High value causes high thermal stress.
        sigma_yield: Material yield stress (Pa). Al 6061-T6 = 276 MPa.
        w_struct: Structural weight in 3p objective.
    """
    he = lx / nelx
    filter_radius_elem = filter_radius_phys / he

    print("=" * 70)
    print(f"Safety Benchmark: High Heat Flux Structural Safety")
    print(f"Mesh: {nelx}x{nely} = {nelx*nely} elements (he={he:.4f})")
    print(f"Filter: R_phys={filter_radius_phys}, R_elem={filter_radius_elem:.2f}")
    print(f"q_heat: {q_heat:.0f} W/m^2")
    print(f"sigma_yield: {sigma_yield/1e6:.0f} MPa (Al 6061-T6)")
    print(f"Structural weight: {w_struct}")
    print(f"n_iter: {n_iter}, volfrac: {volfrac}")
    print(f"JAX backend: {jax.default_backend()}")
    print("=" * 70)

    t0 = time.time()
    prob = setup_heat_sink_problem(nelx, nely, lx=lx, ly=ly)
    print(f"Setup time: {time.time()-t0:.1f}s")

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

    # Normalization at initial density
    from src.optimization.filters import density_filter, heaviside_projection
    rho_phys_init = heaviside_projection(
        density_filter(rho_init, nelx, nely, filter_radius_elem), 1.0)
    m0 = forward_solve(rho_phys_init, prob, phys)
    R_th_0 = float(m0['thermal_resistance'])
    dp_0 = max(float(m0['pressure_drop']), 1.0)
    C_0 = float(m0['compliance'])
    pn_0 = float(m0['pnorm_von_mises'])

    print(f"\nInitial metrics (uniform density):")
    print(f"  R_thermal_0 = {R_th_0:.2f}")
    print(f"  max_von_mises = {float(m0['max_von_mises'])/1e6:.1f} MPa")
    print(f"  sigma_yield = {sigma_yield/1e6:.0f} MPa")

    def vol_upper(rho_phys):
        return jnp.mean(rho_phys) / volfrac - 1.0

    def vol_lower(rho_phys):
        return 0.95 - jnp.mean(rho_phys) / volfrac

    constraints = [(vol_upper, 'vol_upper'), (vol_lower, 'vol_lower')]

    def cb(it, rho_phys, obj_val, record):
        if it % 30 == 0 or it < 3 or it == n_iter - 1:
            print(f"  iter {it:3d}: obj={obj_val:10.4f}, "
                  f"vf={record['volume_fraction']:.4f}")

    # ============================================
    # Case 1: 2-Physics (thermal only)
    # ============================================
    print("\n" + "=" * 70)
    print("CASE 1: 2-Physics TO (no structural awareness)")
    print("=" * 70)

    def obj_2p(rho_phys):
        metrics = forward_solve(rho_phys, prob, phys)
        return (metrics['thermal_resistance'] / R_th_0
                + 0.01 * metrics['pressure_drop'] / dp_0)

    t0 = time.time()
    rho_2p, hist_2p = run_mma_optimization(
        obj_2p, constraints, rho_init,
        nelx, nely, n_iter=n_iter, filter_radius=filter_radius_elem, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=25,
        callback=cb
    )
    t_2p = time.time() - t0
    metrics_2p = evaluate_design(rho_2p, prob, phys)

    print(f"\n2-physics: {t_2p:.1f}s ({t_2p/len(hist_2p):.2f}s/iter)")
    stress_2p_mpa = metrics_2p['max_von_mises'] / 1e6
    safety_2p = "SAFE" if metrics_2p['max_von_mises'] <= sigma_yield else "UNSAFE"
    print(f"  R_thermal = {metrics_2p['thermal_resistance']:.2f} K")
    print(f"  max_von_mises = {stress_2p_mpa:.1f} MPa "
          f"(yield={sigma_yield/1e6:.0f} MPa) → {safety_2p}")

    # ============================================
    # Case 2: 3-Physics (structural awareness)
    # ============================================
    w_c = w_struct / 2
    w_s = w_struct / 2

    print("\n" + "=" * 70)
    print("CASE 2: 3-Physics TO (structural awareness)")
    print("=" * 70)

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
        beta_init=1.0, beta_max=32.0, beta_interval=25,
        callback=cb
    )
    t_3p = time.time() - t0
    metrics_3p = evaluate_design(rho_3p, prob, phys)

    print(f"\n3-physics: {t_3p:.1f}s ({t_3p/len(hist_3p):.2f}s/iter)")
    stress_3p_mpa = metrics_3p['max_von_mises'] / 1e6
    safety_3p = "SAFE" if metrics_3p['max_von_mises'] <= sigma_yield else "UNSAFE"
    print(f"  R_thermal = {metrics_3p['thermal_resistance']:.2f} K")
    print(f"  max_von_mises = {stress_3p_mpa:.1f} MPa "
          f"(yield={sigma_yield/1e6:.0f} MPa) → {safety_3p}")

    # ============================================
    # Comparison
    # ============================================
    print("\n" + "=" * 70)
    print("COMPARISON: 2p vs 3p at High Heat Flux")
    print("=" * 70)
    print(f"{'Metric':>25s} {'2-Physics':>15s} {'3-Physics':>15s} {'Change':>10s}")
    print("-" * 68)
    for key in ['thermal_resistance', 'T_max', 'pressure_drop',
                'compliance', 'max_von_mises', 'mean_von_mises',
                'pnorm_von_mises', 'volume_fraction']:
        v2 = metrics_2p[key]
        v3 = metrics_3p[key]
        if abs(v2) > 1e-10:
            change = (v3 - v2) / abs(v2) * 100
            mark = ""
            if key in ['compliance', 'max_von_mises', 'mean_von_mises', 'pnorm_von_mises'] and change < 0:
                mark = " <<SAFER"
            print(f"  {key:>23s}: {v2:13.4g}  {v3:13.4g}  {change:+8.1f}%{mark}")

    print(f"\n{'='*70}")
    print("STRUCTURAL SAFETY ASSESSMENT")
    print(f"{'='*70}")
    print(f"  Material: Al 6061-T6, sigma_yield = {sigma_yield/1e6:.0f} MPa")
    print(f"  2p: max_vm = {stress_2p_mpa:.1f} MPa → {safety_2p}")
    print(f"  3p: max_vm = {stress_3p_mpa:.1f} MPa → {safety_3p}")
    if safety_2p == "UNSAFE" and safety_3p == "SAFE":
        thermal_cost = (metrics_3p['thermal_resistance'] - metrics_2p['thermal_resistance']) \
                       / abs(metrics_2p['thermal_resistance']) * 100
        stress_reduction = (metrics_2p['max_von_mises'] - metrics_3p['max_von_mises']) \
                          / metrics_2p['max_von_mises'] * 100
        print(f"\n  3-PHYSICS ADVANTAGE:")
        print(f"    Stress reduction: {stress_reduction:.1f}%")
        print(f"    Thermal cost: {thermal_cost:+.1f}% R_thermal increase")
        print(f"    2p design would FAIL in service (stress > yield)")
        print(f"    3p design achieves structural safety")

    # Save
    results = {
        'config': {
            'nelx': nelx, 'nely': nely, 'n_iter': n_iter,
            'volfrac': volfrac, 'q_heat': q_heat,
            'sigma_yield_MPa': sigma_yield / 1e6,
            'w_struct': w_struct,
            'filter_radius_phys': filter_radius_phys,
            'normalization': {'R_th_0': R_th_0, 'dp_0': dp_0, 'C_0': C_0, 'pn_0': pn_0},
        },
        'case_2p': {
            'metrics': metrics_2p,
            'history': hist_2p,
            'time_s': t_2p,
            'rho': rho_2p.tolist(),
            'safety': safety_2p,
        },
        'case_3p': {
            'metrics': metrics_3p,
            'history': hist_3p,
            'time_s': t_3p,
            'rho': rho_3p.tolist(),
            'safety': safety_3p,
        },
    }

    os.makedirs('results', exist_ok=True)
    fname = f'results/benchmark_safety_{nelx}x{nely}.json'
    with open(fname, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {fname}")

    return results


if __name__ == '__main__':
    run_safety_benchmark(
        nelx=30, nely=15, n_iter=150, volfrac=0.4,
        q_heat=20000.0,         # High heat flux → high thermal stress
        sigma_yield=276e6,      # Al 6061-T6 yield stress
        w_struct=0.15,
        filter_radius_phys=0.1,
    )
