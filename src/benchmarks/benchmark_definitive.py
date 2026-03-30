"""Definitive benchmark: 2p vs 3p at high heat flux where structural safety matters.

At q_heat=20000 W/m^2, the 2p-optimal design has stress ~300 MPa which exceeds
aluminum yield (276 MPa). The 3p design adds a stress constraint to ensure
structural safety.

2p: min R_thermal  s.t. V <= 0.4
3p: min R_thermal  s.t. V <= 0.4, max_stress <= sigma_allow (184 MPa)

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.benchmark_definitive
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp
import json
import time

jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_solver import (
    setup_heat_sink_problem, forward_solve, objective_2physics
)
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
        'volume_fraction': float(jnp.mean(rho)),
    }


def run_definitive_benchmark(nelx=40, nely=20, n_iter=200, volfrac=0.4,
                              q_heat=20000.0, sigma_allow=184e6):
    """Run benchmark with stress constraint at high heat flux.

    Args:
        q_heat: heat flux (W/m^2). At 20000, 2p stress ~300 MPa > yield.
        sigma_allow: allowable stress (Pa). 276 MPa yield / 1.5 SF = 184 MPa.
    """
    print("=" * 70)
    print(f"Definitive Benchmark: High Heat Flux Stress-Constrained TO")
    print(f"Mesh: {nelx}x{nely} = {nelx*nely} elements")
    print(f"q_heat: {q_heat:.0f} W/m^2")
    print(f"sigma_allow: {sigma_allow/1e6:.0f} MPa (Al 6061-T6, SF=1.5)")
    print(f"n_iter: {n_iter}, volfrac: {volfrac}")
    print(f"JAX backend: {jax.default_backend()}")
    print("=" * 70)

    t0 = time.time()
    prob = setup_heat_sink_problem(nelx, nely, lx=2.0, ly=1.0)
    print(f"Setup time: {time.time()-t0:.1f}s")

    phys = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': q_heat,
        'w_pressure': 0.01,
    }
    phys_eval = {**phys, 'w_compliance': 0, 'w_stress': 0}

    rho_init = volfrac * jnp.ones(nelx * nely)

    # Thermal objective (normalized by initial value for stable optimization)
    from src.optimization.filters import density_filter, heaviside_projection
    rho_filt_init = density_filter(rho_init, nelx, nely, 1.5)
    rho_phys_init = heaviside_projection(rho_filt_init, 1.0)
    metrics_init = forward_solve(rho_phys_init, prob, phys_eval)
    R_th_0 = float(metrics_init['thermal_resistance'])
    dp_0 = float(metrics_init['pressure_drop'])

    print(f"\nInitial metrics at uniform density:")
    print(f"  R_thermal = {R_th_0:.1f} K")
    print(f"  pressure_drop = {dp_0:.1f}")
    print(f"  max_von_mises = {float(metrics_init['max_von_mises'])/1e6:.1f} MPa")
    print(f"  sigma_allow = {sigma_allow/1e6:.1f} MPa")

    def obj_thermal(rho_phys):
        metrics = forward_solve(rho_phys, prob, phys_eval)
        return (metrics['thermal_resistance'] / R_th_0
                + 0.01 * metrics['pressure_drop'] / max(dp_0, 1.0))

    def vol_constraint(rho_phys):
        return jnp.mean(rho_phys) / volfrac - 1.0

    def stress_constraint(rho_phys):
        metrics = forward_solve(rho_phys, prob, phys_eval)
        return metrics['max_von_mises'] / sigma_allow - 1.0

    def cb(it, rho_phys, obj_val, record):
        if it % 20 == 0 or it < 3 or it == n_iter - 1:
            cons = record.get('constraints', {})
            cstr = ', '.join(f'{k}={v:.4f}' for k, v in cons.items())
            print(f"  iter {it:3d}: obj={obj_val:10.4f}, "
                  f"vf={record['volume_fraction']:.4f}, "
                  f"{cstr}, change={record['change']:.6f}")

    # ============================================
    # Case 1: 2-Physics (no structural awareness)
    # ============================================
    print("\n" + "=" * 70)
    print("CASE 1: 2-Physics TO (no stress constraint)")
    print("  min R_th/R_th_0  s.t. V <= 0.4")
    print("=" * 70)

    constraints_2p = [(vol_constraint, 'volume')]

    t0 = time.time()
    rho_2p, hist_2p = run_mma_optimization(
        obj_thermal, constraints_2p, rho_init,
        nelx, nely, n_iter=n_iter, filter_radius=1.5, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=25,
        callback=cb
    )
    t_2p = time.time() - t0

    metrics_2p = evaluate_design(rho_2p, prob, phys_eval)
    print(f"\n2-physics: {t_2p:.1f}s ({t_2p/len(hist_2p):.2f}s/iter)")
    for k, v in metrics_2p.items():
        print(f"  {k}: {v:.6g}")
    print(f"  STRESS CHECK: {metrics_2p['max_von_mises']/1e6:.1f} MPa vs "
          f"{sigma_allow/1e6:.1f} MPa allow => "
          f"{'PASS' if metrics_2p['max_von_mises'] <= sigma_allow else 'FAIL'}")

    # ============================================
    # Case 2: 3-Physics (with stress constraint)
    # ============================================
    print("\n" + "=" * 70)
    print("CASE 2: 3-Physics TO (with stress constraint)")
    print(f"  min R_th/R_th_0  s.t. V <= 0.4, max_vm <= {sigma_allow/1e6:.0f} MPa")
    print("=" * 70)

    constraints_3p = [
        (vol_constraint, 'volume'),
        (stress_constraint, 'stress'),
    ]

    t0 = time.time()
    rho_3p, hist_3p = run_mma_optimization(
        obj_thermal, constraints_3p, rho_init,
        nelx, nely, n_iter=n_iter, filter_radius=1.5, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=25,
        callback=cb
    )
    t_3p = time.time() - t0

    metrics_3p = evaluate_design(rho_3p, prob, phys_eval)
    print(f"\n3-physics: {t_3p:.1f}s ({t_3p/len(hist_3p):.2f}s/iter)")
    for k, v in metrics_3p.items():
        print(f"  {k}: {v:.6g}")
    print(f"  STRESS CHECK: {metrics_3p['max_von_mises']/1e6:.1f} MPa vs "
          f"{sigma_allow/1e6:.1f} MPa allow => "
          f"{'PASS' if metrics_3p['max_von_mises'] <= sigma_allow else 'FAIL'}")

    # ============================================
    # Comparison
    # ============================================
    print("\n" + "=" * 70)
    print("COMPARISON: 2p (no stress limit) vs 3p (stress-constrained)")
    print("=" * 70)
    print(f"{'Metric':>25s} {'2-Physics':>15s} {'3-Physics':>15s} {'Change':>10s}")
    print("-" * 68)
    for key in ['thermal_resistance', 'T_max', 'pressure_drop',
                'compliance', 'max_von_mises', 'mean_von_mises', 'volume_fraction']:
        v2 = metrics_2p[key]
        v3 = metrics_3p[key]
        if abs(v2) > 1e-10:
            change = (v3 - v2) / abs(v2) * 100
            # Mark improvements
            if key in ['compliance', 'max_von_mises', 'mean_von_mises'] and change < 0:
                mark = " <<BETTER"
            elif key == 'thermal_resistance' and change > 0:
                mark = " (trade-off)"
            else:
                mark = ""
            print(f"  {key:>23s}: {v2:13.4g}  {v3:13.4g}  {change:+8.1f}%{mark}")

    print(f"\nStructural safety:")
    print(f"  2p: max_vm = {metrics_2p['max_von_mises']/1e6:.1f} MPa "
          f"({'SAFE' if metrics_2p['max_von_mises'] <= sigma_allow else 'UNSAFE'})")
    print(f"  3p: max_vm = {metrics_3p['max_von_mises']/1e6:.1f} MPa "
          f"({'SAFE' if metrics_3p['max_von_mises'] <= sigma_allow else 'UNSAFE'})")

    print(f"\nDesign crispness:")
    for name, rho in [('2p', rho_2p), ('3p', rho_3p)]:
        n_solid = int(jnp.sum(rho > 0.8))
        n_fluid = int(jnp.sum(rho < 0.2))
        n_gray = int(jnp.sum((rho >= 0.2) & (rho <= 0.8)))
        print(f"  {name}: solid={n_solid}, fluid={n_fluid}, gray={n_gray}")

    # Save results
    results = {
        'config': {
            'nelx': nelx, 'nely': nely, 'n_iter': n_iter,
            'volfrac': volfrac, 'q_heat': q_heat,
            'sigma_allow_Pa': sigma_allow,
            'sigma_allow_MPa': sigma_allow / 1e6,
            'R_th_0': R_th_0, 'dp_0': dp_0,
        },
        'case_2p': {
            'metrics': metrics_2p,
            'history': hist_2p,
            'time_s': t_2p,
            'rho': rho_2p.tolist(),
        },
        'case_3p': {
            'metrics': metrics_3p,
            'history': hist_3p,
            'time_s': t_3p,
            'rho': rho_3p.tolist(),
        },
    }

    os.makedirs('results', exist_ok=True)
    with open('results/benchmark_definitive.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to results/benchmark_definitive.json")

    return results


if __name__ == '__main__':
    run_definitive_benchmark(
        nelx=40, nely=20, n_iter=200, volfrac=0.4,
        q_heat=20000.0,       # High heat flux → stress exceeds yield
        sigma_allow=184e6,    # Al 6061-T6 yield/1.5
    )
