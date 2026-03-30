"""Benchmark: 2-physics vs 3-physics topology optimization comparison.

Core benchmark for the diffHeatTO paper using proper MMA optimizer.
Strategy: Run 2p first, then warm-start 3p from 2p solution with
structural constraint to show how design adapts.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.benchmark_2p_vs_3p
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp
import json
import time

jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_solver import (
    setup_heat_sink_problem, forward_solve,
    objective_2physics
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


def run_benchmark(nelx=40, nely=20, n_iter_2p=80, n_iter_3p=60, volfrac=0.4):
    """Run the 2p vs 3p benchmark."""
    print("=" * 70)
    print(f"Benchmark: 2p vs 3p Heat Sink TO")
    print(f"Mesh: {nelx}x{nely} = {nelx*nely} elements")
    print(f"Volume fraction target: {volfrac}")
    print(f"JAX backend: {jax.default_backend()}")
    print("=" * 70)

    # Setup
    t0 = time.time()
    prob = setup_heat_sink_problem(nelx, nely, lx=2.0, ly=1.0)
    print(f"\nSetup time: {time.time()-t0:.1f}s")

    phys = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
        'w_pressure': 0.01,
    }
    phys_eval = {**phys, 'w_compliance': 0, 'w_stress': 0}
    rho_init = volfrac * jnp.ones(nelx * nely)

    # Thermal objective (same for both cases)
    def obj_thermal(rho_phys):
        return objective_2physics(rho_phys, prob, phys)

    # Volume constraint
    def vol_constraint(rho_phys):
        return jnp.mean(rho_phys) / volfrac - 1.0

    def cb(it, rho_phys, obj_val, record):
        if it % 10 == 0 or it < 3:
            cons = record.get('constraints', {})
            cstr = ', '.join(f'{k}={v:.4f}' for k, v in cons.items())
            print(f"  iter {it:3d}: obj={obj_val:10.4f}, "
                  f"vf={record['volume_fraction']:.4f}, "
                  f"{cstr}, change={record['change']:.6f}")

    # ============================================
    # Case 1: 2-Physics (thermal-fluidic only)
    # ============================================
    print("\n" + "=" * 70)
    print("CASE 1: 2-Physics TO (Thermal-Fluidic)")
    print("  min R_thermal  s.t. V <= 0.4")
    print("=" * 70)

    t0 = time.time()
    rho_2p, hist_2p = run_mma_optimization(
        obj_thermal, [(vol_constraint, 'volume')], rho_init,
        nelx, nely, n_iter=n_iter_2p, filter_radius=1.5, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=20,
        callback=cb
    )
    t_2p = time.time() - t0

    metrics_2p = evaluate_design(rho_2p, prob, phys_eval)
    print(f"\n2-physics: {t_2p:.1f}s ({t_2p/len(hist_2p):.2f}s/iter)")
    for k, v in metrics_2p.items():
        print(f"  {k}: {v:.6g}")

    # ============================================
    # Case 2: 3-Physics (warm start from 2p + compliance constraint)
    # min R_thermal  s.t. V <= 0.4, C <= 0.5 * C_2p
    # ============================================
    C_2p = metrics_2p['compliance']
    C_max = 0.8 * C_2p  # Require 20% reduction in compliance

    print("\n" + "=" * 70)
    print("CASE 2: 3-Physics TO (warm start from 2p + structural constraint)")
    print(f"  min R_thermal  s.t. 0.35 <= V <= 0.4, C <= {C_max:.1f}")
    print(f"  Warm start from 2p solution (C_2p={C_2p:.1f})")
    print("=" * 70)

    def compliance_constraint(rho_phys):
        metrics = forward_solve(rho_phys, prob, phys_eval)
        return metrics['compliance'] / C_max - 1.0

    # Volume lower bound: prevent optimizer from just removing material
    def vol_lower_constraint(rho_phys):
        return 0.875 - jnp.mean(rho_phys) / volfrac  # V >= 0.875 * V_target = 0.35

    constraints_3p = [
        (vol_constraint, 'volume'),
        (vol_lower_constraint, 'vol_lower'),
        (compliance_constraint, 'compliance'),
    ]

    # Warm start from 2p solution
    # Use rho_2p as initial point (already physical density,
    # filter+projection will approximately preserve crisp design)
    t0 = time.time()
    rho_3p, hist_3p = run_mma_optimization(
        obj_thermal, constraints_3p, rho_2p.flatten(),
        nelx, nely, n_iter=n_iter_3p, filter_radius=1.5, move=0.2,
        beta_init=4.0, beta_max=32.0, beta_interval=15,
        callback=cb
    )
    t_3p = time.time() - t0

    metrics_3p = evaluate_design(rho_3p, prob, phys_eval)
    print(f"\n3-physics: {t_3p:.1f}s ({t_3p/len(hist_3p):.2f}s/iter)")
    for k, v in metrics_3p.items():
        print(f"  {k}: {v:.6g}")

    # ============================================
    # Comparison
    # ============================================
    print("\n" + "=" * 70)
    print("COMPARISON: 2-Physics vs 3-Physics")
    print("=" * 70)
    print(f"{'Metric':>25s} {'2-Physics':>15s} {'3-Physics':>15s} {'Change':>10s}")
    print("-" * 68)
    for key in ['thermal_resistance', 'T_max', 'pressure_drop',
                'compliance', 'max_von_mises', 'mean_von_mises', 'volume_fraction']:
        v2 = metrics_2p[key]
        v3 = metrics_3p[key]
        if abs(v2) > 1e-10:
            change = (v3 - v2) / abs(v2) * 100
            print(f"  {key:>23s}: {v2:13.4g}  {v3:13.4g}  {change:+8.1f}%")

    print(f"\nDesign crispness:")
    for name, rho in [('2p', rho_2p), ('3p', rho_3p)]:
        n_solid = int(jnp.sum(rho > 0.8))
        n_fluid = int(jnp.sum(rho < 0.2))
        n_gray = int(jnp.sum((rho >= 0.2) & (rho <= 0.8)))
        print(f"  {name}: solid={n_solid}, fluid={n_fluid}, gray={n_gray}")

    print(f"\nCompliance constraint: C_3p={metrics_3p['compliance']:.1f} vs C_max={C_max:.1f} "
          f"({'SATISFIED' if metrics_3p['compliance'] <= C_max * 1.01 else 'VIOLATED'})")

    # Save results
    results = {
        'config': {
            'nelx': nelx, 'nely': nely,
            'n_iter_2p': n_iter_2p, 'n_iter_3p': n_iter_3p,
            'volfrac': volfrac,
            'optimizer': 'mma_proper (mmapy)',
            'C_max': C_max, 'C_2p_baseline': C_2p,
            'strategy': 'warm_start_from_2p',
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
    with open('results/benchmark_2p_vs_3p.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to results/benchmark_2p_vs_3p.json")

    return results


if __name__ == '__main__':
    run_benchmark(nelx=40, nely=20, n_iter_2p=80, n_iter_3p=60, volfrac=0.4)
