"""AL benchmark with binding stress constraint.

Uses sigma_lim < 2p's max_vm so the constraint is actually active.
q_heat=5000, sigma_lim=70 MPa (2p achieves 83.4 MPa → constraint binding).

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.benchmark_al_constrained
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


def run_constrained_benchmark():
    nelx, nely = 30, 15
    volfrac = 0.4
    q_heat = 5000.0
    lx, ly = 2.0, 1.0
    filter_radius_phys = 0.1
    he = lx / nelx
    filter_radius_elem = filter_radius_phys / he

    # Stress limits to test (2p achieves ~83 MPa at q_heat=5000)
    sigma_limits_mpa = [70.0, 50.0]

    print("=" * 70)
    print("AL Constrained Benchmark: Binding Stress Constraints")
    print(f"q_heat = {q_heat:.0f} W/m^2")
    print(f"2p baseline max_vm ≈ 83 MPa (from Pareto w=0)")
    print(f"Testing sigma_lim = {sigma_limits_mpa} MPa")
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

    # ---- 2p baseline ----
    print("\n" + "=" * 60)
    print("2-Physics baseline (150 iterations)")
    print("=" * 60)

    def obj_2p(rho_phys):
        metrics = forward_solve(rho_phys, prob, phys)
        return (metrics['thermal_resistance'] / R_th_0
                + 0.01 * metrics['pressure_drop'] / dp_0)

    def vol_upper(rho_phys):
        return jnp.mean(rho_phys) / volfrac - 1.0
    def vol_lower(rho_phys):
        return 0.95 - jnp.mean(rho_phys) / volfrac

    def cb(it, rho_phys, obj_val, record):
        if it % 50 == 0 or it == 149:
            print(f"  iter {it:3d}: obj={obj_val:.4f}, vf={record['volume_fraction']:.4f}")

    t0 = time.time()
    rho_2p, hist_2p = run_mma_optimization(
        obj_2p, [(vol_upper, 'vu'), (vol_lower, 'vl')], rho_init,
        nelx, nely, n_iter=150, filter_radius=filter_radius_elem, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=25, callback=cb)
    t_2p = time.time() - t0

    m2 = forward_solve(rho_2p, prob, phys)
    rth_2p = float(m2['thermal_resistance'])
    vm_2p = float(jnp.max(m2['von_mises']))
    print(f"\n2p: R_th={rth_2p:.1f}, max_vm={vm_2p/1e6:.1f} MPa, time={t_2p:.0f}s")

    results = {
        'config': {
            'nelx': nelx, 'nely': nely, 'q_heat': q_heat, 'volfrac': volfrac,
        },
        'case_2p': {
            'thermal_resistance': rth_2p,
            'max_von_mises_MPa': vm_2p / 1e6,
            'compliance': float(m2['compliance']),
            'volume_fraction': float(jnp.mean(rho_2p)),
            'time_s': t_2p,
            'rho': rho_2p.tolist(),
        },
    }

    # ---- AL with different stress limits ----
    def base_obj_from_metrics(metrics):
        return (metrics['thermal_resistance'] / R_th_0
                + 0.01 * metrics['pressure_drop'] / dp_0)

    for sigma_lim_mpa in sigma_limits_mpa:
        sigma_lim = sigma_lim_mpa * 1e6
        binding = "BINDING" if vm_2p > sigma_lim else "not binding"

        print(f"\n{'=' * 60}")
        print(f"3p-AL: sigma_lim = {sigma_lim_mpa:.0f} MPa ({binding})")
        print(f"  2p max_vm = {vm_2p/1e6:.1f} MPa, constraint: {'active' if vm_2p > sigma_lim else 'inactive'}")
        print(f"{'=' * 60}")

        t0 = time.time()
        rho_al, hist_al = run_al_stress_optimization(
            base_objective_from_metrics_fn=base_obj_from_metrics,
            forward_solve_fn=forward_solve,
            rho_init=rho_init,
            nelx=nelx, nely=nely,
            prob=prob, phys_params=phys,
            sigma_lim=sigma_lim,
            volfrac=volfrac,
            n_outer=30, n_inner=5,
            mu_init=10.0, mu_max=10000.0, alpha_mu=1.1,
            filter_radius=filter_radius_elem, move=0.2,
            beta_init=1.0, beta_max=32.0, beta_interval=25,
        )
        t_al = time.time() - t0

        m3 = forward_solve(rho_al, prob, phys)
        rth_al = float(m3['thermal_resistance'])
        vm_al = float(jnp.max(m3['von_mises']))
        safe = "SATISFIED" if vm_al <= sigma_lim else "VIOLATED"

        print(f"\n3p-AL (σ≤{sigma_lim_mpa}): R_th={rth_al:.1f}, "
              f"max_vm={vm_al/1e6:.1f} MPa → {safe}, time={t_al:.0f}s")

        rth_change = (rth_al - rth_2p) / abs(rth_2p) * 100
        vm_change = (vm_al - vm_2p) / abs(vm_2p) * 100
        print(f"  vs 2p: R_th {rth_change:+.1f}%, max_vm {vm_change:+.1f}%")

        key = f'case_al_{int(sigma_lim_mpa)}'
        results[key] = {
            'sigma_lim_MPa': sigma_lim_mpa,
            'thermal_resistance': rth_al,
            'max_von_mises_MPa': vm_al / 1e6,
            'compliance': float(m3['compliance']),
            'volume_fraction': float(jnp.mean(rho_al)),
            'constraint_status': safe,
            'time_s': t_al,
            'rho': rho_al.tolist(),
            'al_history': hist_al,
            'rth_change_pct': rth_change,
            'vm_change_pct': vm_change,
        }

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Case':>20s} {'R_th':>8s} {'max_vm':>10s} {'Status':>10s}")
    print("-" * 55)
    print(f"{'2p (baseline)':>20s} {rth_2p:8.1f} {vm_2p/1e6:8.1f} MPa {'---':>10s}")
    for sigma_lim_mpa in sigma_limits_mpa:
        key = f'case_al_{int(sigma_lim_mpa)}'
        r = results[key]
        print(f"{'AL σ≤'+str(int(sigma_lim_mpa)):>20s} "
              f"{r['thermal_resistance']:8.1f} "
              f"{r['max_von_mises_MPa']:8.1f} MPa "
              f"{r['constraint_status']:>10s}")

    os.makedirs('results', exist_ok=True)
    fname = 'results/benchmark_al_constrained_30x15.json'
    with open(fname, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {fname}")


if __name__ == '__main__':
    run_constrained_benchmark()
