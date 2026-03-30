"""Benchmark with p-norm stress as a direct MMA constraint.

Instead of element-level AL, use a single global constraint:
  pnorm(von_mises) / sigma_lim - 1 <= 0

This is 1 constraint (not N_c) and MMA can handle it natively.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.benchmark_pnorm_constraint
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


def run_pnorm_constraint_benchmark():
    nelx, nely = 30, 15
    n_iter = 150
    volfrac = 0.4
    q_heat = 5000.0
    lx, ly = 2.0, 1.0
    filter_radius_phys = 0.1
    he = lx / nelx
    filter_radius_elem = filter_radius_phys / he

    print("=" * 70)
    print("P-norm Stress Constraint Benchmark")
    print(f"Mesh: {nelx}x{nely}, q_heat={q_heat}, VF={volfrac}")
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
    pn_0 = float(m0['pnorm_von_mises'])

    print(f"Normalization: R_th_0={R_th_0:.1f}, pn_0={pn_0/1e6:.1f} MPa")

    def vol_upper(rho_phys):
        return jnp.mean(rho_phys) / volfrac - 1.0
    def vol_lower(rho_phys):
        return 0.95 - jnp.mean(rho_phys) / volfrac

    def cb(it, rho_phys, obj_val, record):
        if it % 50 == 0 or it == n_iter - 1:
            print(f"  iter {it:3d}: obj={obj_val:.4f}, vf={record['volume_fraction']:.4f}")

    # ---- 2p baseline ----
    print("\n" + "=" * 60)
    print("2-Physics baseline")
    print("=" * 60)

    def obj_2p(rho_phys):
        metrics = forward_solve(rho_phys, prob, phys)
        return (metrics['thermal_resistance'] / R_th_0
                + 0.01 * metrics['pressure_drop'] / dp_0)

    t0 = time.time()
    rho_2p, hist_2p = run_mma_optimization(
        obj_2p, [(vol_upper, 'vu'), (vol_lower, 'vl')], rho_init,
        nelx, nely, n_iter=n_iter, filter_radius=filter_radius_elem, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=25, callback=cb)
    t_2p = time.time() - t0

    m2 = forward_solve(rho_2p, prob, phys)
    rth_2p = float(m2['thermal_resistance'])
    vm_2p = float(jnp.max(m2['von_mises']))
    pn_2p = float(m2['pnorm_von_mises'])
    print(f"\n2p: R_th={rth_2p:.1f}, max_vm={vm_2p/1e6:.1f} MPa, "
          f"pnorm_vm={pn_2p/1e6:.1f} MPa, time={t_2p:.0f}s")

    results = {
        'config': {
            'nelx': nelx, 'nely': nely, 'q_heat': q_heat,
            'volfrac': volfrac, 'n_iter': n_iter,
        },
        'case_2p': {
            'thermal_resistance': rth_2p,
            'max_von_mises_MPa': vm_2p / 1e6,
            'pnorm_von_mises_MPa': pn_2p / 1e6,
            'compliance': float(m2['compliance']),
            'volume_fraction': float(jnp.mean(rho_2p)),
            'time_s': t_2p,
            'rho': rho_2p.tolist(),
            'history': hist_2p,
        },
    }

    # ---- 3p with p-norm stress constraint ----
    # Try limits that are binding (below 2p pnorm)
    sigma_limits_mpa = [60.0, 50.0, 40.0]

    for sigma_lim_mpa in sigma_limits_mpa:
        sigma_lim = sigma_lim_mpa * 1e6

        print(f"\n{'=' * 60}")
        print(f"3p: pnorm_stress ≤ {sigma_lim_mpa:.0f} MPa "
              f"(2p={pn_2p/1e6:.1f} MPa, {'binding' if pn_2p > sigma_lim else 'not binding'})")
        print(f"{'=' * 60}")

        def make_obj_and_constraints(slim):
            def obj(rho_phys):
                metrics = forward_solve(rho_phys, prob, phys)
                return (metrics['thermal_resistance'] / R_th_0
                        + 0.01 * metrics['pressure_drop'] / dp_0)

            def stress_constraint(rho_phys):
                metrics = forward_solve(rho_phys, prob, phys)
                return metrics['pnorm_von_mises'] / slim - 1.0

            constraints = [
                (vol_upper, 'vu'),
                (vol_lower, 'vl'),
                (stress_constraint, f'pn_stress_{int(slim/1e6)}'),
            ]
            return obj, constraints

        obj_3p, constraints_3p = make_obj_and_constraints(sigma_lim)

        t0 = time.time()
        rho_3p, hist_3p = run_mma_optimization(
            obj_3p, constraints_3p, rho_init,
            nelx, nely, n_iter=n_iter, filter_radius=filter_radius_elem, move=0.2,
            beta_init=1.0, beta_max=32.0, beta_interval=25, callback=cb)
        t_3p = time.time() - t0

        m3 = forward_solve(rho_3p, prob, phys)
        rth_3p = float(m3['thermal_resistance'])
        vm_3p = float(jnp.max(m3['von_mises']))
        pn_3p = float(m3['pnorm_von_mises'])
        satisfied = "SATISFIED" if pn_3p <= sigma_lim else "VIOLATED"

        rth_chg = (rth_3p - rth_2p) / abs(rth_2p) * 100
        vm_chg = (vm_3p - vm_2p) / abs(vm_2p) * 100
        pn_chg = (pn_3p - pn_2p) / abs(pn_2p) * 100

        print(f"\n3p (σ≤{sigma_lim_mpa}): R_th={rth_3p:.1f} ({rth_chg:+.1f}%), "
              f"max_vm={vm_3p/1e6:.1f} ({vm_chg:+.1f}%), "
              f"pnorm={pn_3p/1e6:.1f} ({pn_chg:+.1f}%) → {satisfied}")
        print(f"  time={t_3p:.0f}s")

        key = f'case_3p_pn{int(sigma_lim_mpa)}'
        results[key] = {
            'sigma_lim_MPa': sigma_lim_mpa,
            'thermal_resistance': rth_3p,
            'max_von_mises_MPa': vm_3p / 1e6,
            'pnorm_von_mises_MPa': pn_3p / 1e6,
            'compliance': float(m3['compliance']),
            'volume_fraction': float(jnp.mean(rho_3p)),
            'constraint_status': satisfied,
            'time_s': t_3p,
            'rho': rho_3p.tolist(),
            'history': hist_3p,
            'rth_change_pct': rth_chg,
            'vm_change_pct': vm_chg,
            'pn_change_pct': pn_chg,
        }

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY: P-norm Stress Constraint")
    print(f"{'=' * 70}")
    print(f"{'Case':>20s} {'R_th':>8s} {'max_vm':>10s} {'pnorm':>10s} {'Status':>10s}")
    print("-" * 65)
    print(f"{'2p (baseline)':>20s} {rth_2p:8.1f} {vm_2p/1e6:8.1f} MPa "
          f"{pn_2p/1e6:8.1f} MPa {'---':>10s}")
    for slim in sigma_limits_mpa:
        key = f'case_3p_pn{int(slim)}'
        r = results[key]
        print(f"{'3p σ≤'+str(int(slim)):>20s} "
              f"{r['thermal_resistance']:8.1f} "
              f"{r['max_von_mises_MPa']:8.1f} MPa "
              f"{r['pnorm_von_mises_MPa']:8.1f} MPa "
              f"{r['constraint_status']:>10s}")

    os.makedirs('results', exist_ok=True)
    fname = 'results/benchmark_pnorm_constraint_30x15.json'
    with open(fname, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {fname}")


if __name__ == '__main__':
    run_pnorm_constraint_benchmark()
