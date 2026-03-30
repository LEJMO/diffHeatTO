"""Stress-focused Pareto sweep: all structural weight on p-norm stress only.

Instead of splitting w_struct equally between compliance and stress,
puts all weight on stress to maximize stress reduction.

Also tests higher p-norm exponent (P=12 vs P=8) for tighter stress control.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.benchmark_stress_focus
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


def run_stress_focus():
    nelx, nely = 30, 15
    n_iter = 150
    volfrac = 0.4
    q_heat = 5000.0
    lx, ly = 2.0, 1.0
    filter_radius_phys = 0.1
    he = lx / nelx
    filter_radius_elem = filter_radius_phys / he

    print("=" * 70)
    print("Stress-Focused Benchmark")
    print(f"Mesh: {nelx}x{nely}, q_heat={q_heat}, VF={volfrac}")
    print(f"JAX backend: {jax.default_backend()}")
    print("=" * 70)

    prob = setup_heat_sink_problem(nelx, nely, lx=lx, ly=ly)

    # Test two p-norm exponents
    for p_norm in [8, 12]:
        phys = {
            'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
            'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
            'rho_f': 1000.0, 'cp': 4182.0,
            'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
            'u_in': 1.0, 'T_in': 300.0, 'q_heat': q_heat,
            'w_pressure': 0.01, 'w_compliance': 0, 'w_stress': 0,
            'q_stress': 0.5, 'p_stress_norm': p_norm,
        }

        rho_init = volfrac * jnp.ones(nelx * nely)

        # Normalization
        rho_phys_init = heaviside_projection(
            density_filter(rho_init, nelx, nely, filter_radius_elem), 1.0)
        m0 = forward_solve(rho_phys_init, prob, phys)
        R_th_0 = float(m0['thermal_resistance'])
        dp_0 = max(float(m0['pressure_drop']), 1.0)
        pn_0 = float(m0['pnorm_von_mises'])

        print(f"\n{'='*70}")
        print(f"P-norm exponent = {p_norm}")
        print(f"Normalization: R_th_0={R_th_0:.1f}, pn_0={pn_0/1e6:.1f} MPa")
        print(f"{'='*70}")

        def vol_upper(rho_phys):
            return jnp.mean(rho_phys) / volfrac - 1.0
        def vol_lower(rho_phys):
            return 0.95 - jnp.mean(rho_phys) / volfrac
        constraints = [(vol_upper, 'vu'), (vol_lower, 'vl')]

        def cb(it, rho_phys, obj_val, record):
            if it % 50 == 0 or it == n_iter - 1:
                print(f"    iter {it:3d}: obj={obj_val:.4f}, vf={record['volume_fraction']:.4f}")

        # Baseline: w_stress = 0
        print(f"\n--- Baseline (w_stress=0) ---")
        def obj_baseline(rho_phys):
            metrics = forward_solve(rho_phys, prob, phys)
            return (metrics['thermal_resistance'] / R_th_0
                    + 0.01 * metrics['pressure_drop'] / dp_0)

        t0 = time.time()
        rho_bl, _ = run_mma_optimization(
            obj_baseline, constraints, rho_init,
            nelx, nely, n_iter=n_iter, filter_radius=filter_radius_elem, move=0.2,
            beta_init=1.0, beta_max=32.0, beta_interval=25, callback=cb)
        t_bl = time.time() - t0

        m_bl = forward_solve(rho_bl, prob, phys)
        rth_bl = float(m_bl['thermal_resistance'])
        vm_bl = float(m_bl['max_von_mises'])
        pn_bl = float(m_bl['pnorm_von_mises'])
        print(f"  Baseline: R_th={rth_bl:.1f}, max_vm={vm_bl/1e6:.1f} MPa, "
              f"pnorm={pn_bl/1e6:.1f} MPa, time={t_bl:.0f}s")

        # Stress-only weights: w_compliance=0, w_stress varies
        w_stress_values = [0.15, 0.20, 0.25, 0.30, 0.40]
        results = []

        for w_s in w_stress_values:
            def make_obj(ws):
                def obj(rho_phys):
                    metrics = forward_solve(rho_phys, prob, phys)
                    return (metrics['thermal_resistance'] / R_th_0
                            + 0.01 * metrics['pressure_drop'] / dp_0
                            + ws * metrics['pnorm_von_mises'] / pn_0)
                return obj

            obj_fn = make_obj(w_s)

            print(f"\n--- w_stress={w_s:.2f}, w_compliance=0 (P={p_norm}) ---")
            t0 = time.time()
            rho_opt, _ = run_mma_optimization(
                obj_fn, constraints, rho_init,
                nelx, nely, n_iter=n_iter, filter_radius=filter_radius_elem, move=0.2,
                beta_init=1.0, beta_max=32.0, beta_interval=25, callback=cb)
            elapsed = time.time() - t0

            m = forward_solve(rho_opt, prob, phys)
            rth = float(m['thermal_resistance'])
            vm = float(m['max_von_mises'])
            pn = float(m['pnorm_von_mises'])
            vf = float(jnp.mean(rho_opt))

            drth = (rth - rth_bl) / abs(rth_bl) * 100
            dvm = (vm - vm_bl) / abs(vm_bl) * 100
            dpn = (pn - pn_bl) / abs(pn_bl) * 100

            print(f"  Result: R_th={rth:.1f} ({drth:+.1f}%), max_vm={vm/1e6:.1f} ({dvm:+.1f}%), "
                  f"pnorm={pn/1e6:.1f} ({dpn:+.1f}%), vf={vf:.4f}, time={elapsed:.0f}s")

            results.append({
                'p_norm': p_norm,
                'w_stress': w_s,
                'w_compliance': 0,
                'thermal_resistance': rth,
                'max_von_mises_MPa': vm / 1e6,
                'pnorm_von_mises_MPa': pn / 1e6,
                'volume_fraction': vf,
                'drth_pct': drth,
                'dvm_pct': dvm,
                'dpn_pct': dpn,
                'time_s': elapsed,
            })

        # Summary for this p_norm
        print(f"\n{'='*70}")
        print(f"SUMMARY (P={p_norm}): Stress-only weighting vs baseline")
        print(f"Baseline: R_th={rth_bl:.1f}, max_vm={vm_bl/1e6:.1f} MPa, pnorm={pn_bl/1e6:.1f} MPa")
        print(f"{'='*70}")
        print(f"{'w_s':>6s} {'R_th':>8s} {'ΔR_th':>8s} {'max_vm':>10s} {'Δvm':>8s} {'pnorm':>10s} {'Δpn':>8s}")
        print("-" * 65)
        for r in results:
            print(f"  {r['w_stress']:.2f} {r['thermal_resistance']:8.1f} {r['drth_pct']:+7.1f}% "
                  f"{r['max_von_mises_MPa']:8.1f} MPa {r['dvm_pct']:+7.1f}% "
                  f"{r['pnorm_von_mises_MPa']:8.1f} MPa {r['dpn_pct']:+7.1f}%")

    # Save all results
    os.makedirs('results', exist_ok=True)
    fname = 'results/benchmark_stress_focus_30x15.json'
    with open(fname, 'w') as f:
        json.dump({'results': results}, f, indent=2)
    print(f"\nSaved to {fname}")


if __name__ == '__main__':
    run_stress_focus()
