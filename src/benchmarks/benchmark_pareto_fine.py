"""Fine-grained Pareto sweep around w=0.20 sweet spot with volume bounds.

Tests w_struct = [0.15, 0.18, 0.20, 0.22, 0.25, 0.30] with consistent
volume bounds [0.95*VF, VF] for fair comparison.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.benchmark_pareto_fine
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


def run_pareto_fine():
    nelx, nely = 30, 15
    n_iter = 150
    volfrac = 0.4
    q_heat = 5000.0
    lx, ly = 2.0, 1.0
    filter_radius_phys = 0.1
    he = lx / nelx
    filter_radius_elem = filter_radius_phys / he

    w_values = [0.00, 0.15, 0.18, 0.20, 0.22, 0.25, 0.30, 0.40]

    print("=" * 70)
    print("Fine Pareto Sweep with Volume Bounds")
    print(f"Mesh: {nelx}x{nely}, q_heat={q_heat}, VF={volfrac}")
    print(f"w_struct values: {w_values}")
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
    C_0 = float(m0['compliance'])
    pn_0 = float(m0['pnorm_von_mises'])

    print(f"Normalization: R_th_0={R_th_0:.1f}, C_0={C_0:.1f}, pn_0={pn_0/1e6:.1f} MPa")

    def vol_upper(rho_phys):
        return jnp.mean(rho_phys) / volfrac - 1.0
    def vol_lower(rho_phys):
        return 0.95 - jnp.mean(rho_phys) / volfrac
    constraints = [(vol_upper, 'vu'), (vol_lower, 'vl')]

    all_results = []

    for w in w_values:
        w_c = w / 2
        w_s = w / 2

        def make_obj(wc, ws):
            def obj(rho_phys):
                metrics = forward_solve(rho_phys, prob, phys)
                f = (metrics['thermal_resistance'] / R_th_0
                     + 0.01 * metrics['pressure_drop'] / dp_0)
                if wc > 0 or ws > 0:
                    f = f + wc * metrics['compliance'] / C_0 + ws * metrics['pnorm_von_mises'] / pn_0
                return f
            return obj

        obj_fn = make_obj(w_c, w_s)

        def cb(it, rho_phys, obj_val, record):
            if it % 50 == 0 or it == n_iter - 1:
                print(f"    iter {it:3d}: obj={obj_val:.4f}, vf={record['volume_fraction']:.4f}")

        print(f"\n{'='*60}")
        print(f"w_struct={w:.2f} (w_c={w_c:.3f}, w_s={w_s:.3f})")
        print(f"{'='*60}")

        t0 = time.time()
        rho_opt, hist = run_mma_optimization(
            obj_fn, constraints, rho_init,
            nelx, nely, n_iter=n_iter, filter_radius=filter_radius_elem, move=0.2,
            beta_init=1.0, beta_max=32.0, beta_interval=25, callback=cb)
        elapsed = time.time() - t0

        m = forward_solve(rho_opt, prob, phys)
        result = {
            'w_struct': w,
            'thermal_resistance': float(m['thermal_resistance']),
            'compliance': float(m['compliance']),
            'max_von_mises': float(m['max_von_mises']),
            'pnorm_von_mises': float(m['pnorm_von_mises']),
            'volume_fraction': float(jnp.mean(rho_opt)),
            'time_s': elapsed,
            'rho': rho_opt.tolist(),
        }
        all_results.append(result)

        rth = result['thermal_resistance']
        vm = result['max_von_mises'] / 1e6
        pn = result['pnorm_von_mises'] / 1e6
        print(f"  Result: R_th={rth:.1f}, max_vm={vm:.1f} MPa, pnorm={pn:.1f} MPa, "
              f"vf={result['volume_fraction']:.4f}, time={elapsed:.0f}s")

    # Comparison table
    baseline = all_results[0]  # w=0.0
    print(f"\n{'='*70}")
    print("PARETO SWEEP SUMMARY (vs w=0.0 baseline)")
    print(f"{'='*70}")
    print(f"{'w':>6s} {'R_th':>8s} {'ΔR_th':>8s} {'max_vm':>10s} {'Δvm':>8s} "
          f"{'pnorm':>10s} {'Δpn':>8s} {'VF':>6s}")
    print("-" * 75)

    for r in all_results:
        rth = r['thermal_resistance']
        vm = r['max_von_mises'] / 1e6
        pn = r['pnorm_von_mises'] / 1e6
        drth = (rth - baseline['thermal_resistance']) / abs(baseline['thermal_resistance']) * 100
        dvm = (r['max_von_mises'] - baseline['max_von_mises']) / abs(baseline['max_von_mises']) * 100
        dpn = (r['pnorm_von_mises'] - baseline['pnorm_von_mises']) / abs(baseline['pnorm_von_mises']) * 100
        marker = " **" if abs(dvm) > 19.5 else ""
        print(f"  {r['w_struct']:.2f} {rth:8.1f} {drth:+7.1f}% {vm:8.1f} MPa {dvm:+7.1f}% "
              f"{pn:8.1f} MPa {dpn:+7.1f}% {r['volume_fraction']:.3f}{marker}")

    # Save
    output = {
        'config': {
            'nelx': nelx, 'nely': nely, 'n_iter': n_iter,
            'q_heat': q_heat, 'volfrac': volfrac,
            'filter_radius_phys': filter_radius_phys,
            'volume_bounds': True,
        },
        'normalization': {
            'R_th_0': R_th_0, 'dp_0': dp_0, 'C_0': C_0, 'pn_0': pn_0,
        },
        'pareto_points': all_results,
    }

    os.makedirs('results', exist_ok=True)
    fname = 'results/benchmark_pareto_fine_30x15.json'
    with open(fname, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved to {fname}")


if __name__ == '__main__':
    run_pareto_fine()
