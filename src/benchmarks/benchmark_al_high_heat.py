"""High heat flux safety benchmark with Augmented Lagrangian.

At q_heat=20000 W/m^2, the 2p design exceeds aluminum yield stress.
The AL approach enforces sigma_vm <= sigma_yield as a hard constraint.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.benchmark_al_high_heat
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


def run_high_heat_benchmark():
    nelx, nely = 30, 15
    n_iter_2p = 150
    n_outer_al = 40
    n_inner_al = 5
    volfrac = 0.4
    q_heat = 20000.0
    sigma_yield = 276e6
    lx, ly = 2.0, 1.0
    filter_radius_phys = 0.1

    he = lx / nelx
    filter_radius_elem = filter_radius_phys / he

    print("=" * 70)
    print("HIGH HEAT FLUX AL Safety Benchmark")
    print(f"q_heat = {q_heat:.0f} W/m^2 (HIGH - causes stress > yield in 2p)")
    print(f"sigma_yield = {sigma_yield/1e6:.0f} MPa (Al 6061-T6)")
    print(f"Mesh: {nelx}x{nely}, VF={volfrac}")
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
    print(f"Initial: R_th_0={R_th_0:.1f}, max_vm={float(jnp.max(m0['von_mises']))/1e6:.1f} MPa")

    # ---- 2-Physics ----
    print("\n" + "=" * 60)
    print("2-Physics (thermal-fluidic only)")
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
        if it % 50 == 0 or it == n_iter_2p - 1:
            print(f"  iter {it:3d}: obj={obj_val:.4f}, vf={record['volume_fraction']:.4f}")

    t0 = time.time()
    rho_2p, hist_2p = run_mma_optimization(
        obj_2p, [(vol_upper, 'vu'), (vol_lower, 'vl')], rho_init,
        nelx, nely, n_iter=n_iter_2p, filter_radius=filter_radius_elem, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=25, callback=cb)
    t_2p = time.time() - t0

    m2 = forward_solve(rho_2p, prob, phys)
    vm_2p = float(jnp.max(m2['von_mises']))
    rth_2p = float(m2['thermal_resistance'])
    safe_2p = "SAFE" if vm_2p <= sigma_yield else "UNSAFE"
    print(f"\n2p: R_th={rth_2p:.1f}, max_vm={vm_2p/1e6:.1f} MPa -> {safe_2p}, time={t_2p:.0f}s")

    # ---- 3-Physics AL ----
    print("\n" + "=" * 60)
    print("3-Physics AL (hard stress constraint)")
    print("=" * 60)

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
        n_outer=n_outer_al, n_inner=n_inner_al,
        mu_init=10.0, mu_max=10000.0, alpha_mu=1.1,
        filter_radius=filter_radius_elem, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=25,
    )
    t_al = time.time() - t0

    m3 = forward_solve(rho_al, prob, phys)
    vm_al = float(jnp.max(m3['von_mises']))
    rth_al = float(m3['thermal_resistance'])
    safe_al = "SAFE" if vm_al <= sigma_yield else "UNSAFE"
    print(f"\n3p-AL: R_th={rth_al:.1f}, max_vm={vm_al/1e6:.1f} MPa -> {safe_al}, time={t_al:.0f}s")

    # ---- Comparison ----
    print("\n" + "=" * 70)
    print("COMPARISON at q_heat=20000 W/m^2")
    print("=" * 70)
    print(f"  2p:    R_th={rth_2p:.1f} K, max_vm={vm_2p/1e6:.1f} MPa -> {safe_2p}")
    print(f"  3p-AL: R_th={rth_al:.1f} K, max_vm={vm_al/1e6:.1f} MPa -> {safe_al}")
    if safe_2p == "UNSAFE" and safe_al == "SAFE":
        print(f"\n  ** 3p-AL achieves structural safety! **")
        print(f"  Thermal cost: {(rth_al-rth_2p)/abs(rth_2p)*100:+.1f}% R_th increase")
        print(f"  Stress reduction: {(vm_2p-vm_al)/vm_2p*100:.1f}%")

    # Save
    results = {
        'config': {
            'nelx': nelx, 'nely': nely, 'q_heat': q_heat,
            'sigma_yield_MPa': sigma_yield / 1e6, 'volfrac': volfrac,
        },
        'case_2p': {
            'thermal_resistance': rth_2p,
            'max_von_mises': vm_2p,
            'max_von_mises_MPa': vm_2p / 1e6,
            'compliance': float(m2['compliance']),
            'volume_fraction': float(jnp.mean(rho_2p)),
            'safety': safe_2p,
            'time_s': t_2p,
            'rho': rho_2p.tolist(),
            'history': hist_2p,
        },
        'case_3p_al': {
            'thermal_resistance': rth_al,
            'max_von_mises': vm_al,
            'max_von_mises_MPa': vm_al / 1e6,
            'compliance': float(m3['compliance']),
            'volume_fraction': float(jnp.mean(rho_al)),
            'safety': safe_al,
            'time_s': t_al,
            'rho': rho_al.tolist(),
            'al_history': hist_al,
        },
    }

    os.makedirs('results', exist_ok=True)
    fname = 'results/benchmark_al_high_heat_30x15.json'
    with open(fname, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved to {fname}")

    return results


if __name__ == '__main__':
    run_high_heat_benchmark()
