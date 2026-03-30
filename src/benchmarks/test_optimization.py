"""Test the full optimization loop on a small mesh.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.test_optimization
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp
import time

jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_solver import setup_heat_sink_problem, objective_2physics, objective_3physics
from src.optimization.optimizer import run_topology_optimization


def main():
    print("=" * 60)
    print("Optimization Loop Test")
    print(f"JAX backend: {jax.default_backend()}")
    print("=" * 60)

    nelx, nely = 20, 10
    print(f"\nMesh: {nelx}x{nely} = {nelx*nely} elements")

    t0 = time.time()
    prob = setup_heat_sink_problem(nelx, nely, lx=2.0, ly=1.0)
    print(f"Setup: {time.time()-t0:.1f}s")

    phys = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
        'w_pressure': 0.01, 'w_compliance': 1e-15, 'w_stress': 1e-12,
    }

    n_iters = 20

    # --- Test OC method (fixed for mixed-sign gradients) ---
    print(f"\n--- 2-physics TO (OC, {n_iters} iters) ---")
    rho_init = 0.4 * jnp.ones(nelx * nely)

    def obj_2p(rho_phys):
        return objective_2physics(rho_phys, prob, phys)

    def print_cb(it, rho, obj, grad):
        vf = jnp.mean(rho)
        print(f"  iter {it:3d}: obj={float(obj):10.4f}, vf={float(vf):.4f}")

    t0 = time.time()
    rho_oc, hist_oc = run_topology_optimization(
        obj_2p, rho_init, nelx, nely,
        volfrac=0.4, n_iter=n_iters, filter_radius=1.5,
        move=0.2, method='oc', callback=print_cb
    )
    t_oc = time.time() - t0
    oc_ok = not any(h['objective'] != h['objective'] for h in hist_oc)  # NaN check
    print(f"  Time: {t_oc:.1f}s, NaN-free: {oc_ok}")

    # --- Test projected gradient method ---
    print(f"\n--- 2-physics TO (PGD, {n_iters} iters) ---")
    t0 = time.time()
    rho_pgd, hist_pgd = run_topology_optimization(
        obj_2p, rho_init, nelx, nely,
        volfrac=0.4, n_iter=n_iters, filter_radius=1.5,
        move=0.1, step=0.05, method='pgd', callback=print_cb
    )
    t_pgd = time.time() - t0
    pgd_ok = not any(h['objective'] != h['objective'] for h in hist_pgd)
    print(f"  Time: {t_pgd:.1f}s, NaN-free: {pgd_ok}")

    # --- Test 3-physics PGD ---
    print(f"\n--- 3-physics TO (PGD, {n_iters} iters) ---")
    def obj_3p(rho_phys):
        return objective_3physics(rho_phys, prob, phys)

    t0 = time.time()
    rho_3p, hist_3p = run_topology_optimization(
        obj_3p, rho_init, nelx, nely,
        volfrac=0.4, n_iter=n_iters, filter_radius=1.5,
        move=0.1, step=0.05, method='pgd', callback=print_cb
    )
    t_3p = time.time() - t0
    ok_3p = not any(h['objective'] != h['objective'] for h in hist_3p)
    print(f"  Time: {t_3p:.1f}s, NaN-free: {ok_3p}")

    print("\n" + "=" * 60)
    if pgd_ok and ok_3p:
        print("OPTIMIZATION TEST PASSED!")
    else:
        print("OPTIMIZATION TEST FAILED - NaN detected")
    print("=" * 60)


if __name__ == '__main__':
    main()
