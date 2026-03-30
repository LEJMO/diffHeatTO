"""Quick test of MMA-like optimizer convergence.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.test_mma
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
    print("MMA-like Optimizer Convergence Test")
    print(f"JAX backend: {jax.default_backend()}")

    nelx, nely = 20, 10
    prob = setup_heat_sink_problem(nelx, nely, lx=2.0, ly=1.0)

    phys = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
        'w_pressure': 0.01,
        'w_compliance': 1e-4, 'w_stress': 1e-4,
    }

    rho_init = 0.4 * jnp.ones(nelx * nely)

    def cb(it, rho, obj, grad):
        vf = jnp.mean(rho)
        gn = jnp.linalg.norm(grad)
        print(f"  iter {it:3d}: obj={float(obj):10.4f}, vf={float(vf):.4f}, |grad|={float(gn):.2f}")

    # 3-physics with MMA
    print(f"\n--- 3-physics TO (MMA, 40 iters, 20x10) ---")
    def obj_3p(rho_phys):
        return objective_3physics(rho_phys, prob, phys)

    t0 = time.time()
    rho_opt, history = run_topology_optimization(
        obj_3p, rho_init, nelx, nely,
        volfrac=0.4, n_iter=40, filter_radius=1.5,
        move=0.15, method='mma', callback=cb
    )
    total_t = time.time() - t0

    print(f"\nTotal: {total_t:.1f}s ({total_t/len(history):.2f}s/iter)")
    print(f"Final obj: {history[-1]['objective']:.4f}")
    print(f"Final vf: {history[-1]['volume_fraction']:.4f}")
    print(f"Final change: {history[-1]['change']:.6f}")

    # Check design stats
    print(f"\nDesign stats:")
    print(f"  min(rho)={float(jnp.min(rho_opt)):.4f}")
    print(f"  max(rho)={float(jnp.max(rho_opt)):.4f}")
    print(f"  mean(rho)={float(jnp.mean(rho_opt)):.4f}")
    print(f"  solid (>0.8): {int(jnp.sum(rho_opt > 0.8))} elements")
    print(f"  fluid (<0.2): {int(jnp.sum(rho_opt < 0.2))} elements")
    print(f"  gray (0.2-0.8): {int(jnp.sum((rho_opt >= 0.2) & (rho_opt <= 0.8)))} elements")


if __name__ == '__main__':
    main()
