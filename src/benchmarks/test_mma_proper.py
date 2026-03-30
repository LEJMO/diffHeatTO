"""Test proper MMA optimizer with mmapy.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.test_mma_proper
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp
import time

jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_solver import (
    setup_heat_sink_problem, forward_solve,
    objective_2physics, objective_3physics
)
from src.optimization.mma_optimizer import run_mma_optimization


def main():
    print("Proper MMA Optimizer Test (mmapy)")
    print(f"JAX backend: {jax.default_backend()}")

    nelx, nely = 20, 10
    volfrac = 0.4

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

    # Objective: thermal resistance (2-physics for now)
    def obj_thermal(rho_phys):
        metrics = forward_solve(rho_phys, prob, phys)
        return metrics['thermal_resistance']

    # Volume constraint: V/V_target - 1 <= 0
    def vol_constraint(rho_phys):
        return jnp.mean(rho_phys) / volfrac - 1.0

    constraint_fns = [
        (vol_constraint, 'volume'),
    ]

    def cb(it, rho_phys, obj_val, record):
        if it % 5 == 0 or it < 5:
            cons = record.get('constraints', {})
            print(f"  iter {it:3d}: obj={obj_val:10.4f}, "
                  f"vf={record['volume_fraction']:.4f}, "
                  f"vol_c={cons.get('volume', 0):.4f}, "
                  f"change={record['change']:.6f}")

    print(f"\n--- Thermal resistance min (MMA, 50 iters, 20x10) ---")
    t0 = time.time()
    rho_opt, history = run_mma_optimization(
        obj_thermal, constraint_fns, volfrac * jnp.ones(nelx * nely),
        nelx, nely, n_iter=50, filter_radius=1.5, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=20,
        callback=cb
    )
    total_t = time.time() - t0

    print(f"\nTotal: {total_t:.1f}s ({total_t/len(history):.2f}s/iter)")
    print(f"Final obj: {history[-1]['objective']:.4f}")
    print(f"Final vf: {history[-1]['volume_fraction']:.4f}")

    # Evaluate final design
    metrics = forward_solve(rho_opt, prob, phys)
    print(f"\nFinal design metrics:")
    print(f"  T_max={float(metrics['T_max']):.2f} K")
    print(f"  thermal_resistance={float(metrics['thermal_resistance']):.4f} K")
    print(f"  compliance={float(metrics['compliance']):.4e}")
    print(f"  max_vm={float(metrics['max_von_mises']):.4e}")

    print(f"\nDesign stats:")
    print(f"  solid (>0.8): {int(jnp.sum(rho_opt > 0.8))}")
    print(f"  fluid (<0.2): {int(jnp.sum(rho_opt < 0.2))}")
    print(f"  gray:         {int(jnp.sum((rho_opt >= 0.2) & (rho_opt <= 0.8)))}")


if __name__ == '__main__':
    main()
