"""Test the integrated heat_sink_solver.

Run from project root in WSL2:
  cd /mnt/d/JM/ResearchManager/diffHeatTO && python -m src.benchmarks.test_integrated
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp
import time

jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_solver import setup_heat_sink_problem, forward_solve, objective_2physics, objective_3physics


def main():
    print("=" * 60)
    print("Integrated Heat Sink Solver Test")
    print(f"JAX backend: {jax.default_backend()}")
    print("=" * 60)

    # Setup
    nelx, nely = 4, 2
    t0 = time.time()
    prob = setup_heat_sink_problem(nelx, nely, lx=2.0, ly=1.0)
    t1 = time.time()
    print(f"\n[1] Setup: {t1-t0:.3f}s")
    print(f"    nodes={prob['n_nodes']}, elements={prob['n_elem']}")
    print(f"    wall_nodes={prob['wall_nodes']}")
    print(f"    inlet={prob['inlet']}, outlet={prob['outlet']}")

    # Physics params
    phys = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
        'w_pressure': 0.01,
        'w_compliance': 1e-15, 'w_stress': 1e-12,
    }

    # Forward solve
    rho = 0.3 * jnp.ones(prob['n_elem'])
    t0 = time.time()
    metrics = forward_solve(rho, prob, phys)
    t1 = time.time()
    print(f"\n[2] Forward solve: {t1-t0:.3f}s")
    print(f"    T_max={metrics['T_max']:.2f} K, T_mean={metrics['T_mean']:.2f} K")
    print(f"    thermal_resistance={metrics['thermal_resistance']:.4f} K")
    print(f"    pressure_drop={metrics['pressure_drop']:.4f}")
    print(f"    compliance={metrics['compliance']:.4e}")
    print(f"    max_vm={metrics['max_von_mises']:.4e}")
    print(f"    velocity range: u=[{jnp.min(metrics['velocity_u']):.4f}, {jnp.max(metrics['velocity_u']):.4f}]")
    assert jnp.all(jnp.isfinite(metrics['temperature'])), "Temperature has NaN/Inf!"
    assert metrics['T_max'] > 300.0, "Temperature should be above inlet!"
    print("    PASS")

    # 2-physics objective
    t0 = time.time()
    obj_2p = objective_2physics(rho, prob, phys)
    t1 = time.time()
    print(f"\n[3] 2-physics objective: {obj_2p:.6f}, time={t1-t0:.3f}s")

    # 2-physics gradient
    t0 = time.time()
    grad_2p = jax.grad(objective_2physics)(rho, prob, phys)
    t1 = time.time()
    print(f"\n[4] 2-physics gradient: norm={jnp.linalg.norm(grad_2p):.6f}, time={t1-t0:.3f}s")
    print(f"    finite={jnp.all(jnp.isfinite(grad_2p))}")
    print(f"    grad range=[{jnp.min(grad_2p):.6f}, {jnp.max(grad_2p):.6f}]")
    assert jnp.all(jnp.isfinite(grad_2p)), "2-physics gradient has NaN/Inf!"
    print("    PASS")

    # 3-physics objective
    t0 = time.time()
    obj_3p = objective_3physics(rho, prob, phys)
    t1 = time.time()
    print(f"\n[5] 3-physics objective: {obj_3p:.6f}, time={t1-t0:.3f}s")

    # 3-physics gradient
    t0 = time.time()
    grad_3p = jax.grad(objective_3physics)(rho, prob, phys)
    t1 = time.time()
    print(f"\n[6] 3-physics gradient: norm={jnp.linalg.norm(grad_3p):.6f}, time={t1-t0:.3f}s")
    print(f"    finite={jnp.all(jnp.isfinite(grad_3p))}")
    print(f"    grad range=[{jnp.min(grad_3p):.6f}, {jnp.max(grad_3p):.6f}]")
    assert jnp.all(jnp.isfinite(grad_3p)), "3-physics gradient has NaN/Inf!"
    print("    PASS")

    # JIT performance test
    print(f"\n[7] JIT compilation test...")
    obj_jit = jax.jit(objective_3physics, static_argnums=())
    t0 = time.time()
    _ = obj_jit(rho, prob, phys).block_until_ready()
    t1 = time.time()
    print(f"    First call (compile): {t1-t0:.3f}s")
    t0 = time.time()
    _ = obj_jit(rho, prob, phys).block_until_ready()
    t1 = time.time()
    print(f"    Second call (cached): {t1-t0:.3f}s")

    grad_jit = jax.jit(jax.grad(objective_3physics))
    t0 = time.time()
    _ = grad_jit(rho, prob, phys).block_until_ready()
    t1 = time.time()
    print(f"    Grad first call (compile): {t1-t0:.3f}s")
    t0 = time.time()
    _ = grad_jit(rho, prob, phys).block_until_ready()
    t1 = time.time()
    print(f"    Grad second call (cached): {t1-t0:.3f}s")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED!")
    print("=" * 60)


if __name__ == '__main__':
    main()
