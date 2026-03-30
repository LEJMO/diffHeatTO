"""Test scaling of integrated solver on larger meshes.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.test_scaling
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp
import time

jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_solver import setup_heat_sink_problem, forward_solve, objective_3physics


def test_mesh(nelx, nely):
    print(f"\n--- Mesh {nelx}x{nely} ({nelx*nely} elements, {(nelx+1)*(nely+1)} nodes) ---")

    t0 = time.time()
    prob = setup_heat_sink_problem(nelx, nely, lx=2.0, ly=1.0)
    t_setup = time.time() - t0
    print(f"  Setup: {t_setup:.2f}s")

    phys = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
        'w_pressure': 0.01, 'w_compliance': 1e-15, 'w_stress': 1e-12,
    }

    rho = 0.3 * jnp.ones(prob['n_elem'])

    # JIT compile
    grad_fn = jax.jit(jax.grad(objective_3physics))
    t0 = time.time()
    g = grad_fn(rho, prob, phys).block_until_ready()
    t_compile = time.time() - t0
    print(f"  JIT compile (grad): {t_compile:.2f}s")

    # Cached runs
    times = []
    for i in range(3):
        t0 = time.time()
        g = grad_fn(rho, prob, phys).block_until_ready()
        dt = time.time() - t0
        times.append(dt)

    avg_t = sum(times) / len(times)
    print(f"  Cached grad (3 runs): avg={avg_t:.4f}s, min={min(times):.4f}s")
    print(f"  Grad finite: {jnp.all(jnp.isfinite(g))}, norm={jnp.linalg.norm(g):.4f}")

    # Forward solve metrics
    obj_fn = jax.jit(forward_solve)
    metrics = obj_fn(rho, prob, phys)
    print(f"  T_max={float(metrics['T_max']):.2f}K, compliance={float(metrics['compliance']):.4e}")

    return avg_t


def main():
    print("=" * 60)
    print("Scaling Test - Integrated Heat Sink Solver")
    print(f"JAX backend: {jax.default_backend()}")
    print("=" * 60)

    sizes = [(10, 5), (20, 10), (40, 20), (60, 30)]
    results = []

    for nelx, nely in sizes:
        try:
            avg_t = test_mesh(nelx, nely)
            results.append((nelx, nely, avg_t))
        except Exception as e:
            print(f"  FAILED: {e}")
            results.append((nelx, nely, None))

    print("\n" + "=" * 60)
    print("Summary:")
    print(f"{'Mesh':>10} {'Elems':>8} {'Nodes':>8} {'Grad Time':>12}")
    for nelx, nely, t in results:
        n_e = nelx * nely
        n_n = (nelx+1)*(nely+1)
        t_str = f"{t:.4f}s" if t else "FAILED"
        print(f"  {nelx}x{nely:>3} {n_e:>8} {n_n:>8} {t_str:>12}")
    print("=" * 60)


if __name__ == '__main__':
    main()
