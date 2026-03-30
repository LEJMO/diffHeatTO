"""Test GPU solver against CPU (scipy) solver for correctness.

Compares forward solve results and gradient values between
sparse_solve (scipy-based) and gpu_solve (JAX-native iterative).

Run from project root: python -m src.benchmarks.test_gpu_solver
"""
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_solver import setup_heat_sink_problem, forward_solve
from src.solvers.heat_sink_solver import objective_3physics
import src.solvers.sparse_solve as sparse_solve_mod
import src.solvers.gpu_solve as gpu_solve


def run_forward(rho, prob, phys_params, use_gpu=False):
    """Run forward solve with either CPU or GPU solver backend."""
    import src.solvers.heat_sink_solver as solver_module

    if use_gpu:
        # Monkey-patch to use GPU solver
        orig_scalar = solver_module.sparse_solve.solve_scalar
        orig_elast = solver_module.sparse_solve.solve_elast
        solver_module.sparse_solve.solve_scalar = gpu_solve.solve_scalar
        solver_module.sparse_solve.solve_elast = gpu_solve.solve_elast
        try:
            result = forward_solve(rho, prob, phys_params)
        finally:
            solver_module.sparse_solve.solve_scalar = orig_scalar
            solver_module.sparse_solve.solve_elast = orig_elast
    else:
        result = forward_solve(rho, prob, phys_params)

    return result


def run_gradient(rho, prob, phys_params, use_gpu=False):
    """Compute gradient of 3-physics objective."""
    import src.solvers.heat_sink_solver as solver_module

    if use_gpu:
        orig_scalar = solver_module.sparse_solve.solve_scalar
        orig_elast = solver_module.sparse_solve.solve_elast
        solver_module.sparse_solve.solve_scalar = gpu_solve.solve_scalar
        solver_module.sparse_solve.solve_elast = gpu_solve.solve_elast
        try:
            grad_fn = jax.grad(objective_3physics)
            g = grad_fn(rho, prob, phys_params)
        finally:
            solver_module.sparse_solve.solve_scalar = orig_scalar
            solver_module.sparse_solve.solve_elast = orig_elast
    else:
        grad_fn = jax.grad(objective_3physics)
        g = grad_fn(rho, prob, phys_params)

    return g


def main():
    # ---- Setup ----
    nelx, nely = 40, 20
    print(f"Setting up {nelx}x{nely} heat sink problem...")
    prob = setup_heat_sink_problem(nelx, nely, lx=2.0, ly=1.0)

    phys_params = {
        'mu': 1.0,
        'alpha_max': 2.5e4,
        'q_brink': 0.1,
        'k_fluid': 0.6,
        'k_solid': 200.0,
        'p_simp': 3.0,
        'rho_f': 1000.0,
        'cp': 4182.0,
        'E0': 200e9,
        'nu': 0.3,
        'alpha_th': 12e-6,
        'T_ref': 300.0,
        'E_min': 1e-3,
        'u_in': 1.0,
        'T_in': 300.0,
        'q_heat': 5000.0,
        'w_pressure': 0.01,
        'w_compliance': 1e-15,
        'w_stress': 1e-12,
        'q_stress': 0.5,
        'p_stress_norm': 8.0,
    }

    # Initial density: mix of fluid and solid
    n_elem = nelx * nely
    rho = 0.4 * jnp.ones(n_elem)

    # ---- Forward solve comparison ----
    print("\n=== Forward Solve Comparison ===")

    print("Running CPU (scipy) forward solve...")
    t0 = time.perf_counter()
    metrics_cpu = run_forward(rho, prob, phys_params, use_gpu=False)
    t_cpu = time.perf_counter() - t0
    print(f"  CPU time: {t_cpu:.3f} s")

    print("Running GPU (JAX iterative) forward solve...")
    t0 = time.perf_counter()
    metrics_gpu = run_forward(rho, prob, phys_params, use_gpu=True)
    t_gpu = time.perf_counter() - t0
    print(f"  GPU time: {t_gpu:.3f} s")

    # Compare scalar metrics
    print("\n--- Scalar Metrics ---")
    scalar_keys = ['thermal_resistance', 'compliance', 'pnorm_von_mises',
                   'pressure_drop', 'T_max', 'T_mean', 'max_von_mises',
                   'mean_von_mises']
    all_pass = True
    for key in scalar_keys:
        cpu_val = float(metrics_cpu[key])
        gpu_val = float(metrics_gpu[key])
        abs_diff = abs(gpu_val - cpu_val)
        rel_err = abs_diff / (abs(cpu_val) + 1e-30)
        status = "PASS" if rel_err < 1e-4 else "FAIL"
        if status == "FAIL":
            all_pass = False
        print(f"  {key:25s}: CPU={cpu_val:14.6e}, GPU={gpu_val:14.6e}, "
              f"rel_err={rel_err:.2e} [{status}]")

    # Compare field solutions
    print("\n--- Field Solutions (max abs diff / max rel err) ---")
    field_keys = ['velocity_u', 'velocity_v', 'temperature', 'displacement']
    for key in field_keys:
        cpu_field = jnp.asarray(metrics_cpu[key])
        gpu_field = jnp.asarray(metrics_gpu[key])
        max_abs = float(jnp.max(jnp.abs(gpu_field - cpu_field)))
        scale = float(jnp.max(jnp.abs(cpu_field))) + 1e-30
        max_rel = max_abs / scale
        status = "PASS" if max_rel < 1e-4 else "FAIL"
        if status == "FAIL":
            all_pass = False
        print(f"  {key:25s}: max_abs_diff={max_abs:.2e}, "
              f"max_rel_err={max_rel:.2e} [{status}]")

    # ---- Gradient comparison ----
    print("\n=== Gradient Comparison ===")

    print("Computing CPU gradient...")
    t0 = time.perf_counter()
    grad_cpu = run_gradient(rho, prob, phys_params, use_gpu=False)
    t_grad_cpu = time.perf_counter() - t0
    print(f"  CPU grad time: {t_grad_cpu:.3f} s")

    print("Computing GPU gradient...")
    t0 = time.perf_counter()
    grad_gpu = run_gradient(rho, prob, phys_params, use_gpu=True)
    t_grad_gpu = time.perf_counter() - t0
    print(f"  GPU grad time: {t_grad_gpu:.3f} s")

    grad_abs_diff = float(jnp.max(jnp.abs(grad_gpu - grad_cpu)))
    grad_scale = float(jnp.max(jnp.abs(grad_cpu))) + 1e-30
    grad_rel_err = grad_abs_diff / grad_scale
    grad_cos = float(jnp.dot(grad_cpu, grad_gpu) / (
        jnp.linalg.norm(grad_cpu) * jnp.linalg.norm(grad_gpu) + 1e-30))
    status = "PASS" if grad_rel_err < 1e-3 else "FAIL"
    if status == "FAIL":
        all_pass = False

    print(f"\n  Gradient max abs diff:  {grad_abs_diff:.2e}")
    print(f"  Gradient max rel err:   {grad_rel_err:.2e}")
    print(f"  Gradient cosine sim:    {grad_cos:.8f}")
    print(f"  Gradient check:         [{status}]")

    # ---- Summary ----
    print("\n" + "=" * 50)
    print(f"OVERALL: {'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}")
    print(f"Speedup (forward): {t_cpu / t_gpu:.2f}x" if t_gpu > 0 else "N/A")
    print(f"Speedup (gradient): {t_grad_cpu / t_grad_gpu:.2f}x" if t_grad_gpu > 0 else "N/A")
    print("=" * 50)

    return all_pass


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
