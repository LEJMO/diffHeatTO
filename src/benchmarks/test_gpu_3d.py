"""Test GPU 3D solver against CPU (scipy) solver for correctness.

Compares forward solve results between CPU (stokes_coupled + sparse_solve)
and GPU (gpu_stokes + gpu_solve) on the 16x16x8 Q2-Q1 mesh.

Run in WSL2:
    wsl -d Ubuntu-24.04 -- bash -c "source ~/jax_gpu/bin/activate && \
        cd /mnt/d/JM/ResearchManager/diffHeatTO && \
        python3 src/benchmarks/test_gpu_3d.py"
"""
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_3d import (
    setup_heat_sink_3d_q2q1,
    forward_solve_3physics_3d_q2q1,
)
import src.solvers.sparse_solve as sparse_solve_mod
import src.solvers.stokes_coupled as stokes_coupled_mod
import src.solvers.gpu_solve as gpu_solve
import src.solvers.gpu_stokes as gpu_stokes


def run_forward_3d(rho, prob, phys_params, use_gpu=False):
    """Run 3D Q2-Q1 forward solve with either CPU or GPU backend."""
    import src.solvers.heat_sink_3d as solver_module

    if use_gpu:
        # Monkey-patch sparse_solve for thermal/structural
        orig_scalar = solver_module.sparse_solve.solve_scalar
        orig_elast = solver_module.sparse_solve.solve_elast
        solver_module.sparse_solve.solve_scalar = gpu_solve.solve_scalar
        solver_module.sparse_solve.solve_elast = gpu_solve.solve_elast

        # Monkey-patch stokes_coupled for fluid
        orig_stokes = solver_module.stokes_coupled.solve_stokes_coupled
        solver_module.stokes_coupled.solve_stokes_coupled = \
            gpu_stokes.solve_stokes_coupled_gpu

        try:
            result = forward_solve_3physics_3d_q2q1(rho, prob, phys_params)
        finally:
            solver_module.sparse_solve.solve_scalar = orig_scalar
            solver_module.sparse_solve.solve_elast = orig_elast
            solver_module.stokes_coupled.solve_stokes_coupled = orig_stokes
    else:
        result = forward_solve_3physics_3d_q2q1(rho, prob, phys_params)

    return result


def main():
    mesh = (16, 16, 8)
    nelx, nely, nelz = mesh
    tag = f"{nelx}x{nely}x{nelz}"
    n_elem = nelx * nely * nelz

    print(f"{'='*60}")
    print(f"GPU 3D Q2-Q1 CORRECTNESS TEST: {tag} ({n_elem} elements)")
    print(f"{'='*60}")

    # Check JAX backend
    print(f"\nJAX backend: {jax.default_backend()}")
    if jax.default_backend() == 'gpu':
        for d in jax.devices('gpu'):
            print(f"  GPU device: {d}")
    else:
        print("  WARNING: Running on CPU (no GPU detected)")

    # Setup
    print(f"\nSetting up {tag} Q2-Q1 problem...")
    t0 = time.perf_counter()
    prob = setup_heat_sink_3d_q2q1(nelx, nely, nelz)
    t_setup = time.perf_counter() - t0
    print(f"  Setup time: {t_setup:.2f} s")
    print(f"  Velocity nodes: {prob['n_vel_nodes']:,}")
    print(f"  Pressure nodes: {prob['n_pres_nodes']:,}")
    print(f"  Velocity DOFs:  {3*prob['n_vel_nodes']:,}")

    phys_params = {
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'T_in': 300.0, 'q_heat': 5000.0,
        'E0': 200e9, 'E_min': 1e-3, 'nu': 0.3,
        'alpha_th': 12e-6, 'T_ref': 300.0,
        'mu': 1e-3, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'rho_f': 1000.0, 'cp': 4182.0,
        'w_pressure': 0.01, 'w_compliance': 1e-15,
        'w_stress': 1e-12, 'q_stress': 0.5, 'p_stress_norm': 8.0,
    }

    # Load existing density or use uniform
    density_file = os.path.join('results', f'rho_3d_2p_q2q1_{tag}.npy')
    if os.path.exists(density_file):
        rho = jnp.array(np.load(density_file))
        print(f"\n  Loaded density from {density_file}")
    else:
        rho = 0.4 * jnp.ones(n_elem)
        print(f"\n  Using uniform density rho=0.4")

    # ---- CPU forward solve ----
    print("\n--- CPU (scipy) forward solve ---")
    t0 = time.perf_counter()
    metrics_cpu = run_forward_3d(rho, prob, phys_params, use_gpu=False)
    t_cpu = time.perf_counter() - t0
    print(f"  CPU time: {t_cpu:.2f} s")

    # ---- GPU forward solve ----
    print("\n--- GPU (JAX iterative) forward solve ---")
    # Warmup (JIT compilation)
    print("  Warmup (JIT compile)...")
    t0 = time.perf_counter()
    metrics_gpu = run_forward_3d(rho, prob, phys_params, use_gpu=True)
    t_warmup = time.perf_counter() - t0
    print(f"  Warmup time: {t_warmup:.2f} s")

    # Timed run
    print("  Timed run...")
    t0 = time.perf_counter()
    metrics_gpu = run_forward_3d(rho, prob, phys_params, use_gpu=True)
    t_gpu = time.perf_counter() - t0
    print(f"  GPU time: {t_gpu:.2f} s")

    # ---- Compare scalar metrics ----
    print(f"\n{'='*60}")
    print("SCALAR METRICS COMPARISON")
    print(f"{'='*60}")

    scalar_keys = ['thermal_resistance', 'compliance', 'pnorm_von_mises',
                   'pressure_drop', 'T_max', 'T_mean', 'max_von_mises']
    all_pass = True
    for key in scalar_keys:
        cpu_val = float(metrics_cpu[key])
        gpu_val = float(metrics_gpu[key])
        abs_diff = abs(gpu_val - cpu_val)
        rel_err = abs_diff / (abs(cpu_val) + 1e-30)
        status = "PASS" if rel_err < 1e-3 else "FAIL"
        if status == "FAIL":
            all_pass = False
        print(f"  {key:25s}: CPU={cpu_val:14.6e}, GPU={gpu_val:14.6e}, "
              f"rel_err={rel_err:.2e} [{status}]")

    # ---- Compare field solutions ----
    print(f"\n--- Field Solutions (max rel err) ---")
    field_keys = ['temperature', 'displacement']
    for key in field_keys:
        cpu_field = jnp.asarray(metrics_cpu[key])
        gpu_field = jnp.asarray(metrics_gpu[key])
        max_abs = float(jnp.max(jnp.abs(gpu_field - cpu_field)))
        scale = float(jnp.max(jnp.abs(cpu_field))) + 1e-30
        max_rel = max_abs / scale
        status = "PASS" if max_rel < 1e-3 else "FAIL"
        if status == "FAIL":
            all_pass = False
        print(f"  {key:25s}: max_abs_diff={max_abs:.2e}, "
              f"max_rel_err={max_rel:.2e} [{status}]")

    # ---- Summary ----
    print(f"\n{'='*60}")
    print(f"OVERALL: {'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}")
    if t_gpu > 0:
        print(f"Speedup (forward): {t_cpu / t_gpu:.2f}x")
    print(f"{'='*60}")

    return all_pass


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
