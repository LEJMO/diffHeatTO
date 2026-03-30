"""Benchmark GPU vs CPU 3D Q2-Q1 Stokes solver at various mesh sizes.

Run in WSL2:
    wsl -d Ubuntu-24.04 -- bash -c "source ~/jax_gpu/bin/activate && \
        cd /mnt/d/JM/ResearchManager/diffHeatTO && \
        python3 src/benchmarks/benchmark_gpu_3d.py"
"""
import sys
import os
import time
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.stdout.reconfigure(line_buffering=True)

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
        orig_scalar = solver_module.sparse_solve.solve_scalar
        orig_elast = solver_module.sparse_solve.solve_elast
        orig_stokes = solver_module.stokes_coupled.solve_stokes_coupled
        solver_module.sparse_solve.solve_scalar = gpu_solve.solve_scalar
        solver_module.sparse_solve.solve_elast = gpu_solve.solve_elast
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


def benchmark_mesh(nelx, nely, nelz, phys_params, run_cpu=True, n_runs=2):
    """Benchmark a single mesh size."""
    tag = f"{nelx}x{nely}x{nelz}"
    n_elem = nelx * nely * nelz

    print(f"\n{'='*60}")
    print(f"MESH: {tag} ({n_elem:,} elements)")
    print(f"{'='*60}")

    print("  Setting up...")
    t0 = time.perf_counter()
    prob = setup_heat_sink_3d_q2q1(nelx, nely, nelz)
    t_setup = time.perf_counter() - t0
    n_vel = prob['n_vel_nodes']
    n_pres = prob['n_pres_nodes']
    print(f"  Setup: {t_setup:.1f}s | vel_nodes={n_vel:,} | pres_nodes={n_pres:,} | vel_DOFs={3*n_vel:,}")

    # Density: uniform 0.4
    rho = 0.4 * jnp.ones(n_elem)

    # Try loading existing density
    density_file = os.path.join('results', f'rho_3d_2p_q2q1_{tag}.npy')
    if os.path.exists(density_file):
        rho = jnp.array(np.load(density_file))
        print(f"  Loaded density from {density_file}")

    results = {
        'mesh': tag,
        'n_elem': n_elem,
        'n_vel_nodes': n_vel,
        'n_pres_nodes': n_pres,
        'vel_dofs': 3 * n_vel,
        'setup_time': t_setup,
    }

    # CPU
    if run_cpu:
        print(f"\n  CPU (scipy):")
        times_cpu = []
        for i in range(n_runs):
            t0 = time.perf_counter()
            m_cpu = run_forward_3d(rho, prob, phys_params, use_gpu=False)
            t = time.perf_counter() - t0
            times_cpu.append(t)
            print(f"    Run {i+1}: {t:.2f}s | R_th={float(m_cpu['thermal_resistance']):.4f}")
        results['cpu_times'] = times_cpu
        results['cpu_best'] = min(times_cpu)
        results['cpu_R_th'] = float(m_cpu['thermal_resistance'])

    # GPU warmup
    print(f"\n  GPU (JAX) warmup...")
    t0 = time.perf_counter()
    m_gpu = run_forward_3d(rho, prob, phys_params, use_gpu=True)
    t_warmup = time.perf_counter() - t0
    print(f"    Warmup: {t_warmup:.2f}s")
    results['gpu_warmup'] = t_warmup

    # GPU timed
    print(f"  GPU (JAX) timed runs:")
    times_gpu = []
    for i in range(n_runs):
        t0 = time.perf_counter()
        m_gpu = run_forward_3d(rho, prob, phys_params, use_gpu=True)
        t = time.perf_counter() - t0
        times_gpu.append(t)
        print(f"    Run {i+1}: {t:.2f}s | R_th={float(m_gpu['thermal_resistance']):.4f}")
    results['gpu_times'] = times_gpu
    results['gpu_best'] = min(times_gpu)
    results['gpu_R_th'] = float(m_gpu['thermal_resistance'])

    if run_cpu:
        speedup = results['cpu_best'] / results['gpu_best']
        results['speedup'] = speedup
        print(f"\n  >>> Speedup: {speedup:.2f}x (CPU best: {results['cpu_best']:.2f}s, "
              f"GPU best: {results['gpu_best']:.2f}s)")
    else:
        print(f"\n  >>> GPU best: {results['gpu_best']:.2f}s")

    return results


def main():
    print(f"JAX backend: {jax.default_backend()}")
    if jax.default_backend() == 'gpu':
        for d in jax.devices('gpu'):
            print(f"  GPU: {d}")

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

    # Progressively larger meshes
    meshes = [
        (16, 16, 8),    #   2,048 elem — baseline (correctness verified)
        (20, 20, 10),   #   4,000 elem
        (30, 30, 15),   #  13,500 elem
        (40, 40, 20),   #  32,000 elem — NEW
    ]

    all_results = []

    for nelx, nely, nelz in meshes:
        n_elem = nelx * nely * nelz
        # Skip CPU for very large meshes (too slow)
        run_cpu = (n_elem <= 15000)
        try:
            res = benchmark_mesh(nelx, nely, nelz, phys_params,
                                run_cpu=run_cpu, n_runs=2)
            all_results.append(res)
        except Exception as e:
            print(f"\n  ERROR: {e}")
            import traceback
            traceback.print_exc()
            break

    # Save results
    os.makedirs('results', exist_ok=True)
    with open('results/gpu_3d_benchmark.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to results/gpu_3d_benchmark.json")

    # Summary table
    print(f"\n{'='*70}")
    print(f"{'Mesh':>12} {'Elem':>8} {'VelDOF':>10} {'CPU(s)':>8} {'GPU(s)':>8} {'Speedup':>8}")
    print(f"{'-'*70}")
    for r in all_results:
        cpu_str = f"{r['cpu_best']:.1f}" if 'cpu_best' in r else "N/A"
        speedup_str = f"{r['speedup']:.2f}x" if 'speedup' in r else "N/A"
        print(f"{r['mesh']:>12} {r['n_elem']:>8,} {r['vel_dofs']:>10,} "
              f"{cpu_str:>8} {r['gpu_best']:>8.1f} {speedup_str:>8}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
