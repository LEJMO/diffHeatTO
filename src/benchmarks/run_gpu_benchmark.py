"""GPU vs CPU performance benchmark for multi-physics topology optimization.

Architecture:
  - JAX handles: element assembly, density filtering, Heaviside projection,
    material interpolation, stress post-processing, AD gradient propagation
  - scipy.sparse handles: sparse matrix construction + direct solve (spsolve)
    These always run on CPU regardless of JAX backend.

This benchmark measures:
  1. Total iteration time (forward + gradient + design update)
  2. JAX-only operations time (assembly, filtering, projection, stress)
  3. Sparse solve time (scipy, always CPU)
  4. AD backward pass time

Usage:
  # Run single platform (used by subprocess):
  python run_gpu_benchmark.py --platform cpu --mesh 80x40 --n-iter 10 --n-warmup 2

  # Run full benchmark (orchestrator mode):
  python run_gpu_benchmark.py

The orchestrator spawns separate processes for CPU and GPU modes because
JAX platform must be set before import and cannot be changed at runtime.
"""
import sys
import os
import json
import time
import argparse
import subprocess

# Path setup (before conditional JAX import)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, '..', '..')
sys.path.insert(0, PROJECT_ROOT)


# ============================================================
# Single-platform benchmark worker
# ============================================================

def run_single_platform(platform, mesh_configs, n_iter=10, n_warmup=2, volfrac=0.4):
    """Run benchmark on a single platform (cpu or gpu).

    Must be called in a fresh process with JAX_PLATFORMS set appropriately.

    Args:
        platform: 'cpu' or 'gpu'
        mesh_configs: list of (nelx, nely) tuples
        n_iter: total iterations per mesh
        n_warmup: warmup iterations to skip
        volfrac: volume fraction

    Returns:
        dict of results keyed by mesh string
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    jax.config.update('jax_enable_x64', True)

    actual_backend = jax.default_backend()
    devices = jax.devices()
    print(f"  JAX backend: {actual_backend}", flush=True)
    print(f"  JAX devices: {devices}", flush=True)

    from src.solvers.heat_sink_solver import (
        setup_heat_sink_problem, forward_solve, objective_3physics
    )
    from src.optimization.filters import density_filter, heaviside_projection
    from src.optimization.optimizer import mma_like_update

    def _block(x):
        """Block until JAX computation completes."""
        if hasattr(x, 'block_until_ready'):
            x.block_until_ready()
        return x

    phys = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6,
        'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
        'w_pressure': 0.01, 'w_compliance': 1e-15,
        'w_stress': 1e-12,
    }

    filter_radius = 1.5
    beta = 1.0
    n_measure = n_iter - n_warmup

    results = {}

    for nelx, nely in mesh_configs:
        n_elem = nelx * nely
        mesh_key = f'{nelx}x{nely}'
        print(f"\n  --- {mesh_key} ({n_elem} elements) ---", flush=True)

        # Problem setup (timed separately, not part of iteration)
        t_setup_start = time.perf_counter()
        prob = setup_heat_sink_problem(nelx, nely)
        t_setup = time.perf_counter() - t_setup_start
        print(f"  Setup: {t_setup:.3f}s", flush=True)

        # Objective for AD
        def filtered_objective(rho_raw, _beta=beta):
            rho_filt = density_filter(rho_raw, nelx, nely, filter_radius)
            rho_phys = heaviside_projection(rho_filt, _beta)
            return objective_3physics(rho_phys, prob, phys)

        rho = volfrac * jnp.ones(n_elem)
        iter_times = []

        for i in range(n_iter):
            label = "warmup" if i < n_warmup else f"measure {i - n_warmup + 1}/{n_measure}"

            t_iter_start = time.perf_counter()

            # Forward pass
            t_fwd_start = time.perf_counter()
            rho_filt = density_filter(rho, nelx, nely, filter_radius)
            rho_phys = heaviside_projection(rho_filt, beta)
            _block(rho_phys)
            metrics = forward_solve(rho_phys, prob, phys)
            _block(metrics['thermal_resistance'])
            t_fwd = time.perf_counter() - t_fwd_start

            # Gradient (forward + backward through AD)
            t_grad_start = time.perf_counter()
            grad = jax.grad(filtered_objective)(rho)
            _block(grad)
            t_grad = time.perf_counter() - t_grad_start

            # Optimization step
            t_opt_start = time.perf_counter()
            rho_new = mma_like_update(rho, grad, volfrac, move=0.2)
            _block(rho_new)
            t_opt = time.perf_counter() - t_opt_start

            t_iter = time.perf_counter() - t_iter_start

            obj_val = float(metrics['thermal_resistance'])
            print(f"    iter {i+1:2d}/{n_iter} ({label}): "
                  f"fwd={t_fwd:.3f}s grad={t_grad:.3f}s opt={t_opt:.3f}s "
                  f"total={t_iter:.3f}s obj={obj_val:.4f}", flush=True)

            if i >= n_warmup:
                iter_times.append({
                    't_forward': t_fwd,
                    't_gradient': t_grad,
                    't_opt_step': t_opt,
                    't_iteration': t_iter,
                })

            rho = rho_new

        # Compute statistics
        t_iters = [d['t_iteration'] for d in iter_times]
        t_fwds = [d['t_forward'] for d in iter_times]
        t_grads = [d['t_gradient'] for d in iter_times]
        t_opts = [d['t_opt_step'] for d in iter_times]

        results[mesh_key] = {
            'mesh': mesh_key,
            'n_elements': n_elem,
            'n_nodes': int(prob['n_nodes']),
            'n_dof_total': int(prob['n_nodes'] * 4),  # 2 fluid + 1 thermal + 2 structural (shared nodes)
            'platform': platform,
            'actual_backend': actual_backend,
            'device': str(devices[0]),
            'setup_time_s': t_setup,
            'n_warmup': n_warmup,
            'n_measure': n_measure,
            'avg_iteration_s': float(np.mean(t_iters)),
            'std_iteration_s': float(np.std(t_iters)),
            'min_iteration_s': float(np.min(t_iters)),
            'max_iteration_s': float(np.max(t_iters)),
            'avg_forward_s': float(np.mean(t_fwds)),
            'avg_gradient_s': float(np.mean(t_grads)),
            'avg_opt_step_s': float(np.mean(t_opts)),
            'all_iteration_times': [float(t) for t in t_iters],
        }

        print(f"  Summary: avg={np.mean(t_iters):.3f}s +/- {np.std(t_iters):.3f}s "
              f"(min={np.min(t_iters):.3f}s, max={np.max(t_iters):.3f}s)", flush=True)

    return results


def worker_main():
    """Entry point when script is invoked as subprocess worker."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--platform', required=True, choices=['cpu', 'gpu'])
    parser.add_argument('--meshes', required=True, help='Comma-separated mesh specs, e.g. 80x40,160x80')
    parser.add_argument('--n-iter', type=int, default=10)
    parser.add_argument('--n-warmup', type=int, default=2)
    parser.add_argument('--output', required=True, help='Output JSON path')
    args = parser.parse_args()

    mesh_configs = []
    for m in args.meshes.split(','):
        nx, ny = m.strip().split('x')
        mesh_configs.append((int(nx), int(ny)))

    print(f"\n{'='*70}", flush=True)
    print(f"GPU Benchmark Worker: platform={args.platform}", flush=True)
    print(f"Meshes: {args.meshes}", flush=True)
    print(f"Iterations: {args.n_iter} (warmup: {args.n_warmup})", flush=True)
    print(f"{'='*70}", flush=True)

    results = run_single_platform(
        args.platform, mesh_configs,
        n_iter=args.n_iter, n_warmup=args.n_warmup
    )

    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nResults saved to {args.output}", flush=True)


# ============================================================
# Orchestrator: spawns CPU and GPU workers as subprocesses
# ============================================================

def run_worker(platform, meshes_str, n_iter, n_warmup, output_path):
    """Spawn a subprocess to run benchmark on a specific platform.

    Returns (success: bool, results: dict or None)
    """
    env = os.environ.copy()
    if platform == 'cpu':
        env['JAX_PLATFORMS'] = 'cpu'
    # For GPU: let JAX auto-detect (don't set JAX_PLATFORMS)

    cmd = [
        sys.executable, os.path.abspath(__file__),
        '--worker',
        '--platform', platform,
        '--meshes', meshes_str,
        '--n-iter', str(n_iter),
        '--n-warmup', str(n_warmup),
        '--output', output_path,
    ]

    print(f"\n{'#'*70}", flush=True)
    print(f"# Launching {platform.upper()} worker...", flush=True)
    print(f"# Command: {' '.join(cmd)}", flush=True)
    print(f"{'#'*70}\n", flush=True)

    try:
        proc = subprocess.run(
            cmd, env=env, timeout=600,
            capture_output=False  # stream output to console
        )
        if proc.returncode != 0:
            print(f"  {platform.upper()} worker failed (exit code {proc.returncode})", flush=True)
            return False, None

        with open(output_path, 'r') as f:
            results = json.load(f)
        return True, results

    except subprocess.TimeoutExpired:
        print(f"  {platform.upper()} worker timed out (600s)", flush=True)
        return False, None
    except Exception as e:
        print(f"  {platform.upper()} worker error: {e}", flush=True)
        return False, None


def orchestrator_main():
    """Main orchestrator: run CPU and GPU benchmarks, compare results."""
    os.chdir(PROJECT_ROOT)
    os.makedirs('results', exist_ok=True)

    print("=" * 70, flush=True)
    print("Multi-Physics TO: GPU vs CPU Performance Benchmark", flush=True)
    print("=" * 70, flush=True)
    print(f"Framework: JAX (assembly/filtering/AD) + scipy.sparse (linear solve)", flush=True)
    print(f"Physics: Stokes-Brinkman + Convection-Diffusion + Linear Elasticity", flush=True)
    print(f"Working directory: {os.getcwd()}", flush=True)

    # Check for GPU availability
    try:
        import jax
        gpu_available = jax.default_backend() != 'cpu'
        if not gpu_available:
            try:
                jax.devices('gpu')
                gpu_available = True
            except Exception:
                gpu_available = False
    except Exception:
        gpu_available = False

    print(f"\nGPU available: {gpu_available}", flush=True)

    # Mesh configurations: small to large
    mesh_configs = [
        (40, 20),     #   800 elements
        (80, 40),     # 3,200 elements
        (160, 80),    # 12,800 elements
        (200, 100),   # 20,000 elements
    ]
    meshes_str = ','.join(f'{nx}x{ny}' for nx, ny in mesh_configs)

    n_iter = 10
    n_warmup = 2

    # Always run CPU benchmark
    cpu_output = os.path.join('results', '_gpu_bench_cpu.json')
    cpu_ok, cpu_results = run_worker('cpu', meshes_str, n_iter, n_warmup, cpu_output)

    # Run GPU benchmark if available
    gpu_ok, gpu_results = False, None
    if gpu_available:
        gpu_output = os.path.join('results', '_gpu_bench_gpu.json')
        gpu_ok, gpu_results = run_worker('gpu', meshes_str, n_iter, n_warmup, gpu_output)
    else:
        print("\n  Skipping GPU benchmark (no CUDA backend available).", flush=True)
        print("  To enable GPU: install jax[cuda12] on a Linux system with NVIDIA GPU.", flush=True)

    # ============================================================
    # Compile results
    # ============================================================
    benchmark = {
        'metadata': {
            'benchmark': 'GPU vs CPU performance',
            'framework': 'JAX + scipy.sparse',
            'jax_version': None,
            'physics': '3-physics (Stokes + Thermal + Structural)',
            'n_iter': n_iter,
            'n_warmup': n_warmup,
            'n_measure': n_iter - n_warmup,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'gpu_available': gpu_available,
            'mesh_sizes': [f'{nx}x{ny}' for nx, ny in mesh_configs],
        },
        'cpu': cpu_results if cpu_ok else None,
        'gpu': gpu_results if gpu_ok else None,
        'comparison': {},
    }

    # Fill in JAX version
    try:
        import jax
        benchmark['metadata']['jax_version'] = jax.__version__
    except Exception:
        pass

    # Generate comparison table
    if cpu_ok:
        for mesh_key in (cpu_results or {}):
            cpu_data = cpu_results[mesh_key]
            comp = {
                'mesh': mesh_key,
                'n_elements': cpu_data['n_elements'],
                'cpu_time_per_iter_s': cpu_data['avg_iteration_s'],
                'cpu_std_s': cpu_data['std_iteration_s'],
                'cpu_forward_s': cpu_data['avg_forward_s'],
                'cpu_gradient_s': cpu_data['avg_gradient_s'],
                'cpu_opt_step_s': cpu_data['avg_opt_step_s'],
                'cpu_device': cpu_data['device'],
            }

            if gpu_ok and gpu_results and mesh_key in gpu_results:
                gpu_data = gpu_results[mesh_key]
                comp['gpu_time_per_iter_s'] = gpu_data['avg_iteration_s']
                comp['gpu_std_s'] = gpu_data['std_iteration_s']
                comp['gpu_forward_s'] = gpu_data['avg_forward_s']
                comp['gpu_gradient_s'] = gpu_data['avg_gradient_s']
                comp['gpu_opt_step_s'] = gpu_data['avg_opt_step_s']
                comp['gpu_device'] = gpu_data['device']
                comp['speedup_total'] = cpu_data['avg_iteration_s'] / max(gpu_data['avg_iteration_s'], 1e-10)
                comp['speedup_forward'] = cpu_data['avg_forward_s'] / max(gpu_data['avg_forward_s'], 1e-10)
                comp['speedup_gradient'] = cpu_data['avg_gradient_s'] / max(gpu_data['avg_gradient_s'], 1e-10)
            else:
                comp['gpu_time_per_iter_s'] = None
                comp['speedup_total'] = None
                comp['note'] = 'GPU benchmark not available'

            benchmark['comparison'][mesh_key] = comp

    # Save
    out_path = os.path.join('results', 'gpu_benchmark.json')
    with open(out_path, 'w') as f:
        json.dump(benchmark, f, indent=2, default=float)
    print(f"\nResults saved to {out_path}", flush=True)

    # ============================================================
    # Print summary table
    # ============================================================
    print(f"\n\n{'='*90}", flush=True)
    print("GPU vs CPU BENCHMARK SUMMARY", flush=True)
    print(f"{'='*90}", flush=True)

    if gpu_ok:
        print(f"\n{'Mesh':<12} {'Elements':>8} {'CPU (s/iter)':>14} {'GPU (s/iter)':>14} "
              f"{'Speedup':>10} {'CPU Fwd':>10} {'GPU Fwd':>10}", flush=True)
        print("-" * 90, flush=True)
        for mesh_key, comp in benchmark['comparison'].items():
            if comp.get('gpu_time_per_iter_s') is not None:
                print(f"{mesh_key:<12} {comp['n_elements']:>8d} "
                      f"{comp['cpu_time_per_iter_s']:>14.4f} "
                      f"{comp['gpu_time_per_iter_s']:>14.4f} "
                      f"{comp['speedup_total']:>9.2f}x "
                      f"{comp['cpu_forward_s']:>10.4f} "
                      f"{comp['gpu_forward_s']:>10.4f}",
                      flush=True)
    else:
        # CPU-only results with scaling analysis
        print(f"\nNote: GPU (CUDA) backend not available on this system.", flush=True)
        print(f"      jaxlib for Windows does not include CUDA support.", flush=True)
        print(f"      To run GPU comparison: use Linux with jax[cuda12].", flush=True)
        print(f"\nCPU-Only Performance (JAX backend: cpu + scipy.sparse):", flush=True)
        print(f"\n{'Mesh':<12} {'Elements':>8} {'Nodes':>8} {'Iter (s)':>12} "
              f"{'Std (s)':>10} {'Fwd (s)':>10} {'Grad (s)':>10} {'Opt (s)':>10}", flush=True)
        print("-" * 90, flush=True)
        for mesh_key, comp in benchmark['comparison'].items():
            print(f"{mesh_key:<12} {comp['n_elements']:>8d} "
                  f"{'':>8} "
                  f"{comp['cpu_time_per_iter_s']:>12.4f} "
                  f"{comp['cpu_std_s']:>10.4f} "
                  f"{comp['cpu_forward_s']:>10.4f} "
                  f"{comp['cpu_gradient_s']:>10.4f} "
                  f"{comp['cpu_opt_step_s']:>10.4f}",
                  flush=True)

        # Scaling analysis
        mesh_keys = list(benchmark['comparison'].keys())
        if len(mesh_keys) >= 2:
            print(f"\n  Scaling Analysis:", flush=True)
            for i in range(len(mesh_keys) - 1):
                k1, k2 = mesh_keys[i], mesh_keys[i+1]
                c1, c2 = benchmark['comparison'][k1], benchmark['comparison'][k2]
                n1, n2 = c1['n_elements'], c2['n_elements']
                t1, t2 = c1['cpu_time_per_iter_s'], c2['cpu_time_per_iter_s']
                if t1 > 0 and t2 > 0:
                    import numpy as np
                    ratio_n = n2 / n1
                    ratio_t = t2 / t1
                    scaling_exp = np.log(ratio_t) / np.log(ratio_n)
                    print(f"    {k1} -> {k2}: {ratio_n:.1f}x elements, "
                          f"{ratio_t:.1f}x time, O(n^{scaling_exp:.2f})", flush=True)

    # Architectural analysis
    print(f"\n  Architecture Note:", flush=True)
    print(f"    JAX operations (GPU-accelerable):", flush=True)
    print(f"      - Element-level assembly: coeff * ke_ref broadcast (n_elem x npe x npe)", flush=True)
    print(f"      - Density filter: convolution on structured grid", flush=True)
    print(f"      - Heaviside projection: tanh element-wise", flush=True)
    print(f"      - Stress post-processing: einsum contractions", flush=True)
    print(f"      - AD backward: reverse-mode through custom_vjp", flush=True)
    print(f"    scipy operations (always CPU):", flush=True)
    print(f"      - COO->CSR matrix construction", flush=True)
    print(f"      - spsolve (SuperLU direct) or ILU-preconditioned iterative", flush=True)
    print(f"      - This bottleneck limits GPU speedup to JAX-only portions", flush=True)

    # Clean up temp files
    for tmp in ['results/_gpu_bench_cpu.json', 'results/_gpu_bench_gpu.json']:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass

    return benchmark


# ============================================================
# Entry point
# ============================================================

if __name__ == '__main__':
    if '--worker' in sys.argv:
        # Remove --worker flag and run as worker
        sys.argv.remove('--worker')
        worker_main()
    else:
        orchestrator_main()
