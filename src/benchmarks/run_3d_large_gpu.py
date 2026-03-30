"""Large-scale 3D warm-start optimization on 40x40x20 mesh using GPU solvers.

Two-stage warm-start approach:
  Stage 1: 2P optimization (fluid + thermal), 100 iterations
  Stage 2: 3P optimization (fluid + thermal + structural), 60 iterations, warm-started

Uses GPU Stokes solver (Schur complement CG) via monkey-patching.

Run in WSL2:
  # Test (5 iterations):
  wsl -d Ubuntu-24.04 -- bash -c "source ~/jax_gpu/bin/activate && \
      cd /mnt/d/JM/ResearchManager/diffHeatTO && \
      python3 src/benchmarks/run_3d_large_gpu.py --test 2>&1"

  # Full run:
  wsl -d Ubuntu-24.04 -- bash -c "source ~/jax_gpu/bin/activate && \
      cd /mnt/d/JM/ResearchManager/diffHeatTO && \
      nohup python3 src/benchmarks/run_3d_large_gpu.py --full > results/3d_40x40x20_gpu.log 2>&1 &"
"""
import sys
import os
import json
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.stdout.reconfigure(line_buffering=True)

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)

from src.solvers.heat_sink_3d import (
    setup_heat_sink_3d_q2q1,
    forward_solve_3physics_3d_q2q1,
    objective_2physics_3d_q2q1,
    objective_3physics_3d_q2q1,
)
from src.optimization.filters import (
    build_filter_matrix_3d,
    sparse_density_filter,
)
import src.solvers.heat_sink_3d as solver_module
import src.solvers.gpu_solve as gpu_solve
import src.solvers.gpu_stokes as gpu_stokes


# ============================================================
# GPU solver swap
# ============================================================

def enable_gpu_solvers():
    """Monkey-patch CPU solvers with GPU equivalents."""
    solver_module.sparse_solve.solve_scalar = gpu_solve.solve_scalar
    solver_module.sparse_solve.solve_elast = gpu_solve.solve_elast
    solver_module.stokes_coupled.solve_stokes_coupled = \
        gpu_stokes.solve_stokes_coupled_gpu
    print("  GPU solvers enabled (sparse_solve + stokes_coupled)")


# ============================================================
# Physics params
# ============================================================

PHYS_PARAMS = {
    'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
    'T_in': 300.0, 'q_heat': 5000.0,
    'E0': 200e9, 'E_min': 1e-3, 'nu': 0.3,
    'alpha_th': 12e-6, 'T_ref': 300.0,
    'mu': 1e-3, 'alpha_max': 2.5e4, 'q_brink': 0.1,
    'rho_f': 1000.0, 'cp': 4182.0,
    'q_stress': 0.5, 'p_stress_norm': 8.0,
}


# ============================================================
# Optimization loop (Q2-Q1, GPU)
# ============================================================

def run_optimization_gpu(prob, phys_params, case, n_iter, volfrac, move,
                         rho_init=None, checkpoint_prefix=None,
                         checkpoint_interval=20, print_interval=10):
    """Run Q2-Q1 topology optimization with GPU solvers.

    Args:
        prob: problem dict from setup_heat_sink_3d_q2q1
        phys_params: physics parameters (will be modified for weights)
        case: '2physics' or '3physics'
        n_iter: max iterations
        volfrac: target volume fraction
        move: move limit
        rho_init: optional warm-start density
        checkpoint_prefix: save checkpoints as {prefix}_iter{N}.npy
        checkpoint_interval: save every N iterations
        print_interval: print progress every N iterations

    Returns:
        result: dict with metrics and history
        rho_final: final physical density
    """
    nelx, nely, nelz = prob['nelx'], prob['nely'], prob['nelz']
    n_elem = prob['n_elem']
    hx, hy, hz = prob['hx'], prob['hy'], prob['hz']
    tag = f"{nelx}x{nely}x{nelz}"

    print(f"\n{'='*70}")
    print(f"GPU OPTIMIZATION [Q2-Q1]: {tag} ({n_elem:,} elem) | {case}")
    print(f"  n_iter={n_iter}, volfrac={volfrac}, move={move}")
    print(f"{'='*70}")

    # Build sparse filter matrix
    print("  Building sparse filter matrix...", flush=True)
    H = build_filter_matrix_3d(nelx, nely, nelz, radius=1.5, hx=hx, hy=hy, hz=hz)
    H_data = jnp.array(H.data)
    H_indices = jnp.array(H.indices)
    H_indptr = jnp.array(H.indptr)

    def apply_filter(rho_raw):
        return jnp.clip(
            sparse_density_filter(rho_raw, H_data, H_indices, H_indptr, n_elem),
            0.001, 1.0)

    # Objective function
    if case == '2physics':
        obj_fn = lambda rho: objective_2physics_3d_q2q1(rho, prob, phys_params)
    else:
        obj_fn = lambda rho: objective_3physics_3d_q2q1(rho, prob, phys_params)
    metrics_fn = lambda rho: forward_solve_3physics_3d_q2q1(rho, prob, phys_params)

    # Calibrate weights
    rho_test = apply_filter(volfrac * jnp.ones(n_elem))
    print("  Calibrating weights (one forward solve at rho=volfrac)...", flush=True)
    t_cal = time.time()
    m0 = metrics_fn(rho_test)
    t_cal = time.time() - t_cal
    R_th = float(m0['thermal_resistance'])
    dp = float(m0['pressure_drop'])
    phys_params['w_pressure'] = 0.1 * R_th / max(dp, 1e-10)
    print(f"  w_pressure = {phys_params['w_pressure']:.2e} "
          f"(R_th={R_th:.4f}, dp={dp:.2e}, cal_time={t_cal:.1f}s)")

    if case == '3physics':
        C = float(m0['compliance'])
        sigma = float(m0['pnorm_von_mises'])
        phys_params['w_compliance'] = 0.2 * R_th / max(C, 1e-10)
        phys_params['w_stress'] = 0.2 * R_th / max(sigma, 1e-10)
        print(f"  w_compliance = {phys_params['w_compliance']:.2e}, "
              f"w_stress = {phys_params['w_stress']:.2e}")

    # Initial design
    if rho_init is not None:
        rho = jnp.array(rho_init)
        print(f"  Warm-starting from provided design (vol={float(jnp.mean(rho)):.4f})")
    else:
        rho = volfrac * jnp.ones(n_elem)

    # Precompile value_and_grad to avoid redundant forward solves
    def filtered_obj(rho_raw):
        return obj_fn(apply_filter(rho_raw))

    val_and_grad_fn = jax.value_and_grad(filtered_obj)

    history = []
    print(f"\n  {'Iter':>4} {'Obj':>12} {'Vol':>6} {'Chg':>8} {'t_iter':>7}")
    print("  " + "-" * 50)

    t_total = time.time()
    for it in range(n_iter):
        t_iter_start = time.time()

        # Single forward+backward pass (value_and_grad)
        obj, grad = val_and_grad_fn(rho)

        # MMA-like projected gradient with volume constraint (bisection)
        lam_lo, lam_hi = -1e6, 1e6
        for _ in range(50):
            lam_mid = 0.5 * (lam_lo + lam_hi)
            lag_grad = grad + lam_mid / n_elem
            g_max = jnp.max(jnp.abs(lag_grad)) + 1e-10
            step = move / g_max
            rho_new = rho - step * lag_grad
            rho_new = jnp.clip(rho_new, 0.001, 1.0)
            rho_new = jnp.maximum(rho - move, rho_new)
            rho_new = jnp.minimum(rho + move, rho_new)
            if jnp.mean(rho_new) > volfrac:
                lam_lo = lam_mid
            else:
                lam_hi = lam_mid

        rho_phys = apply_filter(rho)
        change = float(jnp.max(jnp.abs(rho_new - rho)))
        t_iter = time.time() - t_iter_start

        record = {
            'iteration': it,
            'objective': float(obj),
            'volume_fraction': float(jnp.mean(rho_phys)),
            'change': change,
            'time_s': t_iter,
        }

        # Print every iteration for test, every print_interval for full
        print(f"  {it:>4} {float(obj):>12.6f} "
              f"{record['volume_fraction']:>6.4f} {change:>8.4f} "
              f"{t_iter:>6.1f}s", flush=True)

        history.append(record)

        # Checkpoint
        if checkpoint_prefix and it > 0 and it % checkpoint_interval == 0:
            cp_path = f"{checkpoint_prefix}_iter{it}.npy"
            np.save(cp_path, np.asarray(rho_phys))
            print(f"  >>> Checkpoint saved: {cp_path}", flush=True)

        rho = rho_new

        if change < 1e-3 and it > 15:
            print("  Converged!", flush=True)
            break

    elapsed = time.time() - t_total
    print(f"\n  Total time: {elapsed:.1f}s ({elapsed/max(len(history),1):.1f}s/iter)")

    # Final evaluation
    rho_final = np.asarray(apply_filter(rho))
    final = metrics_fn(jnp.array(rho_final))

    result = {
        'case': case + '_q2q1_gpu',
        'mesh': tag,
        'n_elem': n_elem,
        'n_vel_dofs': 3 * prob['n_vel_nodes'],
        'n_pres_dofs': prob['n_pres_nodes'],
        'n_iter': len(history),
        'elapsed_s': elapsed,
        'thermal_resistance': float(final['thermal_resistance']),
        'compliance': float(final['compliance']),
        'pnorm_von_mises': float(final['pnorm_von_mises']),
        'max_von_mises': float(final['max_von_mises']),
        'pressure_drop': float(final.get('pressure_drop', 0.0)),
        'volume_fraction': float(jnp.mean(jnp.array(rho_final))),
        'history': history,
    }

    return result, rho_final


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='40x40x20 GPU optimization')
    parser.add_argument('--test', action='store_true',
                        help='Test mode: 5 iterations only')
    parser.add_argument('--full', action='store_true',
                        help='Full optimization: 100+60 iterations')
    parser.add_argument('--stage2-only', action='store_true',
                        help='Run Stage 2 only (load Stage 1 density)')
    args = parser.parse_args()

    if not args.test and not args.full and not args.stage2_only:
        print("Usage: python run_3d_large_gpu.py [--test | --full | --stage2-only]")
        sys.exit(1)

    nelx, nely, nelz = 40, 40, 20
    n_elem = nelx * nely * nelz
    volfrac = 0.4
    tag = f"{nelx}x{nely}x{nelz}"

    print(f"{'='*70}")
    print(f"3D LARGE-SCALE GPU OPTIMIZATION: {tag} ({n_elem:,} elements)")
    print(f"JAX backend: {jax.default_backend()}")
    if jax.default_backend() == 'gpu':
        for d in jax.devices('gpu'):
            print(f"  GPU: {d}")
    else:
        print("  WARNING: Running on CPU — this will be very slow!")
    print(f"{'='*70}")

    os.makedirs('results', exist_ok=True)

    # Setup problem (shared across stages)
    print(f"\nSetting up {tag} Q2-Q1 problem...", flush=True)
    t0 = time.time()
    prob = setup_heat_sink_3d_q2q1(nelx, nely, nelz)
    t_setup = time.time() - t0
    print(f"  Setup time: {t_setup:.1f}s")
    print(f"  Elements: {prob['n_elem']:,}")
    print(f"  Velocity nodes: {prob['n_vel_nodes']:,}")
    print(f"  Pressure nodes: {prob['n_pres_nodes']:,}")
    print(f"  Velocity DOFs: {3*prob['n_vel_nodes']:,}")

    # Enable GPU solvers
    enable_gpu_solvers()

    if args.test:
        # ===== TEST MODE: 5 iterations =====
        print("\n" + "="*70)
        print("TEST MODE: 5 iterations to verify correctness")
        print("="*70)

        phys = dict(PHYS_PARAMS)
        result, rho = run_optimization_gpu(
            prob, phys, case='2physics', n_iter=5,
            volfrac=volfrac, move=0.15, print_interval=1)

        print(f"\nTest result:")
        print(f"  R_th = {result['thermal_resistance']:.4f}")
        print(f"  Obj converging: {result['history'][0]['objective']:.4f} -> "
              f"{result['history'][-1]['objective']:.4f}")
        avg_time = result['elapsed_s'] / max(result['n_iter'], 1)
        print(f"  Avg time/iter: {avg_time:.1f}s")
        print(f"  Estimated full run time: "
              f"{avg_time * 160 / 3600:.1f}h (100+60 iter)")

        # Check for NaN
        has_nan = any(
            np.isnan(h['objective']) for h in result['history']
        )
        if has_nan:
            print("\n  ERROR: NaN detected in objective!")
        else:
            obj_decreasing = (result['history'][-1]['objective']
                              <= result['history'][0]['objective'] * 1.1)
            print(f"\n  Objective decreasing: {obj_decreasing}")
            print("  TEST PASSED" if not has_nan and obj_decreasing else "  TEST FAILED")

        return

    # ===== FULL RUN =====
    t_grand_start = time.time()
    all_results = {}

    # Stage 1: 2P optimization
    rho_2p_path = f'results/rho_3d_2p_gpu_{tag}.npy'

    if args.stage2_only and os.path.exists(rho_2p_path):
        print(f"\n  Loading Stage 1 result from {rho_2p_path}")
        rho_2p = np.load(rho_2p_path)
    else:
        print("\n" + "="*70)
        print("STAGE 1: 2-Physics (Fluid + Thermal), 100 iterations")
        print("="*70)

        phys_2p = dict(PHYS_PARAMS)
        result_2p, rho_2p = run_optimization_gpu(
            prob, phys_2p, case='2physics', n_iter=100,
            volfrac=volfrac, move=0.15,
            checkpoint_prefix=f'results/rho_3d_2p_gpu_{tag}',
            checkpoint_interval=20, print_interval=10)

        np.save(rho_2p_path, rho_2p)
        print(f"  Stage 1 density saved: {rho_2p_path}")

        all_results['stage1_2p'] = {k: v for k, v in result_2p.items()
                                     if k != 'history'}
        all_results['stage1_2p']['history_summary'] = {
            'first_obj': result_2p['history'][0]['objective'],
            'last_obj': result_2p['history'][-1]['objective'],
            'n_iter': result_2p['n_iter'],
        }

    # Stage 2: 3P warm-start
    print("\n" + "="*70)
    print("STAGE 2: 3-Physics (Fluid + Thermal + Structural), 60 iterations")
    print("  Warm-started from Stage 1 (2P) design")
    print("="*70)

    phys_3p = dict(PHYS_PARAMS)
    result_3p, rho_3p = run_optimization_gpu(
        prob, phys_3p, case='3physics', n_iter=60,
        volfrac=volfrac, move=0.075,  # reduced move for refinement
        rho_init=rho_2p,
        checkpoint_prefix=f'results/rho_3d_3p_gpu_{tag}',
        checkpoint_interval=20, print_interval=10)

    rho_3p_path = f'results/rho_3d_3p_gpu_{tag}.npy'
    np.save(rho_3p_path, rho_3p)
    print(f"  Stage 2 density saved: {rho_3p_path}")

    all_results['stage2_3p'] = {k: v for k, v in result_3p.items()
                                 if k != 'history'}
    all_results['stage2_3p']['history_summary'] = {
        'first_obj': result_3p['history'][0]['objective'],
        'last_obj': result_3p['history'][-1]['objective'],
        'n_iter': result_3p['n_iter'],
    }

    # Final comparison
    print("\n" + "="*70)
    print("FINAL COMPARISON: 2P vs 3P warm-start")
    print("="*70)

    # Evaluate 2P design with full 3-physics metrics
    phys_eval = dict(PHYS_PARAMS)
    phys_eval['w_pressure'] = 0.01
    phys_eval['w_compliance'] = 1e-15
    phys_eval['w_stress'] = 1e-12
    metrics_fn = lambda rho: forward_solve_3physics_3d_q2q1(
        jnp.array(rho), prob, phys_eval)

    print("  Evaluating 2P design with 3-physics metrics...", flush=True)
    m_2p = metrics_fn(rho_2p)
    print("  Evaluating 3P design with 3-physics metrics...", flush=True)
    m_3p = metrics_fn(rho_3p)

    comparison = {}
    print(f"\n  {'Metric':<22} {'2P Design':>14} {'3P WarmStart':>14} {'Change':>10}")
    print("  " + "-" * 65)
    for key, label in [
        ('thermal_resistance', 'R_th'),
        ('compliance', 'Compliance'),
        ('pnorm_von_mises', 'P-norm stress'),
        ('max_von_mises', 'Max stress'),
        ('pressure_drop', 'Pressure drop'),
    ]:
        v2 = float(m_2p[key])
        v3 = float(m_3p[key])
        delta = (v3 - v2) / max(abs(v2), 1e-10) * 100
        comparison[key] = {'2p': v2, '3p': v3, 'change_pct': delta}
        print(f"  {label:<22} {v2:>14.4e} {v3:>14.4e} {delta:>+9.1f}%")

    all_results['comparison'] = comparison

    # Save metrics JSON
    metrics_path = f'results/3d_{tag}_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\n  Metrics saved: {metrics_path}")

    t_grand = time.time() - t_grand_start
    print(f"\n  Total wall time: {t_grand:.0f}s ({t_grand/3600:.2f}h)")
    print("  DONE.")


if __name__ == '__main__':
    main()
