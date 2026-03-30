"""3D heat sink topology optimization.

Supports all physics combinations:
- thermal: conduction only (baseline, no fluid)
- thermomechanical: conduction + structural (no fluid)
- 2physics: fluid + thermal (Stokes-Brinkman + convection-diffusion)
- 3physics: fluid + thermal + structural (full coupling)
- warmstart: 2physics -> 3physics warm-start strategy

H8 hexahedral mesh, sparse solver + JAX AD.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import jax
import jax.numpy as jnp
import numpy as np
jax.config.update('jax_enable_x64', True)

from src.solvers.heat_sink_3d import (
    setup_heat_sink_3d, forward_solve_3d, forward_solve_3physics_3d,
    objective_thermal_3d, objective_thermomechanical_3d,
    objective_2physics_3d, objective_3physics_3d,
)


def density_filter_3d(rho, nelx, nely, nelz, radius=1.5):
    """Simple 3D density filter using element centers."""
    rho_3d = rho.reshape(nelx, nely, nelz)
    r_int = int(jnp.ceil(radius))

    kernel_size = 2 * r_int + 1
    offsets = jnp.arange(-r_int, r_int + 1)
    di, dj, dk = jnp.meshgrid(offsets, offsets, offsets, indexing='ij')
    dist = jnp.sqrt(di**2 + dj**2 + dk**2)
    weights = jnp.maximum(radius - dist, 0.0)

    rho_filt = jnp.zeros_like(rho_3d)
    w_sum = jnp.zeros_like(rho_3d)

    for ii in range(kernel_size):
        for jj in range(kernel_size):
            for kk in range(kernel_size):
                w = weights[ii, jj, kk]
                if w <= 0:
                    continue
                si, sj, sk = ii - r_int, jj - r_int, kk - r_int
                src_i = slice(max(0, -si), min(nelx, nelx - si))
                src_j = slice(max(0, -sj), min(nely, nely - sj))
                src_k = slice(max(0, -sk), min(nelz, nelz - sk))
                dst_i = slice(max(0, si), min(nelx, nelx + si))
                dst_j = slice(max(0, sj), min(nely, nely + sj))
                dst_k = slice(max(0, sk), min(nelz, nelz + sk))

                rho_filt = rho_filt.at[dst_i, dst_j, dst_k].add(
                    w * rho_3d[src_i, src_j, src_k])
                w_sum = w_sum.at[dst_i, dst_j, dst_k].add(w)

    return (rho_filt / (w_sum + 1e-30)).ravel()


def _get_objective_fn(case, prob, phys_params):
    """Get the appropriate objective function for the given case."""
    if case == 'thermal':
        return lambda rho: objective_thermal_3d(rho, prob, phys_params)
    elif case == 'thermomechanical':
        return lambda rho: objective_thermomechanical_3d(rho, prob, phys_params)
    elif case == '2physics':
        return lambda rho: objective_2physics_3d(rho, prob, phys_params)
    elif case in ('3physics', 'warmstart_3p'):
        return lambda rho: objective_3physics_3d(rho, prob, phys_params)
    else:
        raise ValueError(f"Unknown case: {case}")


def _get_metrics_fn(case, prob, phys_params):
    """Get the appropriate forward solve for metrics."""
    if case in ('thermal', 'thermomechanical'):
        return lambda rho: forward_solve_3d(rho, prob, phys_params)
    else:
        return lambda rho: forward_solve_3physics_3d(rho, prob, phys_params)


def _calibrate_weights(prob, phys_params, case, volfrac):
    """Calibrate structural/pressure weights based on uniform design."""
    n_elem = prob['n_elem']
    rho_test = volfrac * jnp.ones(n_elem)

    if case in ('2physics', '3physics', 'warmstart_3p'):
        m0 = forward_solve_3physics_3d(rho_test, prob, phys_params)
        R_th = float(m0['thermal_resistance'])
        dp = float(m0['pressure_drop'])
        phys_params['w_pressure'] = 0.1 * R_th / max(dp, 1e-10)
        print(f"  w_pressure = {phys_params['w_pressure']:.2e}")

    if case in ('thermomechanical', '3physics', 'warmstart_3p'):
        if case == 'thermomechanical':
            m0 = forward_solve_3d(rho_test, prob, phys_params)
        else:
            m0 = forward_solve_3physics_3d(rho_test, prob, phys_params)
        R_th = float(m0['thermal_resistance'])
        C = float(m0['compliance'])
        sigma = float(m0['pnorm_von_mises'])
        phys_params['w_compliance'] = 0.2 * R_th / max(C, 1e-10)
        phys_params['w_stress'] = 0.2 * R_th / max(sigma, 1e-10)
        print(f"  w_compliance = {phys_params['w_compliance']:.2e}, "
              f"w_stress = {phys_params['w_stress']:.2e}")


def run_3d_optimization(nelx, nely, nelz, n_iter=80, volfrac=0.4,
                        case='thermal', move=0.15, rho_init=None):
    """Run 3D TO with projected gradient update.

    Args:
        rho_init: optional initial design (for warm-start)
    """
    print(f"\n{'='*70}")
    print(f"3D TO: {nelx}x{nely}x{nelz} = {nelx*nely*nelz} elements | {case}")
    print(f"{'='*70}")

    prob = setup_heat_sink_3d(nelx, nely, nelz)
    n_elem = prob['n_elem']

    phys_params = {
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'T_in': 300.0, 'q_heat': 5000.0,
        'E0': 200e9, 'E_min': 1e-3, 'nu': 0.3,
        'alpha_th': 12e-6, 'T_ref': 300.0,
        'mu': 1e-3, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'rho_f': 1000.0, 'cp': 4182.0,
    }

    # Calibrate weights
    _calibrate_weights(prob, phys_params, case, volfrac)

    obj_fn = _get_objective_fn(case, prob, phys_params)
    metrics_fn = _get_metrics_fn(case, prob, phys_params)

    # Initial design
    if rho_init is not None:
        rho = jnp.array(rho_init)
        print(f"  Warm-starting from provided design (vol={float(jnp.mean(rho)):.4f})")
    else:
        rho = volfrac * jnp.ones(n_elem)

    history = []

    print(f"\n  {'Iter':>4} {'Obj':>10} {'R_th':>8} {'Compl':>12} "
          f"{'sigma_max':>12} {'DP':>10} {'Vol':>6} {'Chg':>8}")
    print("  " + "-" * 80)

    t0 = time.time()
    for it in range(n_iter):
        rho_phys = density_filter_3d(rho, nelx, nely, nelz, radius=1.2)
        rho_phys = jnp.clip(rho_phys, 0.001, 1.0)

        def filtered_obj(rho_raw):
            rho_f = density_filter_3d(rho_raw, nelx, nely, nelz, radius=1.2)
            rho_f = jnp.clip(rho_f, 0.001, 1.0)
            return obj_fn(rho_f)

        obj = filtered_obj(rho)
        grad = jax.grad(filtered_obj)(rho)

        # MMA-like update with volume constraint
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

        change = float(jnp.max(jnp.abs(rho_new - rho)))

        metrics = metrics_fn(rho_phys)
        dp_val = float(metrics.get('pressure_drop', 0.0))
        record = {
            'iteration': it,
            'objective': float(obj),
            'thermal_resistance': float(metrics['thermal_resistance']),
            'compliance': float(metrics['compliance']),
            'max_von_mises': float(metrics['max_von_mises']),
            'pressure_drop': dp_val,
            'volume_fraction': float(jnp.mean(rho_phys)),
            'change': change,
        }
        history.append(record)

        if it % 10 == 0 or it == n_iter - 1 or change < 1e-3:
            print(f"  {it:>4} {float(obj):>10.4f} "
                  f"{record['thermal_resistance']:>8.4f} "
                  f"{record['compliance']:>12.2e} "
                  f"{record['max_von_mises']:>12.2e} "
                  f"{dp_val:>10.2e} "
                  f"{record['volume_fraction']:>6.4f} {change:>8.4f}")

        rho = rho_new

        if change < 1e-3 and it > 15:
            print("  Converged!")
            break

    elapsed = time.time() - t0
    print(f"  Time: {elapsed:.1f}s ({elapsed/len(history):.1f}s/iter)")

    # Final evaluation
    rho_final = density_filter_3d(rho, nelx, nely, nelz, radius=1.2)
    rho_final = jnp.clip(rho_final, 0.001, 1.0)
    final = metrics_fn(rho_final)

    result = {
        'case': case,
        'mesh': f'{nelx}x{nely}x{nelz}',
        'n_elem': n_elem,
        'n_nodes': int(prob['n_nodes']),
        'n_iter': len(history),
        'elapsed_s': elapsed,
        'thermal_resistance': float(final['thermal_resistance']),
        'T_max': float(final['T_max']),
        'compliance': float(final['compliance']),
        'max_von_mises': float(final['max_von_mises']),
        'pnorm_von_mises': float(final['pnorm_von_mises']),
        'pressure_drop': float(final.get('pressure_drop', 0.0)),
        'volume_fraction': float(jnp.mean(rho_final)),
        'history': history,
    }

    return result, np.asarray(rho_final)


def run_warmstart_3d(nelx, nely, nelz, n_iter_2p=60, n_iter_3p=40,
                     volfrac=0.4, move=0.15):
    """Warm-start approach: 2-physics -> 3-physics refinement."""
    print(f"\n{'='*70}")
    print(f"WARM-START 3D: {nelx}x{nely}x{nelz} = {nelx*nely*nelz} elements")
    print(f"  Phase 1: 2-physics ({n_iter_2p} iters)")
    print(f"  Phase 2: 3-physics warm-start ({n_iter_3p} iters)")
    print(f"{'='*70}")

    # Phase 1: 2-physics optimization
    result_2p, rho_2p = run_3d_optimization(
        nelx, nely, nelz, n_iter=n_iter_2p, volfrac=volfrac,
        case='2physics', move=move)

    # Phase 2: 3-physics warm-start from 2-physics design
    result_3p, rho_3p = run_3d_optimization(
        nelx, nely, nelz, n_iter=n_iter_3p, volfrac=volfrac,
        case='3physics', move=move * 0.5, rho_init=rho_2p)

    # Compare
    print(f"\n  {'Metric':<20} {'2-Physics':>12} {'3-Physics WS':>12} {'Delta':>10}")
    print("  " + "-" * 60)
    for key in ['thermal_resistance', 'compliance', 'max_von_mises', 'pressure_drop']:
        v2 = result_2p[key]
        v3 = result_3p[key]
        delta = (v3 - v2) / max(abs(v2), 1e-10) * 100
        print(f"  {key:<20} {v2:>12.4e} {v3:>12.4e} {delta:>+9.1f}%")

    return result_2p, rho_2p, result_3p, rho_3p


# ============================================================
# Taylor-Hood Q2-Q1 optimization
# ============================================================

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


def run_3d_optimization_q2q1(nelx, nely, nelz, n_iter=80, volfrac=0.4,
                              case='2physics', move=0.15, rho_init=None):
    """Run 3D TO with Taylor-Hood Q2-Q1 fluid solver + sparse filter.

    Args:
        case: '2physics' or '3physics'
        rho_init: optional initial design (for warm-start)
    """
    print(f"\n{'='*70}")
    print(f"3D TO [Q2-Q1]: {nelx}x{nely}x{nelz} = {nelx*nely*nelz} elements | {case}")
    print(f"{'='*70}")

    prob = setup_heat_sink_3d_q2q1(nelx, nely, nelz)
    n_elem = prob['n_elem']
    hx, hy, hz = prob['hx'], prob['hy'], prob['hz']

    phys_params = {
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'T_in': 300.0, 'q_heat': 5000.0,
        'E0': 200e9, 'E_min': 1e-3, 'nu': 0.3,
        'alpha_th': 12e-6, 'T_ref': 300.0,
        'mu': 1e-3, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'rho_f': 1000.0, 'cp': 4182.0,
    }

    # Build sparse filter matrix (precomputed, fast apply)
    H = build_filter_matrix_3d(nelx, nely, nelz, radius=1.5, hx=hx, hy=hy, hz=hz)
    H_data = jnp.array(H.data)
    H_indices = jnp.array(H.indices)
    H_indptr = jnp.array(H.indptr)

    def apply_filter(rho_raw):
        return jnp.clip(
            sparse_density_filter(rho_raw, H_data, H_indices, H_indptr, n_elem),
            0.001, 1.0)

    # Objective + metrics functions
    if case == '2physics':
        obj_fn = lambda rho: objective_2physics_3d_q2q1(rho, prob, phys_params)
    else:
        obj_fn = lambda rho: objective_3physics_3d_q2q1(rho, prob, phys_params)
    metrics_fn = lambda rho: forward_solve_3physics_3d_q2q1(rho, prob, phys_params)

    # Calibrate weights
    rho_test = apply_filter(volfrac * jnp.ones(n_elem))
    print("  Calibrating weights...", flush=True)
    m0 = metrics_fn(rho_test)
    R_th = float(m0['thermal_resistance'])
    dp = float(m0['pressure_drop'])
    phys_params['w_pressure'] = 0.1 * R_th / max(dp, 1e-10)
    print(f"  w_pressure = {phys_params['w_pressure']:.2e}")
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

    history = []
    print(f"\n  {'Iter':>4} {'Obj':>10} {'R_th':>8} {'DP':>10} {'Vol':>6} {'Chg':>8} {'Time':>6}")
    print("  " + "-" * 65)

    t0 = time.time()
    for it in range(n_iter):
        rho_phys = apply_filter(rho)

        def filtered_obj(rho_raw):
            return obj_fn(apply_filter(rho_raw))

        obj = filtered_obj(rho)
        grad = jax.grad(filtered_obj)(rho)

        # Projected gradient with volume constraint (bisection)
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

        change = float(jnp.max(jnp.abs(rho_new - rho)))
        t_iter = time.time() - t0

        record = {
            'iteration': it,
            'objective': float(obj),
            'volume_fraction': float(jnp.mean(rho_phys)),
            'change': change,
        }
        history.append(record)

        if it % 5 == 0 or it == n_iter - 1 or change < 1e-3:
            metrics = metrics_fn(rho_phys)
            record['thermal_resistance'] = float(metrics['thermal_resistance'])
            record['pressure_drop'] = float(metrics.get('pressure_drop', 0.0))
            print(f"  {it:>4} {float(obj):>10.4f} "
                  f"{record['thermal_resistance']:>8.4f} "
                  f"{record.get('pressure_drop', 0):>10.2e} "
                  f"{record['volume_fraction']:>6.4f} {change:>8.4f} {t_iter:>5.0f}s")

        rho = rho_new
        if change < 1e-3 and it > 15:
            print("  Converged!")
            break

    elapsed = time.time() - t0
    print(f"  Time: {elapsed:.1f}s ({elapsed/max(len(history),1):.1f}s/iter)")

    rho_final = np.asarray(apply_filter(rho))
    final = metrics_fn(jnp.array(rho_final))

    result = {
        'case': case + '_q2q1',
        'mesh': f'{nelx}x{nely}x{nelz}',
        'n_elem': n_elem,
        'n_vel_dofs': 3 * prob['n_vel_nodes'],
        'n_pres_dofs': prob['n_pres_nodes'],
        'n_iter': len(history),
        'elapsed_s': elapsed,
        'thermal_resistance': float(final['thermal_resistance']),
        'pressure_drop': float(final.get('pressure_drop', 0.0)),
        'volume_fraction': float(jnp.mean(jnp.array(rho_final))),
        'history': history,
    }
    return result, rho_final


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)

    all_results = {}

    # ===== Small mesh validation =====
    mesh = (10, 10, 5)
    for case in ['thermal', '2physics']:
        result, rho = run_3d_optimization(*mesh, n_iter=60, case=case)
        key = f'3d_{case}_{mesh[0]}x{mesh[1]}x{mesh[2]}'
        all_results[key] = result
        np.save(f'results/rho_{key}.npy', rho)

    # Warm-start on small mesh
    r2p, rho_2p, r3p, rho_3p = run_warmstart_3d(*mesh, n_iter_2p=60, n_iter_3p=40)
    all_results[f'3d_2physics_{mesh[0]}x{mesh[1]}x{mesh[2]}'] = r2p
    all_results[f'3d_3physics_ws_{mesh[0]}x{mesh[1]}x{mesh[2]}'] = r3p
    np.save(f'results/rho_3d_2physics_{mesh[0]}x{mesh[1]}x{mesh[2]}.npy', rho_2p)
    np.save(f'results/rho_3d_3physics_ws_{mesh[0]}x{mesh[1]}x{mesh[2]}.npy', rho_3p)

    # ===== Medium mesh =====
    mesh = (15, 15, 8)
    r2p, rho_2p, r3p, rho_3p = run_warmstart_3d(*mesh, n_iter_2p=80, n_iter_3p=40)
    all_results[f'3d_2physics_{mesh[0]}x{mesh[1]}x{mesh[2]}'] = r2p
    all_results[f'3d_3physics_ws_{mesh[0]}x{mesh[1]}x{mesh[2]}'] = r3p
    np.save(f'results/rho_3d_2physics_{mesh[0]}x{mesh[1]}x{mesh[2]}.npy', rho_2p)
    np.save(f'results/rho_3d_3physics_ws_{mesh[0]}x{mesh[1]}x{mesh[2]}.npy', rho_3p)

    # ===== Larger mesh (if time permits) =====
    mesh = (20, 20, 10)
    r2p, rho_2p, r3p, rho_3p = run_warmstart_3d(*mesh, n_iter_2p=80, n_iter_3p=40)
    all_results[f'3d_2physics_{mesh[0]}x{mesh[1]}x{mesh[2]}'] = r2p
    all_results[f'3d_3physics_ws_{mesh[0]}x{mesh[1]}x{mesh[2]}'] = r3p
    np.save(f'results/rho_3d_2physics_{mesh[0]}x{mesh[1]}x{mesh[2]}.npy', rho_2p)
    np.save(f'results/rho_3d_3physics_ws_{mesh[0]}x{mesh[1]}x{mesh[2]}.npy', rho_3p)

    # Save summary
    summary = {}
    for k, v in all_results.items():
        summary[k] = {kk: vv for kk, vv in v.items() if kk != 'history'}

    with open('results/benchmark_3d_3physics_results.json', 'w') as f:
        json.dump(summary, f, indent=2, default=float)

    # Print comparison table
    print("\n\n" + "="*100)
    print("3D OPTIMIZATION RESULTS - FULL COMPARISON")
    print("="*100)
    print(f"{'Case':<35} {'R_th':>8} {'Compl':>12} {'sigma_max':>12} {'DP':>10} {'Iters':>6} {'Time':>8}")
    print("-"*100)
    for k, v in all_results.items():
        print(f"{k:<35} {v['thermal_resistance']:>8.4f} "
              f"{v['compliance']:>12.2e} {v['max_von_mises']:>12.2e} "
              f"{v.get('pressure_drop', 0):>10.2e} "
              f"{v['n_iter']:>6} {v.get('elapsed_s', 0):>7.1f}s")
