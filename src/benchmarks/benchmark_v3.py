"""V3 benchmark: 2p vs 3p with p-norm stress, qp-relaxation, physical filter radius.

Fixes from v2:
1. P-norm stress (P=8) instead of jnp.max for smooth gradients
2. qp-relaxation (q=0.5) to avoid stress singularity in voids
3. Physical-length filter radius (R=0.1) for mesh independence
4. Both 30x15 and 40x20 runs for mesh independence verification

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.benchmark_v3
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp
import json
import time

jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_solver import setup_heat_sink_problem, forward_solve
from src.optimization.mma_optimizer import run_mma_optimization


def evaluate_design(rho, prob, phys):
    """Evaluate all metrics for a given design."""
    metrics = forward_solve(rho, prob, phys)
    return {
        'thermal_resistance': float(metrics['thermal_resistance']),
        'T_max': float(metrics['T_max']),
        'T_mean': float(metrics['T_mean']),
        'pressure_drop': float(metrics['pressure_drop']),
        'compliance': float(metrics['compliance']),
        'max_von_mises': float(metrics['max_von_mises']),
        'mean_von_mises': float(metrics['mean_von_mises']),
        'pnorm_von_mises': float(metrics['pnorm_von_mises']),
        'volume_fraction': float(jnp.mean(rho)),
    }


def run_benchmark_v3(nelx=30, nely=15, n_iter=150, volfrac=0.4,
                     w_struct=0.15, lx=2.0, ly=1.0,
                     filter_radius_phys=0.1):
    """Run improved 2p vs 3p benchmark.

    Key improvements:
    - Physical-length filter radius for mesh independence
    - P-norm stress aggregation for smooth gradients
    - qp-relaxation for stress evaluation in voids
    """
    he = lx / nelx  # element size
    filter_radius_elem = filter_radius_phys / he

    print("=" * 70)
    print(f"V3 Benchmark: 2p vs 3p (p-norm stress + qp-relaxation)")
    print(f"Mesh: {nelx}x{nely} = {nelx*nely} elements (he={he:.4f})")
    print(f"Filter: R_phys={filter_radius_phys}, R_elem={filter_radius_elem:.2f}")
    print(f"Structural weight: {w_struct}")
    print(f"n_iter: {n_iter}, volfrac: {volfrac}")
    print(f"JAX backend: {jax.default_backend()}")
    print("=" * 70)

    t0 = time.time()
    prob = setup_heat_sink_problem(nelx, nely, lx=lx, ly=ly)
    print(f"Setup time: {time.time()-t0:.1f}s")

    phys = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
        'w_pressure': 0.01,
        'q_stress': 0.5,       # qp-relaxation for stress
        'p_stress_norm': 8.0,  # P-norm aggregation parameter
    }
    phys_eval = {**phys, 'w_compliance': 0, 'w_stress': 0}

    rho_init = volfrac * jnp.ones(nelx * nely)

    # Compute normalization constants
    print("\nComputing normalization constants...")
    from src.optimization.filters import density_filter, heaviside_projection
    rho_filt_init = density_filter(rho_init, nelx, nely, filter_radius_elem)
    rho_phys_init = heaviside_projection(rho_filt_init, 1.0)
    metrics_init = forward_solve(rho_phys_init, prob, phys_eval)

    R_th_0 = float(metrics_init['thermal_resistance'])
    dp_0 = max(float(metrics_init['pressure_drop']), 1.0)
    C_0 = float(metrics_init['compliance'])
    pn_0 = float(metrics_init['pnorm_von_mises'])

    print(f"  R_thermal_0 = {R_th_0:.2f}")
    print(f"  pressure_drop_0 = {dp_0:.2f}")
    print(f"  compliance_0 = {C_0:.2f}")
    print(f"  pnorm_vm_0 = {pn_0:.2e}")

    def vol_upper(rho_phys):
        return jnp.mean(rho_phys) / volfrac - 1.0

    def vol_lower(rho_phys):
        return 0.95 - jnp.mean(rho_phys) / volfrac  # V >= 0.95*V_target

    constraints = [(vol_upper, 'vol_upper'), (vol_lower, 'vol_lower')]

    def cb(it, rho_phys, obj_val, record):
        if it % 30 == 0 or it < 3 or it == n_iter - 1:
            cons = record.get('constraints', {})
            cstr = ', '.join(f'{k}={v:.4f}' for k, v in cons.items())
            print(f"  iter {it:3d}: obj={obj_val:10.4f}, "
                  f"vf={record['volume_fraction']:.4f}, "
                  f"{cstr}, change={record['change']:.6f}")

    # ============================================
    # Case 1: 2-Physics (thermal only)
    # ============================================
    print("\n" + "=" * 70)
    print("CASE 1: 2-Physics TO (Thermal-Fluidic)")
    print(f"  obj = R_th/{R_th_0:.0f} + 0.01*dp/{dp_0:.0f}")
    print("=" * 70)

    def obj_2p(rho_phys):
        metrics = forward_solve(rho_phys, prob, phys_eval)
        return (metrics['thermal_resistance'] / R_th_0
                + 0.01 * metrics['pressure_drop'] / dp_0)

    t0 = time.time()
    rho_2p, hist_2p = run_mma_optimization(
        obj_2p, constraints, rho_init,
        nelx, nely, n_iter=n_iter, filter_radius=filter_radius_elem, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=25,
        callback=cb
    )
    t_2p = time.time() - t0

    metrics_2p = evaluate_design(rho_2p, prob, phys_eval)
    print(f"\n2-physics: {t_2p:.1f}s ({t_2p/len(hist_2p):.2f}s/iter)")
    for k, v in metrics_2p.items():
        print(f"  {k}: {v:.6g}")

    # ============================================
    # Case 2: 3-Physics (with p-norm stress)
    # ============================================
    w_c = w_struct / 2
    w_s = w_struct / 2

    print("\n" + "=" * 70)
    print("CASE 2: 3-Physics TO (with p-norm stress, qp-relaxation)")
    print(f"  obj = R_th/{R_th_0:.0f} + 0.01*dp/{dp_0:.0f} "
          f"+ {w_c:.3f}*C/{C_0:.0f} + {w_s:.3f}*pnorm_vm/{pn_0:.1e}")
    print("=" * 70)

    def obj_3p(rho_phys):
        metrics = forward_solve(rho_phys, prob, phys_eval)
        return (metrics['thermal_resistance'] / R_th_0
                + 0.01 * metrics['pressure_drop'] / dp_0
                + w_c * metrics['compliance'] / C_0
                + w_s * metrics['pnorm_von_mises'] / pn_0)

    t0 = time.time()
    rho_3p, hist_3p = run_mma_optimization(
        obj_3p, constraints, rho_init,
        nelx, nely, n_iter=n_iter, filter_radius=filter_radius_elem, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=25,
        callback=cb
    )
    t_3p = time.time() - t0

    metrics_3p = evaluate_design(rho_3p, prob, phys_eval)
    print(f"\n3-physics: {t_3p:.1f}s ({t_3p/len(hist_3p):.2f}s/iter)")
    for k, v in metrics_3p.items():
        print(f"  {k}: {v:.6g}")

    # ============================================
    # Comparison
    # ============================================
    print("\n" + "=" * 70)
    print("COMPARISON: 2-Physics vs 3-Physics")
    print("=" * 70)
    print(f"{'Metric':>25s} {'2-Physics':>15s} {'3-Physics':>15s} {'Change':>10s}")
    print("-" * 68)
    for key in ['thermal_resistance', 'T_max', 'pressure_drop',
                'compliance', 'max_von_mises', 'mean_von_mises',
                'pnorm_von_mises', 'volume_fraction']:
        v2 = metrics_2p[key]
        v3 = metrics_3p[key]
        if abs(v2) > 1e-10:
            change = (v3 - v2) / abs(v2) * 100
            mark = ""
            if key in ['compliance', 'max_von_mises', 'mean_von_mises', 'pnorm_von_mises'] and change < 0:
                mark = " <<BETTER"
            elif key == 'thermal_resistance' and change < 0:
                mark = " <<BETTER"
            elif key == 'thermal_resistance' and change > 5:
                mark = " (trade-off)"
            print(f"  {key:>23s}: {v2:13.4g}  {v3:13.4g}  {change:+8.1f}%{mark}")

    print(f"\nDesign crispness:")
    for name, rho in [('2p', rho_2p), ('3p', rho_3p)]:
        n_solid = int(jnp.sum(rho > 0.8))
        n_fluid = int(jnp.sum(rho < 0.2))
        n_gray = int(jnp.sum((rho >= 0.2) & (rho <= 0.8)))
        print(f"  {name}: solid={n_solid}, fluid={n_fluid}, gray={n_gray}")

    # Save
    results = {
        'config': {
            'nelx': nelx, 'nely': nely, 'n_iter': n_iter,
            'volfrac': volfrac, 'w_struct': w_struct,
            'filter_radius_phys': filter_radius_phys,
            'filter_radius_elem': filter_radius_elem,
            'q_stress': 0.5, 'p_stress_norm': 8.0,
            'normalization': {
                'R_th_0': R_th_0, 'dp_0': dp_0,
                'C_0': C_0, 'pn_0': pn_0,
            },
        },
        'case_2p': {
            'metrics': metrics_2p,
            'history': hist_2p,
            'time_s': t_2p,
            'rho': rho_2p.tolist(),
        },
        'case_3p': {
            'metrics': metrics_3p,
            'history': hist_3p,
            'time_s': t_3p,
            'rho': rho_3p.tolist(),
        },
    }

    os.makedirs('results', exist_ok=True)
    fname = f'results/benchmark_v3_{nelx}x{nely}.json'
    with open(fname, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {fname}")

    return results


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '40':
        print("Running 40x20 mesh...")
        run_benchmark_v3(nelx=40, nely=20, n_iter=200, volfrac=0.4,
                        w_struct=0.15, filter_radius_phys=0.1)
    else:
        print("Running 30x15 mesh...")
        run_benchmark_v3(nelx=30, nely=15, n_iter=150, volfrac=0.4,
                        w_struct=0.15, filter_radius_phys=0.1)
