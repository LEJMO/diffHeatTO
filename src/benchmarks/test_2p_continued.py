"""Control test: continue 2p optimization from 2p solution.

Checks if the 3p improvement is from the structural constraint
or just from additional optimization iterations.

Run: cd /mnt/d/JM/ResearchManager/diffHeatTO && python3 -m src.benchmarks.test_2p_continued
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp
import json
import time

jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_solver import (
    setup_heat_sink_problem, forward_solve, objective_2physics
)
from src.optimization.mma_optimizer import run_mma_optimization


def main():
    # Load 2p result
    with open('results/benchmark_2p_vs_3p.json') as f:
        data = json.load(f)

    cfg = data['config']
    nelx, nely = cfg['nelx'], cfg['nely']
    volfrac = cfg['volfrac']

    prob = setup_heat_sink_problem(nelx, nely, lx=2.0, ly=1.0)
    phys = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
        'w_pressure': 0.01,
    }
    phys_eval = {**phys, 'w_compliance': 0, 'w_stress': 0}

    rho_2p = jnp.array(data['case_2p']['rho'])

    def obj_thermal(rho_phys):
        return objective_2physics(rho_phys, prob, phys)

    def vol_constraint(rho_phys):
        return jnp.mean(rho_phys) / volfrac - 1.0

    def vol_lower_constraint(rho_phys):
        return 0.875 - jnp.mean(rho_phys) / volfrac

    constraints = [
        (vol_constraint, 'volume'),
        (vol_lower_constraint, 'vol_lower'),
    ]

    print("2p-continued: warm start from 2p, NO compliance constraint")
    print("Same setup as 3p case but without structural awareness")

    def cb(it, rho_phys, obj_val, record):
        if it % 10 == 0 or it < 3:
            cons = record.get('constraints', {})
            cstr = ', '.join(f'{k}={v:.4f}' for k, v in cons.items())
            print(f"  iter {it:3d}: obj={obj_val:10.4f}, vf={record['volume_fraction']:.4f}, "
                  f"{cstr}, change={record['change']:.6f}")

    t0 = time.time()
    rho_cont, hist = run_mma_optimization(
        obj_thermal, constraints, rho_2p.flatten(),
        nelx, nely, n_iter=60, filter_radius=1.5, move=0.2,
        beta_init=4.0, beta_max=32.0, beta_interval=15,
        callback=cb
    )
    total_t = time.time() - t0
    print(f"\nTime: {total_t:.1f}s ({total_t/len(hist):.2f}s/iter)")

    metrics = forward_solve(rho_cont, prob, phys_eval)
    print(f"\n2p-continued results:")
    for k in ['thermal_resistance', 'T_max', 'compliance', 'max_von_mises',
              'mean_von_mises', 'volume_fraction', 'pressure_drop']:
        if k == 'volume_fraction':
            v = float(jnp.mean(rho_cont))
        else:
            v = float(metrics[k])
        print(f"  {k}: {v:.6g}")

    # Compare with 2p and 3p
    m2 = data['case_2p']['metrics']
    m3 = data['case_3p']['metrics']
    print(f"\nComparison (2p → 2p-continued → 3p):")
    for k in ['thermal_resistance', 'compliance', 'max_von_mises', 'mean_von_mises']:
        v2 = m2[k]
        v3 = m3[k]
        if k == 'volume_fraction':
            vc = float(jnp.mean(rho_cont))
        else:
            vc = float(metrics[k])
        c2 = (vc - v2) / abs(v2) * 100
        c3 = (v3 - v2) / abs(v2) * 100
        print(f"  {k:>20s}: 2p={v2:11.4g}  2p-cont={vc:11.4g} ({c2:+.1f}%)  "
              f"3p={v3:11.4g} ({c3:+.1f}%)")


if __name__ == '__main__':
    main()
