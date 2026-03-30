"""Large-scale 3D Q2-Q1 optimization: 30x30x15 (13,500 elements).

Addresses reviewer concern: solver scales to 62,500 but optimization only shown at 4,000.
This script runs full warm-start (60 iter 2P + 40 iter 3P) at 13,500 elements,
demonstrating practical optimization at scale with AMG-preconditioned solver.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
from src.benchmarks.run_3d_optimization import run_3d_optimization_q2q1

os.makedirs('results', exist_ok=True)

mesh = (30, 30, 15)
tag = f'{mesh[0]}x{mesh[1]}x{mesh[2]}'
n_elem = mesh[0] * mesh[1] * mesh[2]

print(f"=" * 70)
print(f"LARGE-SCALE 3D Q2-Q1 OPTIMIZATION: {tag} = {n_elem:,} elements")
print(f"=" * 70)

# Stage 1: 2-physics (60 iterations)
print(f"\n>>> Stage 1: 2-Physics optimization ({tag})...")
t0 = time.time()
res_2p, rho_2p = run_3d_optimization_q2q1(*mesh, n_iter=60, case='2physics', move=0.15)
t_2p = time.time() - t0
np.save(f'results/rho_3d_2p_q2q1_{tag}.npy', rho_2p)
print(f"  2P complete: R_th={res_2p['thermal_resistance']:.4f}, dp={res_2p['pressure_drop']:.2e}, "
      f"time={t_2p:.0f}s ({t_2p/60:.0f}min)")

# Stage 2: 3-physics warm-start (40 iterations)
print(f"\n>>> Stage 2: 3-Physics Warm-Start ({tag})...")
t0 = time.time()
res_3p, rho_3p = run_3d_optimization_q2q1(*mesh, n_iter=40, case='3physics',
                                            move=0.075, rho_init=rho_2p)
t_3p = time.time() - t0
np.save(f'results/rho_3d_3p_q2q1_ws_{tag}.npy', rho_3p)
print(f"  3P WS complete: R_th={res_3p['thermal_resistance']:.4f}, dp={res_3p['pressure_drop']:.2e}, "
      f"time={t_3p:.0f}s ({t_3p/60:.0f}min)")

# Evaluate full metrics for both
import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from src.solvers.heat_sink_3d import setup_heat_sink_3d_q2q1, forward_solve_3physics_3d_q2q1

prob = setup_heat_sink_3d_q2q1(*mesh)
phys_params = {
    'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
    'T_in': 300.0, 'q_heat': 5000.0,
    'E0': 200e9, 'E_min': 1e-3, 'nu': 0.3,
    'alpha_th': 12e-6, 'T_ref': 300.0,
    'mu': 1e-3, 'alpha_max': 2.5e4, 'q_brink': 0.1,
    'rho_f': 1000.0, 'cp': 4182.0,
}

m_2p = forward_solve_3physics_3d_q2q1(jnp.array(rho_2p), prob, phys_params)
m_3p = forward_solve_3physics_3d_q2q1(jnp.array(rho_3p), prob, phys_params)

results = {
    f'{tag}_2p_q2q1': {k: float(m_2p[k]) for k in
        ['thermal_resistance', 'compliance', 'max_von_mises', 'pnorm_von_mises', 'pressure_drop']},
    f'{tag}_3p_ws_q2q1': {k: float(m_3p[k]) for k in
        ['thermal_resistance', 'compliance', 'max_von_mises', 'pnorm_von_mises', 'pressure_drop']},
    'timing': {
        '2p_total_s': t_2p,
        '3p_ws_total_s': t_3p,
        '2p_per_iter_s': t_2p / max(res_2p.get('n_iter', 60), 1),
        '3p_per_iter_s': t_3p / max(res_3p.get('n_iter', 40), 1),
    }
}

# Compute deltas
r2 = results[f'{tag}_2p_q2q1']
r3 = results[f'{tag}_3p_ws_q2q1']
print(f"\n{'='*70}")
print(f"RESULTS: {tag} ({n_elem:,} elements, {3*prob['n_vel_nodes']:,} vel DOFs)")
print(f"{'='*70}")
for k in ['thermal_resistance', 'compliance', 'max_von_mises', 'pnorm_von_mises', 'pressure_drop']:
    d = (r3[k] - r2[k]) / r2[k] * 100
    print(f"  {k:25s}: 2P={r2[k]:.4e}  3P_WS={r3[k]:.4e}  delta={d:+.1f}%")

with open(f'results/benchmark_3d_q2q1_{tag}.json', 'w') as f:
    json.dump(results, f, indent=2, default=float)
print(f"\nSaved: results/benchmark_3d_q2q1_{tag}.json")
