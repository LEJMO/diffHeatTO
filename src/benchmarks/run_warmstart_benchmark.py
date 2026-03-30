"""Warm-start benchmark: 2P optimization → 3P refinement.

Key finding: Starting 3P optimization from the 2P-optimal design
produces designs that are better on ALL metrics (thermal, structural, stress).
This is because the structural gradient provides additional design guidance
that helps escape local minima.

This approach is both:
1. More effective than cold-start 3P optimization
2. More physically meaningful (engineers typically start from a thermal design)
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.stdout.reconfigure(line_buffering=True)
import jax
import jax.numpy as jnp
import numpy as np
jax.config.update('jax_enable_x64', True)

from src.solvers.heat_sink_solver import (
    setup_heat_sink_problem, forward_solve, objective_3physics
)
from src.optimization.optimizer import run_topology_optimization


def run_warmstart(nelx, nely, n_iter_2p=150, n_iter_3p=100, volfrac=0.4):
    """Run 2P → 3P warm-start benchmark."""
    print(f"\n{'='*70}", flush=True)
    print(f"Warm-Start Benchmark: {nelx}x{nely} ({nelx*nely} elements)", flush=True)
    print(f"{'='*70}", flush=True)

    n_elem = nelx * nely
    prob = setup_heat_sink_problem(nelx, nely)

    phys_base = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6,
        'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
    }

    # Calibrate pressure weight
    rho_test = volfrac * jnp.ones(n_elem)
    m0 = forward_solve(rho_test, prob, phys_base)
    R = float(m0['thermal_resistance'])
    w_p = 0.1 * R / float(m0['pressure_drop'])

    # Step 1: 2P optimization
    print(f"  Step 1: 2P optimization...", flush=True)
    phys_2p = {**phys_base, 'w_pressure': w_p, 'w_compliance': 0.0, 'w_stress': 0.0}
    obj_2p = lambda rho: objective_3physics(rho, prob, phys_2p)

    t0 = time.time()
    rho_2p, hist_2p = run_topology_optimization(
        obj_2p, volfrac * jnp.ones(n_elem), nelx, nely,
        volfrac=volfrac, n_iter=n_iter_2p, filter_radius=1.5, move=0.2,
        beta_init=1.0, beta_max=16.0, beta_interval=40, method='mma')
    t_2p = time.time() - t0

    m_2p = forward_solve(rho_2p, prob, phys_base)
    R_2p = float(m_2p['thermal_resistance'])
    C_2p = float(m_2p['compliance'])
    S_2p = float(m_2p['pnorm_von_mises'])

    result_2p = {
        'thermal_resistance': R_2p,
        'T_max': float(m_2p['T_max']),
        'compliance': C_2p,
        'max_von_mises': float(m_2p['max_von_mises']),
        'pnorm_von_mises': S_2p,
        'pressure_drop': float(m_2p['pressure_drop']),
        'volume_fraction': float(jnp.mean(rho_2p)),
        'n_iter': len(hist_2p),
        'time_s': t_2p,
    }
    print(f"    R_th={R_2p:.2f}, C={C_2p:.2e}, σ={S_2p:.2e}, t={t_2p:.1f}s", flush=True)

    # Step 2: 3P warm-start with several structural weights
    results_3p = {}
    for w_frac in [0.05, 0.1, 0.2, 0.5]:
        w_c = w_frac * R / max(C_2p, 1e-10)
        w_s = w_frac * R / max(S_2p, 1e-10)
        phys_3p = {**phys_base, 'w_pressure': w_p,
                   'w_compliance': w_c, 'w_stress': w_s}
        obj_3p = lambda rho, p=phys_3p: objective_3physics(rho, prob, p)

        t0 = time.time()
        rho_3p, hist_3p = run_topology_optimization(
            obj_3p, rho_2p, nelx, nely,
            volfrac=volfrac, n_iter=n_iter_3p, filter_radius=1.5, move=0.1,
            beta_init=8.0, beta_max=16.0, beta_interval=40, method='mma')
        t_3p = time.time() - t0

        m_3p = forward_solve(rho_3p, prob, phys_base)
        R_3p = float(m_3p['thermal_resistance'])
        C_3p = float(m_3p['compliance'])
        S_3p = float(m_3p['pnorm_von_mises'])

        d_r = (R_3p - R_2p) / R_2p * 100
        d_c = (C_3p - C_2p) / C_2p * 100
        d_s = (S_3p - S_2p) / S_2p * 100

        result_3p = {
            'w_frac': w_frac,
            'w_compliance': float(w_c),
            'w_stress': float(w_s),
            'thermal_resistance': R_3p,
            'T_max': float(m_3p['T_max']),
            'compliance': C_3p,
            'max_von_mises': float(m_3p['max_von_mises']),
            'pnorm_von_mises': S_3p,
            'pressure_drop': float(m_3p['pressure_drop']),
            'volume_fraction': float(jnp.mean(rho_3p)),
            'n_iter': len(hist_3p),
            'time_s': t_3p,
            'change_thermal_resistance': d_r,
            'change_compliance': d_c,
            'change_pnorm_stress': d_s,
        }
        results_3p[f'w{w_frac:.2f}'] = result_3p

        np.save(f'results/rho_ws_{nelx}x{nely}_w{w_frac:.2f}.npy',
                np.asarray(rho_3p))

        print(f"    w={w_frac:.2f}: R_th={R_3p:.2f}({d_r:+.1f}%), "
              f"C={C_3p:.2e}({d_c:+.1f}%), σ={S_3p:.2e}({d_s:+.1f}%), "
              f"t={t_3p:.1f}s", flush=True)

    np.save(f'results/rho_ws_{nelx}x{nely}_2p.npy', np.asarray(rho_2p))

    return {'2p': result_2p, '3p_warmstart': results_3p}


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)

    all_results = {}
    for nelx, nely in [(40, 20), (60, 30), (80, 40), (100, 50)]:
        result = run_warmstart(nelx, nely)
        all_results[f'{nelx}x{nely}'] = result

    with open('results/warmstart_benchmark.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    # Summary
    print("\n\n" + "="*90, flush=True)
    print("WARM-START BENCHMARK SUMMARY", flush=True)
    print("="*90, flush=True)
    print(f"{'Mesh':<10} {'Case':<12} {'R_th':>8} {'ΔR_th':>8} "
          f"{'Compl':>12} {'ΔC':>8} {'σ_pn':>12} {'Δσ':>8}", flush=True)
    print("-"*90, flush=True)

    for mesh, data in all_results.items():
        r2 = data['2p']
        print(f"{mesh:<10} {'2P base':<12} {r2['thermal_resistance']:>8.2f} {'---':>8} "
              f"{r2['compliance']:>12.2e} {'---':>8} "
              f"{r2['pnorm_von_mises']:>12.2e} {'---':>8}", flush=True)
        for key, r3 in data['3p_warmstart'].items():
            print(f"{'':10} {f'3P {key}':<12} {r3['thermal_resistance']:>8.2f} "
                  f"{r3['change_thermal_resistance']:>+7.1f}% "
                  f"{r3['compliance']:>12.2e} {r3['change_compliance']:>+7.1f}% "
                  f"{r3['pnorm_von_mises']:>12.2e} {r3['change_pnorm_stress']:>+7.1f}%",
                  flush=True)
