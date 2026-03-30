"""Robustness study: warm-start universality across geometry, BC, and parameter variations.

Addresses reviewer concern: "Does warm-start generalize beyond simple rectangular + uniform BC?"
Tests:
  1. L-shaped domain (non-convex geometry)
  2. Asymmetric heat flux (concentrated hot spot)
  3. Volume fraction sweep (0.25, 0.30, 0.40)
  4. Darcy number sweep (2.5e4, 1e5, 2.5e5)
"""
import sys, os, json, time, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.stdout.reconfigure(line_buffering=True)

import jax
import jax.numpy as jnp
import numpy as np
jax.config.update('jax_enable_x64', True)

from src.solvers.heat_sink_solver import setup_heat_sink_problem, forward_solve, objective_3physics
from src.optimization.optimizer import run_topology_optimization

os.makedirs('results', exist_ok=True)

NELX, NELY = 80, 40
N_ITER_2P = 150
N_ITER_3P = 100
VOLFRAC = 0.40
W_FRAC = 0.50  # structural weight fraction (best from main study)


def run_warmstart_single(prob, phys_base, volfrac, label,
                         void_mask=None, n_iter_2p=N_ITER_2P, n_iter_3p=N_ITER_3P):
    """Run 2P → 3P warm-start and return metrics + deltas."""
    n_elem = prob['n_elem']
    nelx, nely = prob['nelx'], prob['nely']

    # Calibrate pressure weight on uniform design
    rho_test = volfrac * jnp.ones(n_elem)
    if void_mask is not None:
        rho_test = rho_test.at[void_mask].set(0.001)
    m0 = forward_solve(rho_test, prob, phys_base)
    R = float(m0['thermal_resistance'])
    w_p = 0.1 * R / max(float(m0['pressure_drop']), 1e-10)

    # === Stage 1: 2-physics ===
    phys_2p = {**phys_base, 'w_pressure': w_p, 'w_compliance': 0.0, 'w_stress': 0.0}
    obj_2p = lambda rho: objective_3physics(rho, prob, phys_2p)

    def apply_void(rho):
        if void_mask is not None:
            return rho.at[void_mask].set(0.001)
        return rho

    print(f"  [{label}] Stage 1: 2P ({n_iter_2p} iter)...", flush=True)
    t0 = time.time()
    rho_2p, _ = run_topology_optimization(
        obj_2p, apply_void(volfrac * jnp.ones(n_elem)), nelx, nely,
        volfrac=volfrac, n_iter=n_iter_2p, filter_radius=1.5, move=0.2,
        beta_init=1.0, beta_max=16.0, beta_interval=40, method='mma',
        post_step_fn=apply_void if void_mask is not None else None)
    rho_2p = apply_void(rho_2p)
    t_2p = time.time() - t0

    m_2p = forward_solve(rho_2p, prob, phys_base)
    R_2p = float(m_2p['thermal_resistance'])
    C_2p = float(m_2p['compliance'])
    S_2p = float(m_2p['pnorm_von_mises'])

    # === Stage 2: 3-physics warm-start ===
    w_c = W_FRAC * R / max(C_2p, 1e-10)
    w_s = W_FRAC * R / max(S_2p, 1e-10)
    phys_3p = {**phys_base, 'w_pressure': w_p, 'w_compliance': w_c, 'w_stress': w_s}
    obj_3p = lambda rho: objective_3physics(rho, prob, phys_3p)

    print(f"  [{label}] Stage 2: 3P WS ({n_iter_3p} iter)...", flush=True)
    t0 = time.time()
    rho_3p, _ = run_topology_optimization(
        obj_3p, rho_2p, nelx, nely,
        volfrac=volfrac, n_iter=n_iter_3p, filter_radius=1.5, move=0.1,
        beta_init=8.0, beta_max=16.0, beta_interval=40, method='mma',
        post_step_fn=apply_void if void_mask is not None else None)
    rho_3p = apply_void(rho_3p)
    t_3p = time.time() - t0

    m_3p = forward_solve(rho_3p, prob, phys_base)
    R_3p = float(m_3p['thermal_resistance'])
    C_3p = float(m_3p['compliance'])
    S_3p = float(m_3p['pnorm_von_mises'])

    d_r = (R_3p - R_2p) / R_2p * 100
    d_c = (C_3p - C_2p) / C_2p * 100
    d_s = (S_3p - S_2p) / S_2p * 100

    print(f"  [{label}] ΔR_th={d_r:+.1f}%, ΔC={d_c:+.1f}%, Δσ={d_s:+.1f}% "
          f"(2P: {t_2p:.0f}s, 3P: {t_3p:.0f}s)", flush=True)

    result = {
        'label': label,
        '2p': {
            'thermal_resistance': R_2p,
            'compliance': C_2p,
            'pnorm_von_mises': S_2p,
            'max_von_mises': float(m_2p['max_von_mises']),
            'pressure_drop': float(m_2p['pressure_drop']),
            'time_s': t_2p,
        },
        '3p_ws': {
            'thermal_resistance': R_3p,
            'compliance': C_3p,
            'pnorm_von_mises': S_3p,
            'max_von_mises': float(m_3p['max_von_mises']),
            'pressure_drop': float(m_3p['pressure_drop']),
            'time_s': t_3p,
        },
        'delta': {
            'thermal_resistance': d_r,
            'compliance': d_c,
            'pnorm_stress': d_s,
        },
    }

    # Save designs
    np.save(f'results/rho_robust_{label}_2p.npy', np.asarray(rho_2p))
    np.save(f'results/rho_robust_{label}_3p.npy', np.asarray(rho_3p))

    return result


def get_phys_base(alpha_max=2.5e4):
    return {
        'mu': 1.0, 'alpha_max': alpha_max, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6,
        'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
    }


# ============================================================
# Experiment 1: L-shaped domain (non-convex)
# ============================================================
def run_lshape():
    print(f"\n{'='*70}")
    print("EXPERIMENT 1: L-Shaped Domain (80x40, upper-right quadrant removed)")
    print(f"{'='*70}")

    prob = setup_heat_sink_problem(NELX, NELY)
    nodes = prob['nodes']
    elements = prob['elements']

    # Compute element centers
    elem_centers_x = jnp.mean(nodes[elements, 0], axis=1)
    elem_centers_y = jnp.mean(nodes[elements, 1], axis=1)

    # Void mask: upper-right quadrant (x > 0.5*lx AND y > 0.5*ly)
    lx, ly = 1.0, 1.0
    void_mask = jnp.where((elem_centers_x > 0.5 * lx) & (elem_centers_y > 0.5 * ly))[0]
    n_void = len(void_mask)
    n_active = prob['n_elem'] - n_void
    print(f"  Total: {prob['n_elem']}, Void: {n_void}, Active: {n_active}")

    # Adjust volfrac: we want 40% of ACTIVE elements to be solid
    vf_adjusted = VOLFRAC * n_active / prob['n_elem']
    print(f"  Adjusted volfrac: {vf_adjusted:.3f} (target 40% of active region)")

    return run_warmstart_single(prob, get_phys_base(), vf_adjusted,
                                 'lshape_80x40', void_mask=void_mask)


# ============================================================
# Experiment 2: Asymmetric heat flux (concentrated hot spot)
# ============================================================
def run_asymmetric_heat():
    print(f"\n{'='*70}")
    print("EXPERIMENT 2: Asymmetric Heat Flux (left 50% gets 2x flux)")
    print(f"{'='*70}")

    prob = setup_heat_sink_problem(NELX, NELY)
    nodes = prob['nodes']

    # Modify heat flux: left half of bottom gets 2x, right half gets 0x
    # Total heat input stays the same
    bottom_sorted = prob['bottom_sorted']
    bottom_x = nodes[bottom_sorted, 0]
    lx = 1.0

    # Weight: 2.0 for x < 0.5*lx, 0.0 for x >= 0.5*lx
    # Then normalize to keep total heat input constant
    heat_weight = jnp.where(bottom_x < 0.5 * lx, 2.0, 0.0)
    # Normalize: sum(weight * trib_len) should equal sum(trib_len)
    total_orig = jnp.sum(prob['trib_len'])
    total_new = jnp.sum(heat_weight * prob['trib_len'])
    heat_weight = heat_weight * total_orig / (total_new + 1e-10)

    # Override trib_len with weighted version
    prob_asym = {**prob, 'trib_len': prob['trib_len'] * heat_weight}

    return run_warmstart_single(prob_asym, get_phys_base(), VOLFRAC,
                                 'asymheat_80x40')


# ============================================================
# Experiment 3: Volume fraction sweep
# ============================================================
def run_volfrac_sweep():
    print(f"\n{'='*70}")
    print("EXPERIMENT 3: Volume Fraction Sweep (0.25, 0.30, 0.40)")
    print(f"{'='*70}")

    results = {}
    for vf in [0.25, 0.30]:  # 0.40 already in main study
        print(f"\n  --- volfrac = {vf} ---")
        prob = setup_heat_sink_problem(NELX, NELY)
        r = run_warmstart_single(prob, get_phys_base(), vf,
                                  f'vf{vf:.2f}_80x40')
        results[f'vf_{vf:.2f}'] = r
    return results


# ============================================================
# Experiment 4: Darcy number sweep
# ============================================================
def run_darcy_sweep():
    print(f"\n{'='*70}")
    print("EXPERIMENT 4: Darcy Number Sweep (alpha_max = 2.5e4, 1e5, 2.5e5)")
    print(f"{'='*70}")

    results = {}
    for alpha in [1e5, 2.5e5]:  # 2.5e4 already in main study
        print(f"\n  --- alpha_max = {alpha:.1e} ---")
        prob = setup_heat_sink_problem(NELX, NELY)
        r = run_warmstart_single(prob, get_phys_base(alpha_max=alpha), VOLFRAC,
                                  f'darcy{alpha:.0e}_80x40')
        results[f'alpha_{alpha:.0e}'] = r
    return results


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    all_results = {}
    total_t0 = time.time()

    # Run all experiments
    all_results['lshape'] = run_lshape()
    all_results['asymmetric_heat'] = run_asymmetric_heat()
    all_results['volfrac_sweep'] = run_volfrac_sweep()
    all_results['darcy_sweep'] = run_darcy_sweep()

    total_time = time.time() - total_t0

    # Save
    with open('results/robustness_study.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    # Summary
    print(f"\n\n{'='*90}")
    print("ROBUSTNESS STUDY SUMMARY")
    print(f"{'='*90}")
    print(f"{'Experiment':<30} {'ΔR_th':>8} {'ΔC':>8} {'Δσ_pn':>8} {'Improves?':>10}")
    print("-" * 70)

    def print_result(label, r):
        d = r['delta']
        improves = d['thermal_resistance'] < 0 and d['compliance'] < 0 and d['pnorm_stress'] < 0
        print(f"{label:<30} {d['thermal_resistance']:>+7.1f}% {d['compliance']:>+7.1f}% "
              f"{d['pnorm_stress']:>+7.1f}% {'YES' if improves else 'NO':>10}")

    print_result("L-shaped domain", all_results['lshape'])
    print_result("Asymmetric heat flux", all_results['asymmetric_heat'])
    for k, r in all_results['volfrac_sweep'].items():
        print_result(f"Volume frac {k}", r)
    for k, r in all_results['darcy_sweep'].items():
        print_result(f"Darcy {k}", r)

    print(f"\nTotal time: {total_time:.0f}s ({total_time/3600:.1f}h)")
    print(f"Saved: results/robustness_study.json")
