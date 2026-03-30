"""Beta ablation control experiment.

Purpose: Distinguish whether warm-start improvements come from 3-physics
structural coupling or merely from the beta-schedule continuation artifact.

Experiment design:
  - Baseline: 2P optimization, 200 iterations, beta 1->16
  - Control:  2P Stage1 (200 iter, beta 1->16) + 2P Stage2 (100 iter, beta 8->16)
              Same beta schedule as warm-start, but NO structural weights (w_struct=0)
  - Warm-start: 2P Stage1 (200 iter, beta 1->16) + 3P Stage2 (100 iter, beta 8->16)
              With structural weights (w_struct>0) -- from existing data

If control improves metrics similar to warm-start -> beta artifact
If control does NOT improve (or improves much less) -> warm-start claim validated
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.stdout.reconfigure(line_buffering=True)
import jax
import jax.numpy as jnp
import numpy as np
jax.config.update('jax_enable_x64', True)

from src.solvers.heat_sink_solver import (
    setup_heat_sink_problem, forward_solve, objective_2physics, objective_3physics
)
from src.optimization.optimizer import run_topology_optimization


def run_beta_ablation(nelx, nely, n_iter_stage1=200, n_iter_stage2=100, volfrac=0.4):
    """Run beta ablation: baseline vs control(2P continuation) vs warm-start(3P)."""
    print(f"\n{'='*70}", flush=True)
    print(f"Beta Ablation: {nelx}x{nely} ({nelx*nely} elements)", flush=True)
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

    # Calibrate pressure weight from uniform density
    rho_test = volfrac * jnp.ones(n_elem)
    m0 = forward_solve(rho_test, prob, phys_base)
    R0 = float(m0['thermal_resistance'])
    w_p = 0.1 * R0 / float(m0['pressure_drop'])

    # ===== STAGE 1: 2P optimization (shared by control and warm-start) =====
    print(f"\n  Stage 1: 2P optimization ({n_iter_stage1} iter, beta 1->16)...", flush=True)
    phys_2p = {**phys_base, 'w_pressure': w_p, 'w_compliance': 0.0, 'w_stress': 0.0}
    obj_2p = lambda rho: objective_3physics(rho, prob, phys_2p)

    t0 = time.time()
    rho_2p, hist_2p = run_topology_optimization(
        obj_2p, volfrac * jnp.ones(n_elem), nelx, nely,
        volfrac=volfrac, n_iter=n_iter_stage1, filter_radius=1.5, move=0.2,
        beta_init=1.0, beta_max=16.0, beta_interval=40, method='mma')
    t_stage1 = time.time() - t0

    # Evaluate baseline (2P after Stage 1)
    m_2p = forward_solve(rho_2p, prob, phys_base)
    R_2p = float(m_2p['thermal_resistance'])
    C_2p = float(m_2p['compliance'])
    S_2p = float(m_2p['pnorm_von_mises'])
    dp_2p = float(m_2p['pressure_drop'])

    result_baseline = {
        'thermal_resistance': R_2p,
        'T_max': float(m_2p['T_max']),
        'compliance': C_2p,
        'max_von_mises': float(m_2p['max_von_mises']),
        'pnorm_von_mises': S_2p,
        'pressure_drop': dp_2p,
        'volume_fraction': float(jnp.mean(rho_2p)),
        'n_iter': len(hist_2p),
        'time_s': t_stage1,
    }
    print(f"    Baseline 2P: R_th={R_2p:.4f}, C={C_2p:.2e}, "
          f"sigma={S_2p:.2e}, dp={dp_2p:.2f}, t={t_stage1:.1f}s", flush=True)

    # ===== STAGE 2a: CONTROL - 2P continuation (same beta, NO structural) =====
    print(f"\n  Stage 2a: CONTROL - 2P continuation ({n_iter_stage2} iter, beta 8->16)...", flush=True)
    # Same 2P objective, no structural weights
    obj_2p_cont = lambda rho: objective_3physics(rho, prob, phys_2p)

    t0 = time.time()
    rho_ctrl, hist_ctrl = run_topology_optimization(
        obj_2p_cont, rho_2p, nelx, nely,
        volfrac=volfrac, n_iter=n_iter_stage2, filter_radius=1.5, move=0.1,
        beta_init=8.0, beta_max=16.0, beta_interval=40, method='mma')
    t_ctrl = time.time() - t0

    m_ctrl = forward_solve(rho_ctrl, prob, phys_base)
    R_ctrl = float(m_ctrl['thermal_resistance'])
    C_ctrl = float(m_ctrl['compliance'])
    S_ctrl = float(m_ctrl['pnorm_von_mises'])
    dp_ctrl = float(m_ctrl['pressure_drop'])

    d_r_ctrl = (R_ctrl - R_2p) / R_2p * 100
    d_c_ctrl = (C_ctrl - C_2p) / C_2p * 100
    d_s_ctrl = (S_ctrl - S_2p) / S_2p * 100
    d_dp_ctrl = (dp_ctrl - dp_2p) / dp_2p * 100

    result_control = {
        'thermal_resistance': R_ctrl,
        'T_max': float(m_ctrl['T_max']),
        'compliance': C_ctrl,
        'max_von_mises': float(m_ctrl['max_von_mises']),
        'pnorm_von_mises': S_ctrl,
        'pressure_drop': dp_ctrl,
        'volume_fraction': float(jnp.mean(rho_ctrl)),
        'n_iter': len(hist_ctrl),
        'time_s': t_ctrl,
        'change_thermal_resistance': d_r_ctrl,
        'change_compliance': d_c_ctrl,
        'change_pnorm_stress': d_s_ctrl,
        'change_pressure_drop': d_dp_ctrl,
    }
    print(f"    Control 2P-cont: R_th={R_ctrl:.4f}({d_r_ctrl:+.2f}%), "
          f"C={C_ctrl:.2e}({d_c_ctrl:+.2f}%), sigma={S_ctrl:.2e}({d_s_ctrl:+.2f}%), "
          f"dp={dp_ctrl:.2f}({d_dp_ctrl:+.2f}%), t={t_ctrl:.1f}s", flush=True)

    # ===== STAGE 2b: WARM-START - 3P with structural weights =====
    # Use w_frac=0.10 as the representative comparison (matches paper Table 2)
    results_3p = {}
    for w_frac in [0.10]:
        w_c = w_frac * R0 / max(C_2p, 1e-10)
        w_s = w_frac * R0 / max(S_2p, 1e-10)
        phys_3p = {**phys_base, 'w_pressure': w_p,
                   'w_compliance': w_c, 'w_stress': w_s}
        obj_3p = lambda rho, p=phys_3p: objective_3physics(rho, prob, p)

        print(f"\n  Stage 2b: WARM-START 3P (w_frac={w_frac}, {n_iter_stage2} iter, beta 8->16)...", flush=True)
        t0 = time.time()
        rho_3p, hist_3p = run_topology_optimization(
            obj_3p, rho_2p, nelx, nely,
            volfrac=volfrac, n_iter=n_iter_stage2, filter_radius=1.5, move=0.1,
            beta_init=8.0, beta_max=16.0, beta_interval=40, method='mma')
        t_3p = time.time() - t0

        m_3p = forward_solve(rho_3p, prob, phys_base)
        R_3p = float(m_3p['thermal_resistance'])
        C_3p = float(m_3p['compliance'])
        S_3p = float(m_3p['pnorm_von_mises'])
        dp_3p = float(m_3p['pressure_drop'])

        d_r_3p = (R_3p - R_2p) / R_2p * 100
        d_c_3p = (C_3p - C_2p) / C_2p * 100
        d_s_3p = (S_3p - S_2p) / S_2p * 100
        d_dp_3p = (dp_3p - dp_2p) / dp_2p * 100

        result_3p = {
            'w_frac': w_frac,
            'w_compliance': float(w_c),
            'w_stress': float(w_s),
            'thermal_resistance': R_3p,
            'T_max': float(m_3p['T_max']),
            'compliance': C_3p,
            'max_von_mises': float(m_3p['max_von_mises']),
            'pnorm_von_mises': S_3p,
            'pressure_drop': dp_3p,
            'volume_fraction': float(jnp.mean(rho_3p)),
            'n_iter': len(hist_3p),
            'time_s': t_3p,
            'change_thermal_resistance': d_r_3p,
            'change_compliance': d_c_3p,
            'change_pnorm_stress': d_s_3p,
            'change_pressure_drop': d_dp_3p,
        }
        results_3p[f'w{w_frac:.2f}'] = result_3p

        print(f"    Warm-start 3P: R_th={R_3p:.4f}({d_r_3p:+.2f}%), "
              f"C={C_3p:.2e}({d_c_3p:+.2f}%), sigma={S_3p:.2e}({d_s_3p:+.2f}%), "
              f"dp={dp_3p:.2f}({d_dp_3p:+.2f}%), t={t_3p:.1f}s", flush=True)

    # ===== COMPARISON SUMMARY =====
    print(f"\n  {'='*60}", flush=True)
    print(f"  COMPARISON for {nelx}x{nely}:", flush=True)
    print(f"  {'Metric':<25} {'Baseline':>12} {'Control':>12} {'Warm-start':>12}", flush=True)
    print(f"  {'-'*60}", flush=True)

    ws = results_3p['w0.10']
    for metric, label in [
        ('thermal_resistance', 'R_th'),
        ('compliance', 'Compliance'),
        ('pnorm_von_mises', 'P-norm stress'),
        ('pressure_drop', 'Pressure drop'),
    ]:
        b = result_baseline[metric]
        c = result_control[metric]
        w = ws[metric]
        print(f"  {label:<25} {b:>12.4f} {c:>12.4f} {w:>12.4f}", flush=True)

    print(f"  {'-'*60}", flush=True)
    print(f"  {'Change vs baseline (%)':<25}", flush=True)
    for metric in ['change_thermal_resistance', 'change_compliance', 'change_pnorm_stress', 'change_pressure_drop']:
        label = metric.replace('change_', '')
        c = result_control[metric]
        w = ws[metric]
        print(f"  {label:<25} {'---':>12} {c:>+11.2f}% {w:>+11.2f}%", flush=True)

    # Key diagnostic
    r_ratio = abs(d_r_ctrl / d_r_3p) * 100 if abs(d_r_3p) > 0.01 else float('inf')
    c_ratio = abs(d_c_ctrl / d_c_3p) * 100 if abs(d_c_3p) > 0.01 else float('inf')
    s_ratio = abs(d_s_ctrl / d_s_3p) * 100 if abs(d_s_3p) > 0.01 else float('inf')

    print(f"\n  DIAGNOSTIC: Control improvement as % of warm-start improvement:", flush=True)
    print(f"    R_th:      {r_ratio:.1f}% of warm-start effect", flush=True)
    print(f"    Compliance: {c_ratio:.1f}% of warm-start effect", flush=True)
    print(f"    Stress:    {s_ratio:.1f}% of warm-start effect", flush=True)

    if r_ratio < 30 and c_ratio < 30:
        verdict = "VALIDATED: Warm-start improvement is primarily from 3-physics coupling, not beta artifact"
    elif r_ratio > 70:
        verdict = "ARTIFACT: Warm-start improvement is primarily from beta continuation"
    else:
        verdict = "MIXED: Partial beta artifact, partial structural coupling effect"

    print(f"\n  VERDICT: {verdict}", flush=True)

    return {
        'baseline_2p': result_baseline,
        'control_2p_continuation': result_control,
        '3p_warmstart': results_3p,
        'diagnostic': {
            'control_r_ratio_pct': r_ratio,
            'control_c_ratio_pct': c_ratio,
            'control_s_ratio_pct': s_ratio,
            'verdict': verdict,
        }
    }


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)

    all_results = {}
    # Primary mesh: 80x40 (required)
    # Also run 60x30 and 100x50 for robustness
    for nelx, nely in [(60, 30), (80, 40), (100, 50)]:
        result = run_beta_ablation(nelx, nely)
        all_results[f'{nelx}x{nely}'] = result

    with open('results/beta_ablation_control.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    # Final summary
    print("\n\n" + "="*90, flush=True)
    print("BETA ABLATION SUMMARY", flush=True)
    print("="*90, flush=True)
    print(f"{'Mesh':<10} {'Case':<20} {'R_th':>10} {'dR%':>8} "
          f"{'Compl':>12} {'dC%':>8} {'Stress':>12} {'dS%':>8}", flush=True)
    print("-"*90, flush=True)

    for mesh, data in all_results.items():
        b = data['baseline_2p']
        c = data['control_2p_continuation']
        w = data['3p_warmstart']['w0.10']
        d = data['diagnostic']

        print(f"{mesh:<10} {'Baseline 2P':<20} {b['thermal_resistance']:>10.4f} {'---':>8} "
              f"{b['compliance']:>12.2e} {'---':>8} "
              f"{b['pnorm_von_mises']:>12.2e} {'---':>8}", flush=True)
        print(f"{'':10} {'Control 2P-cont':<20} {c['thermal_resistance']:>10.4f} "
              f"{c['change_thermal_resistance']:>+7.2f}% "
              f"{c['compliance']:>12.2e} {c['change_compliance']:>+7.2f}% "
              f"{c['pnorm_von_mises']:>12.2e} {c['change_pnorm_stress']:>+7.2f}%", flush=True)
        print(f"{'':10} {'Warm-start 3P':<20} {w['thermal_resistance']:>10.4f} "
              f"{w['change_thermal_resistance']:>+7.2f}% "
              f"{w['compliance']:>12.2e} {w['change_compliance']:>+7.2f}% "
              f"{w['pnorm_von_mises']:>12.2e} {w['change_pnorm_stress']:>+7.2f}%", flush=True)
        print(f"{'':10} {'Ctrl/WS ratio':<20} {d['control_r_ratio_pct']:>10.1f}% "
              f"{'':>8} {d['control_c_ratio_pct']:>12.1f}% "
              f"{'':>8} {d['control_s_ratio_pct']:>12.1f}%", flush=True)
        print(f"{'':10} VERDICT: {d['verdict']}", flush=True)
        print("-"*90, flush=True)

    print("\nResults saved to results/beta_ablation_control.json", flush=True)
