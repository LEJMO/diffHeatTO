"""3D ablation control experiment.

Purpose: Determine whether warm-start improvements in 3D come from
3-physics structural coupling or merely from additional optimization iterations.

Key difference from 2D ablation:
  The 3D solver uses density filter only (NO Heaviside/beta continuation).
  This is therefore a cleaner experiment: no beta confounding.
  Tests whether switching from 2P to 3P genuinely improves design,
  or continuing 2P optimization achieves the same.

Design (per mesh):
  Stage 1 (shared):     2P optimization, N1 iters, move=0.15
  Stage 2a (control):   2P continuation, N2 iters, move=0.075, from rho_2p
  Stage 2b (warmstart): 3P optimization, N2 iters, move=0.075, from rho_2p

Diagnostic:
  control_r_ratio < 30%  -> VALIDATED (3P coupling dominates)
  control_r_ratio > 70%  -> ARTIFACT (extra iterations dominate)
  30-70%                 -> MIXED

Meshes:
  15x15x8  (1,800 elem)  - H8 solver
  20x20x10 (4,000 elem)  - H8 solver
  30x30x15 (13,500 elem) - Q2-Q1 Taylor-Hood solver
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.stdout.reconfigure(line_buffering=True)

import jax
import jax.numpy as jnp
import numpy as np
jax.config.update('jax_enable_x64', True)

from src.benchmarks.run_3d_optimization import (
    run_3d_optimization,
    run_3d_optimization_q2q1,
)
from src.solvers.heat_sink_3d import (
    setup_heat_sink_3d, forward_solve_3physics_3d,
    setup_heat_sink_3d_q2q1, forward_solve_3physics_3d_q2q1,
)

PHYS_PARAMS = {
    'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
    'T_in': 300.0, 'q_heat': 5000.0,
    'E0': 200e9, 'E_min': 1e-3, 'nu': 0.3,
    'alpha_th': 12e-6, 'T_ref': 300.0,
    'mu': 1e-3, 'alpha_max': 2.5e4, 'q_brink': 0.1,
    'rho_f': 1000.0, 'cp': 4182.0,
}


def evaluate_metrics(rho, mesh, solver='h8'):
    """Evaluate all 3-physics metrics for a given design."""
    nelx, nely, nelz = mesh
    phys = dict(PHYS_PARAMS)
    if solver == 'q2q1':
        prob = setup_heat_sink_3d_q2q1(nelx, nely, nelz)
        m = forward_solve_3physics_3d_q2q1(jnp.array(rho), prob, phys)
    else:
        prob = setup_heat_sink_3d(nelx, nely, nelz)
        m = forward_solve_3physics_3d(jnp.array(rho), prob, phys)
    return {
        'thermal_resistance': float(m['thermal_resistance']),
        'compliance': float(m['compliance']),
        'pnorm_von_mises': float(m['pnorm_von_mises']),
        'max_von_mises': float(m['max_von_mises']),
        'pressure_drop': float(m['pressure_drop']),
        'volume_fraction': float(jnp.mean(jnp.array(rho))),
    }


def try_load_rho(filepath):
    """Try loading saved density field. Returns None if not found."""
    if os.path.exists(filepath):
        print(f"  [LOAD] {filepath}")
        return np.load(filepath)
    return None


def run_3d_ablation(mesh, n_iter_s1=60, n_iter_s2=40, volfrac=0.4,
                    move_s1=0.15, solver='h8'):
    """Run 3D ablation for a single mesh size.

    Returns dict with baseline, control, warmstart metrics and diagnostic.
    """
    nelx, nely, nelz = mesh
    tag = f'{nelx}x{nely}x{nelz}'
    n_elem = nelx * nely * nelz
    move_s2 = move_s1 * 0.5

    opt_fn = run_3d_optimization_q2q1 if solver == 'q2q1' else run_3d_optimization

    print(f"\n{'='*70}")
    print(f"3D ABLATION: {tag} ({n_elem:,} elements, solver={solver})")
    print(f"  Stage 1: 2P, {n_iter_s1} iter, move={move_s1}")
    print(f"  Stage 2: {n_iter_s2} iter, move={move_s2}")
    print(f"{'='*70}")

    # ===== STAGE 1: 2P optimization (shared baseline) =====
    # Try loading from existing experiment files first
    if solver == 'q2q1':
        load_paths = [
            f'results/rho_3d_2p_q2q1_{tag}.npy',
            f'results/rho_3d_ablation_s1_{tag}_q2q1.npy',
        ]
    else:
        load_paths = [
            f'results/rho_3d_2physics_{tag}.npy',
            f'results/rho_3d_ablation_s1_{tag}.npy',
        ]

    rho_2p = None
    for path in load_paths:
        rho_2p = try_load_rho(path)
        if rho_2p is not None:
            break

    if rho_2p is None:
        print(f"\n  Stage 1: 2P optimization ({n_iter_s1} iter)...", flush=True)
        t0 = time.time()
        res_s1, rho_2p = opt_fn(nelx, nely, nelz, n_iter=n_iter_s1,
                                 volfrac=volfrac, case='2physics', move=move_s1)
        t1 = time.time() - t0
        save_path = f'results/rho_3d_ablation_s1_{tag}{"_q2q1" if solver=="q2q1" else ""}.npy'
        np.save(save_path, rho_2p)
        print(f"  Stage 1 done ({t1:.0f}s). Saved to {save_path}", flush=True)

    # Baseline metrics
    print("\n  Evaluating baseline (Stage 1) metrics...", flush=True)
    baseline = evaluate_metrics(rho_2p, mesh, solver)
    baseline['stage'] = 'baseline_2p'
    print(f"  Baseline: R_th={baseline['thermal_resistance']:.4f}, "
          f"C={baseline['compliance']:.2e}, "
          f"sigma={baseline['pnorm_von_mises']:.2e}, "
          f"dp={baseline['pressure_drop']:.2e}", flush=True)

    # ===== STAGE 2a: CONTROL — 2P continuation =====
    print(f"\n  Stage 2a: CONTROL (2P continuation, {n_iter_s2} iter, "
          f"move={move_s2})...", flush=True)
    t0 = time.time()
    res_ctrl, rho_ctrl = opt_fn(nelx, nely, nelz, n_iter=n_iter_s2,
                                 volfrac=volfrac, case='2physics',
                                 move=move_s2, rho_init=rho_2p)
    t_ctrl = time.time() - t0

    print(f"\n  Evaluating control metrics...", flush=True)
    ctrl = evaluate_metrics(rho_ctrl, mesh, solver)
    ctrl['time_s'] = t_ctrl
    ctrl['n_iter'] = res_ctrl.get('n_iter', n_iter_s2)

    # ===== STAGE 2b: WARM-START — 3P =====
    # Try loading existing warm-start result
    if solver == 'q2q1':
        ws_load = f'results/rho_3d_3p_q2q1_ws_{tag}.npy'
    else:
        ws_load = f'results/rho_3d_3physics_ws_{tag}.npy'

    rho_ws = try_load_rho(ws_load)
    if rho_ws is not None:
        t_ws = 0.0
        n_iter_ws = n_iter_s2
        print(f"  Loaded existing warm-start result. Evaluating metrics...", flush=True)
    else:
        print(f"\n  Stage 2b: WARM-START (3P, {n_iter_s2} iter, "
              f"move={move_s2})...", flush=True)
        t0 = time.time()
        res_ws, rho_ws = opt_fn(nelx, nely, nelz, n_iter=n_iter_s2,
                                 volfrac=volfrac, case='3physics',
                                 move=move_s2, rho_init=rho_2p)
        t_ws = time.time() - t0
        n_iter_ws = res_ws.get('n_iter', n_iter_s2)

    ws = evaluate_metrics(rho_ws, mesh, solver)
    ws['time_s'] = t_ws
    ws['n_iter'] = n_iter_ws

    # ===== COMPUTE CHANGES vs BASELINE =====
    for d in [ctrl, ws]:
        for key in ['thermal_resistance', 'compliance', 'pnorm_von_mises', 'pressure_drop']:
            b = baseline[key]
            v = d[key]
            d[f'change_{key}'] = (v - b) / abs(b) * 100 if abs(b) > 1e-10 else 0.0

    # ===== DIAGNOSTIC =====
    d_r_ctrl = ctrl['change_thermal_resistance']
    d_r_ws = ws['change_thermal_resistance']
    d_c_ctrl = ctrl['change_compliance']
    d_c_ws = ws['change_compliance']
    d_s_ctrl = ctrl['change_pnorm_von_mises']
    d_s_ws = ws['change_pnorm_von_mises']

    r_ratio = abs(d_r_ctrl / d_r_ws) * 100 if abs(d_r_ws) > 0.01 else float('inf')
    c_ratio = abs(d_c_ctrl / d_c_ws) * 100 if abs(d_c_ws) > 0.01 else float('inf')
    s_ratio = abs(d_s_ctrl / d_s_ws) * 100 if abs(d_s_ws) > 0.01 else float('inf')

    if r_ratio < 30:
        verdict = "VALIDATED: 3-physics coupling effect dominates"
    elif r_ratio > 70:
        verdict = "ITERATION ARTIFACT: Additional iterations dominate"
    else:
        verdict = "MIXED: Partial coupling, partial iteration effect"

    # ===== PRINT COMPARISON =====
    print(f"\n  {'='*65}")
    print(f"  COMPARISON for {tag} (solver={solver}):")
    print(f"  {'Metric':<22} {'Baseline':>12} {'Control':>12} {'WarmStart':>12}")
    print(f"  {'-'*65}")
    for key, label in [
        ('thermal_resistance', 'R_th'),
        ('compliance', 'Compliance'),
        ('pnorm_von_mises', 'P-norm stress'),
        ('pressure_drop', 'Pressure drop'),
        ('volume_fraction', 'Volume frac'),
    ]:
        print(f"  {label:<22} {baseline[key]:>12.4f} {ctrl[key]:>12.4f} {ws[key]:>12.4f}")

    print(f"\n  Changes vs baseline (%):")
    for key, label in [
        ('change_thermal_resistance', 'R_th'),
        ('change_compliance', 'Compliance'),
        ('change_pnorm_von_mises', 'Stress'),
        ('change_pressure_drop', 'Pressure drop'),
    ]:
        print(f"  {label:<22} {'---':>12} {ctrl[key]:>+11.2f}% {ws[key]:>+11.2f}%")

    print(f"\n  DIAGNOSTIC:")
    print(f"    Ctrl/WS ratio (R_th):      {r_ratio:.1f}%")
    print(f"    Ctrl/WS ratio (Compliance): {c_ratio:.1f}%")
    print(f"    Ctrl/WS ratio (Stress):     {s_ratio:.1f}%")
    print(f"  VERDICT: {verdict}", flush=True)

    return {
        'mesh': tag,
        'solver': solver,
        'n_elem': n_elem,
        'n_iter_stage1': n_iter_s1,
        'n_iter_stage2': n_iter_s2,
        'note': '3D uses density filter only (no Heaviside beta continuation)',
        'baseline_2p': baseline,
        'control_2p_continuation': ctrl,
        'warmstart_3p': ws,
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
    t_total = time.time()

    # ===== H8 meshes (smaller, faster) =====
    for mesh in [(15, 15, 8), (20, 20, 10)]:
        tag = f'{mesh[0]}x{mesh[1]}x{mesh[2]}'
        result = run_3d_ablation(mesh, n_iter_s1=60, n_iter_s2=40, solver='h8')
        all_results[tag] = result

    # ===== Q2-Q1 mesh (30x30x15, main result) =====
    result = run_3d_ablation((30, 30, 15), n_iter_s1=60, n_iter_s2=40, solver='q2q1')
    all_results['30x30x15'] = result

    # ===== Save =====
    with open('results/beta_ablation_3d.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    elapsed_total = time.time() - t_total

    # ===== FINAL SUMMARY =====
    print("\n\n" + "=" * 95)
    print("3D ABLATION SUMMARY (no beta continuation -- tests pure 3P coupling effect)")
    print("=" * 95)
    print(f"{'Mesh':<12} {'Case':<20} {'R_th':>10} {'dR%':>8} "
          f"{'Compl':>12} {'dC%':>8} {'Stress':>12} {'dS%':>8}")
    print("-" * 95)

    for tag, data in all_results.items():
        b = data['baseline_2p']
        c = data['control_2p_continuation']
        w = data['warmstart_3p']
        d = data['diagnostic']

        print(f"{tag:<12} {'Baseline 2P':<20} "
              f"{b['thermal_resistance']:>10.4f} {'---':>8} "
              f"{b['compliance']:>12.2e} {'---':>8} "
              f"{b['pnorm_von_mises']:>12.2e} {'---':>8}")
        print(f"{'':12} {'Control 2P-cont':<20} "
              f"{c['thermal_resistance']:>10.4f} "
              f"{c['change_thermal_resistance']:>+7.2f}% "
              f"{c['compliance']:>12.2e} "
              f"{c['change_compliance']:>+7.2f}% "
              f"{c['pnorm_von_mises']:>12.2e} "
              f"{c['change_pnorm_von_mises']:>+7.2f}%")
        print(f"{'':12} {'Warm-start 3P':<20} "
              f"{w['thermal_resistance']:>10.4f} "
              f"{w['change_thermal_resistance']:>+7.2f}% "
              f"{w['compliance']:>12.2e} "
              f"{w['change_compliance']:>+7.2f}% "
              f"{w['pnorm_von_mises']:>12.2e} "
              f"{w['change_pnorm_von_mises']:>+7.2f}%")
        print(f"{'':12} {'Ctrl/WS ratio':<20} "
              f"{d['control_r_ratio_pct']:>10.1f}% {'':>8} "
              f"{d['control_c_ratio_pct']:>12.1f}% {'':>8} "
              f"{d['control_s_ratio_pct']:>12.1f}%")
        print(f"{'':12} VERDICT: {d['verdict']}")
        print("-" * 95)

    print(f"\nTotal time: {elapsed_total:.0f}s ({elapsed_total/3600:.1f}h)")
    print("Results saved to results/beta_ablation_3d.json")
