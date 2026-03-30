"""Stokes vs Navier-Stokes comparison on optimized heat sink designs.

Implements a Picard (fixed-point) iteration Navier-Stokes-Brinkman solver
on top of the existing Stokes-Brinkman solver. Compares velocity fields and
downstream metrics (thermal resistance, compliance, stress) on the same topology.

Run: cd D:/JM/ResearchManager/diffHeatTO && python -m src.benchmarks.stokes_vs_ns
"""
import sys
import os
import json
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_solver import setup_heat_sink_problem, forward_solve
from src.solvers import sparse_solve


def solve_navier_stokes_picard(prob, phys_params, rho, max_picard=20, tol=1e-4):
    """Solve Navier-Stokes-Brinkman using Picard (fixed-point) iteration.

    Stokes-Brinkman: -mu*nabla^2(u) + nabla(p) + alpha(rho)*u = 0
    N-S-Brinkman:    -mu*nabla^2(u) + rho_f*(u.nabla)u + nabla(p) + alpha(rho)*u = 0

    Picard linearization: add convective term rho_f*(u_k.nabla) to the LHS matrix,
    using velocities from the previous iteration. The system becomes:

      (mu*K + alpha*M + rho_f*u_elem*Ce_x + rho_f*v_elem*Ce_y) @ u_{k+1} = F

    Starts from the Stokes solution (k=0) for fast convergence.
    """
    mu = phys_params.get('mu', 1.0)
    rho_f = phys_params.get('rho_f', 1000.0)
    alpha_max = phys_params.get('alpha_max', 2.5e4)
    q_brink = phys_params.get('q_brink', 0.1)
    u_in = phys_params.get('u_in', 1.0)

    elements = prob['elements']
    n_nodes = prob['nodes'].shape[0]
    n_elem = rho.shape[0]

    # Brinkman penalization
    alpha_e = alpha_max * rho * (1.0 + q_brink) / ((1.0 - rho) + q_brink)

    # Stokes terms (initial solve)
    vel_ke_refs = (prob['Ke_ref'], prob['Me_ref'])
    vel_coeffs = (mu * jnp.ones(n_elem), alpha_e)

    # BCs
    bc_u_vals = u_in * prob['bc_u_vals_template']
    F_u = jnp.zeros(n_nodes)
    F_v = jnp.zeros(n_nodes)

    # Initial guess: Stokes solution
    u_vel = sparse_solve.solve_scalar(
        elements, vel_coeffs, F_u, n_nodes,
        prob['bc_u_dofs'], bc_u_vals, vel_ke_refs)
    v_vel = sparse_solve.solve_scalar(
        elements, vel_coeffs, F_v, n_nodes,
        prob['bc_v_dofs'], prob['bc_v_vals'], vel_ke_refs)

    print(f"  Picard iter 0 (Stokes): |u|_max={float(jnp.max(jnp.abs(u_vel))):.6e}, "
          f"|v|_max={float(jnp.max(jnp.abs(v_vel))):.6e}")

    # Picard iterations: add convective terms to LHS
    n_converged = 0
    for k in range(max_picard):
        u_prev, v_prev = u_vel, v_vel

        # Element-average velocities from previous iteration
        u_elem = jnp.mean(u_vel[elements], axis=1)  # (n_elem,)
        v_elem = jnp.mean(v_vel[elements], axis=1)

        # N-S terms: Stokes terms + convection terms
        ns_ke_refs = (prob['Ke_ref'], prob['Me_ref'], prob['Ce_x_ref'], prob['Ce_y_ref'])
        ns_coeffs = (
            mu * jnp.ones(n_elem),
            alpha_e,
            rho_f * u_elem,
            rho_f * v_elem,
        )

        # Solve for u
        u_vel = sparse_solve.solve_scalar(
            elements, ns_coeffs, F_u, n_nodes,
            prob['bc_u_dofs'], bc_u_vals, ns_ke_refs)

        # Solve for v
        v_vel = sparse_solve.solve_scalar(
            elements, ns_coeffs, F_v, n_nodes,
            prob['bc_v_dofs'], prob['bc_v_vals'], ns_ke_refs)

        # Convergence check
        du = float(jnp.max(jnp.abs(u_vel - u_prev)))
        dv = float(jnp.max(jnp.abs(v_vel - v_prev)))
        change = max(du, dv)
        print(f"  Picard iter {k+1}: max_change = {change:.6e}")

        if change < tol:
            n_converged = k + 1
            print(f"  Converged in {n_converged} iterations")
            break
    else:
        n_converged = max_picard
        print(f"  Did NOT converge in {max_picard} iterations (last change={change:.6e})")

    return u_vel, v_vel, n_converged


def forward_solve_with_velocity(rho, prob, phys_params, u_vel, v_vel):
    """Run thermal + structural solves using pre-computed velocity field.

    This replicates Steps 2-3 of forward_solve but with externally supplied velocities.
    """
    mu = phys_params.get('mu', 1.0)
    alpha_max = phys_params.get('alpha_max', 2.5e4)
    q_brink = phys_params.get('q_brink', 0.1)
    k_fluid = phys_params.get('k_fluid', 0.6)
    k_solid = phys_params.get('k_solid', 200.0)
    p_simp = phys_params.get('p_simp', 3.0)
    rho_f = phys_params.get('rho_f', 1000.0)
    cp_f = phys_params.get('cp', 4182.0)
    E0 = phys_params.get('E0', 200e9)
    nu = phys_params.get('nu', 0.3)
    alpha_th = phys_params.get('alpha_th', 12e-6)
    T_ref = phys_params.get('T_ref', 300.0)
    E_min = phys_params.get('E_min', 1e-3)
    T_in = phys_params.get('T_in', 300.0)
    q_heat = phys_params.get('q_heat', 5000.0)

    nodes = prob['nodes']
    elements = prob['elements']
    n_nodes = nodes.shape[0]
    n_elem = rho.shape[0]

    alpha_e = alpha_max * rho * (1.0 + q_brink) / ((1.0 - rho) + q_brink)

    # ========= THERMAL (Convection-Diffusion) =========
    k_e = k_fluid + (k_solid - k_fluid) * rho**p_simp
    fluid_frac = 1.0 - rho
    u_elem = jnp.mean(u_vel[elements], axis=1)
    v_elem = jnp.mean(v_vel[elements], axis=1)

    # SUPG stabilization
    he = jnp.sqrt(prob['hx']**2 + prob['hy']**2)
    u_mag = jnp.sqrt(u_elem**2 + v_elem**2 + 1e-10)
    Pe = rho_f * cp_f * u_mag * he / (2.0 * k_e + 1e-10)
    art_diff = rho_f * cp_f * u_mag * he / 2.0 * jnp.where(
        Pe > 1, 1 - 1/(Pe+1e-10), 0.0) * fluid_frac

    therm_ke_refs = (prob['Ke_ref'], prob['Ce_x_ref'], prob['Ce_y_ref'])
    therm_coeffs = (
        k_e + art_diff,
        rho_f * cp_f * fluid_frac * u_elem,
        rho_f * cp_f * fluid_frac * v_elem,
    )

    F_T = jnp.zeros(n_nodes)
    F_T = F_T.at[prob['bottom_sorted']].add(q_heat * prob['trib_len'])
    bc_t_vals = T_in * jnp.ones(len(prob['bc_t_dofs']))
    temperature = sparse_solve.solve_scalar(
        elements, therm_coeffs, F_T, n_nodes,
        prob['bc_t_dofs'], bc_t_vals, therm_ke_refs)

    # ========= STRUCTURAL (Elasticity + Thermal Stress) =========
    E_e = E_min + (E0 - E_min) * rho**p_simp
    n_dof = 2 * n_nodes

    dT_elem = jnp.mean(temperature[elements], axis=1) - T_ref
    f_th_coeff = E_e * alpha_th * dT_elem
    f_th_elem = f_th_coeff[:, None] * prob['f_th_ref'][None, :]
    F_S = jnp.zeros(n_dof)
    F_S = F_S.at[prob['dofs_e'].ravel()].add(f_th_elem.ravel())

    disp_flat = sparse_solve.solve_elast(
        prob['dofs_e'], prob['Ke_elast_D'], E_e,
        F_S, n_dof, prob['bc_s_dofs'], prob['bc_s_vals'])

    # Stresses
    q_stress = phys_params.get('q_stress', 0.5)
    E_stress = E_min + (E0 - E_min) * rho**q_stress
    disp_elem = disp_flat[prob['dofs_e']]
    eps_elem = jnp.einsum('ij,nj->ni', prob['B_center'], disp_elem)
    eps_th_elem = alpha_th * dT_elem[:, None] * jnp.array([[1, 1, 0]])
    net_strain = eps_elem - eps_th_elem
    stress_elem = E_stress[:, None] * jnp.einsum('ij,nj->ni', prob['D_unit'], net_strain)

    sx, sy, txy = stress_elem[:, 0], stress_elem[:, 1], stress_elem[:, 2]
    von_mises = jnp.sqrt(sx**2 + sy**2 - sx*sy + 3*txy**2 + 1e-12)

    p_norm_exp = phys_params.get('p_stress_norm', 8.0)
    vm_normalized = von_mises / (jnp.max(von_mises) + 1e-10)
    pnorm_von_mises = jnp.max(von_mises) * (jnp.mean(vm_normalized**p_norm_exp))**(1.0/p_norm_exp)

    T_max = jnp.max(temperature)
    compliance = disp_flat @ F_S

    return {
        'thermal_resistance': float(T_max - T_in),
        'T_max': float(T_max),
        'T_mean': float(jnp.mean(temperature)),
        'pressure_drop': float(jnp.sum(alpha_e * jnp.mean(u_vel[elements]**2, axis=1))),
        'compliance': float(compliance),
        'max_von_mises': float(jnp.max(von_mises)),
        'mean_von_mises': float(jnp.mean(von_mises)),
        'pnorm_von_mises': float(pnorm_von_mises),
        'velocity_u_max': float(jnp.max(jnp.abs(u_vel))),
        'velocity_v_max': float(jnp.max(jnp.abs(v_vel))),
    }


def run_comparison(nelx, nely):
    """Run Stokes vs N-S comparison for a given mesh."""
    print(f"\n{'='*64}")
    print(f"STOKES vs NAVIER-STOKES COMPARISON ({nelx}x{nely} mesh)")
    print(f"{'='*64}")

    # Load density
    density_files = [
        f"results/rho_2p_{nelx}x{nely}_v2.npy",
        f"results/rho_2physics_{nelx}x{nely}.npy",
        f"results/rho_ws_{nelx}x{nely}_2p.npy",
    ]
    rho = None
    rho_file = None
    for f in density_files:
        fpath = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), f)
        if os.path.exists(fpath):
            rho = jnp.array(np.load(fpath))
            rho_file = f
            break

    if rho is None:
        print(f"  No density file found for {nelx}x{nely}. Skipping.")
        return None

    print(f"  Loaded density: {rho_file}")
    print(f"  Volume fraction: {float(jnp.mean(rho)):.4f}")

    # Setup problem
    prob = setup_heat_sink_problem(nelx, nely)

    phys_params = {
        'mu': 1.0,
        'alpha_max': 2.5e4,
        'q_brink': 0.1,
        'k_fluid': 0.6,
        'k_solid': 200.0,
        'p_simp': 3.0,
        'rho_f': 1000.0,
        'cp': 4182.0,
        'E0': 200e9,
        'nu': 0.3,
        'alpha_th': 12e-6,
        'T_ref': 300.0,
        'E_min': 1e-3,
        'u_in': 1.0,
        'T_in': 300.0,
        'q_heat': 5000.0,
        'q_stress': 0.5,
        'p_stress_norm': 8.0,
    }

    # === Stokes forward solve ===
    print("\n--- Stokes-Brinkman solve ---")
    t0 = time.time()
    stokes_metrics_raw = forward_solve(rho, prob, phys_params)
    t_stokes = time.time() - t0
    print(f"  Time: {t_stokes:.3f}s")

    stokes_metrics = {
        'thermal_resistance': float(stokes_metrics_raw['thermal_resistance']),
        'T_max': float(stokes_metrics_raw['T_max']),
        'T_mean': float(stokes_metrics_raw['T_mean']),
        'pressure_drop': float(stokes_metrics_raw['pressure_drop']),
        'compliance': float(stokes_metrics_raw['compliance']),
        'max_von_mises': float(stokes_metrics_raw['max_von_mises']),
        'mean_von_mises': float(stokes_metrics_raw['mean_von_mises']),
        'pnorm_von_mises': float(stokes_metrics_raw['pnorm_von_mises']),
        'velocity_u_max': float(jnp.max(jnp.abs(stokes_metrics_raw['velocity_u']))),
        'velocity_v_max': float(jnp.max(jnp.abs(stokes_metrics_raw['velocity_v']))),
    }

    u_stokes = stokes_metrics_raw['velocity_u']
    v_stokes = stokes_metrics_raw['velocity_v']

    # === Navier-Stokes (Picard) solve ===
    print("\n--- Navier-Stokes-Brinkman (Picard) solve ---")
    t0 = time.time()
    u_ns, v_ns, n_picard = solve_navier_stokes_picard(
        prob, phys_params, rho, max_picard=20, tol=1e-4)
    t_ns_vel = time.time() - t0
    print(f"  Velocity solve time: {t_ns_vel:.3f}s")

    # Compute velocity differences
    u_diff_max = float(jnp.max(jnp.abs(u_ns - u_stokes)))
    v_diff_max = float(jnp.max(jnp.abs(v_ns - v_stokes)))
    u_rel_diff = u_diff_max / (float(jnp.max(jnp.abs(u_stokes))) + 1e-10) * 100
    v_rel_diff = v_diff_max / (float(jnp.max(jnp.abs(v_stokes))) + 1e-10) * 100

    print(f"\n  Velocity difference (Stokes vs N-S):")
    print(f"    |du|_max = {u_diff_max:.6e}  ({u_rel_diff:.2f}%)")
    print(f"    |dv|_max = {v_diff_max:.6e}  ({v_rel_diff:.2f}%)")

    # Run thermal + structural with N-S velocities
    print("\n--- N-S thermal + structural solve ---")
    t0 = time.time()
    ns_metrics = forward_solve_with_velocity(rho, prob, phys_params, u_ns, v_ns)
    t_ns_therm = time.time() - t0
    print(f"  Thermal+structural time: {t_ns_therm:.3f}s")

    ns_metrics['picard_iterations'] = n_picard

    # === Comparison table ===
    print(f"\n{'='*64}")
    print(f"COMPARISON TABLE ({nelx}x{nely})")
    print(f"{'='*64}")
    print(f"{'Metric':<25s} {'Stokes':>12s} {'N-S':>12s} {'Diff':>10s}")
    print(f"{'-'*64}")

    compare_keys = [
        ('velocity_u_max', 'Velocity max (u)'),
        ('velocity_v_max', 'Velocity max (v)'),
        ('thermal_resistance', 'Thermal resistance'),
        ('compliance', 'Compliance'),
        ('pnorm_von_mises', 'P-norm stress'),
        ('max_von_mises', 'Max von Mises'),
        ('pressure_drop', 'Pressure drop'),
    ]

    for key, label in compare_keys:
        s_val = stokes_metrics[key]
        n_val = ns_metrics[key]
        if abs(s_val) > 1e-15:
            pct = (n_val - s_val) / abs(s_val) * 100
            print(f"{label:<25s} {s_val:>12.4e} {n_val:>12.4e} {pct:>+9.2f}%")
        else:
            print(f"{label:<25s} {s_val:>12.4e} {n_val:>12.4e}       N/A")

    print(f"{'-'*64}")
    print(f"{'Picard iterations':<25s} {'':>12s} {n_picard:>12d}")
    print(f"{'Stokes solve time':<25s} {t_stokes:>12.3f}s")
    print(f"{'N-S total time':<25s} {'':>12s} {t_ns_vel + t_ns_therm:>12.3f}s")

    # Reynolds number estimate
    u_max = float(jnp.max(jnp.abs(u_stokes)))
    L = 1.0  # domain length
    Re = phys_params['rho_f'] * u_max * L / phys_params['mu']
    print(f"\n  Estimated Re = rho_f * u_max * L / mu = {Re:.1f}")

    return {
        'mesh': f'{nelx}x{nely}',
        'density_file': rho_file,
        'volume_fraction': float(jnp.mean(rho)),
        'reynolds_number': Re,
        'stokes': stokes_metrics,
        'navier_stokes': ns_metrics,
        'velocity_diff': {
            'u_max_abs': u_diff_max,
            'v_max_abs': v_diff_max,
            'u_max_rel_pct': u_rel_diff,
            'v_max_rel_pct': v_rel_diff,
        },
        'timing': {
            'stokes_total_s': t_stokes,
            'ns_velocity_s': t_ns_vel,
            'ns_thermal_structural_s': t_ns_therm,
        },
    }


def main():
    print("Stokes vs Navier-Stokes-Brinkman Comparison")
    print("=" * 64)
    print("Picard iteration adds inertial terms (rho_f * u.nabla u)")
    print("to the Stokes-Brinkman velocity solve.")
    print()

    results = {}

    # Primary: 80x40
    r = run_comparison(80, 40)
    if r is not None:
        results['80x40'] = r

    # Secondary: 40x20
    r = run_comparison(40, 20)
    if r is not None:
        results['40x20'] = r

    # Save
    if results:
        out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "results", "stokes_vs_ns.json")
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    main()
