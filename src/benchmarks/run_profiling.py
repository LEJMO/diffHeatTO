"""Per-component solver profiling benchmark.

Measures wall-clock time breakdown for a single forward+gradient+update
iteration of the multi-physics topology optimization pipeline.

Components timed:
  1. Stokes (fluid) solve          - 2 scalar solves (u, v)
  2. Heat (thermal) solve          - 1 scalar solve
  3. Elasticity (structural) solve - 1 elasticity solve + stress post-proc
  4. AD backward pass              - adjoint solves through custom_vjp
  5. Optimization step             - density filter + Heaviside + MMA update

Uses the integrated heat_sink_solver.forward_solve path (sparse_solve backend)
and the optimizer.py filter/projection/MMA-update path.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.stdout.reconfigure(line_buffering=True)

import jax
import jax.numpy as jnp
import numpy as np
jax.config.update('jax_enable_x64', True)

from src.solvers import sparse_solve, fem
from src.solvers.heat_sink_solver import setup_heat_sink_problem
from src.optimization.filters import density_filter, heaviside_projection
from src.optimization.optimizer import mma_like_update


# ---------------------------------------------------------------------------
# Instrumented forward solve -- identical to heat_sink_solver.forward_solve
# but returns per-stage timings.
# ---------------------------------------------------------------------------

def _block(x):
    """Ensure JAX computation is complete (CPU backend: arrays backed by numpy)."""
    if hasattr(x, 'block_until_ready'):
        x.block_until_ready()
    return x


def timed_forward_solve(rho, prob, phys_params):
    """forward_solve with per-physics wall-clock timing."""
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
    u_in = phys_params.get('u_in', 1.0)
    T_in = phys_params.get('T_in', 300.0)
    q_heat = phys_params.get('q_heat', 5000.0)

    nodes = prob['nodes']
    elements = prob['elements']
    n_nodes = nodes.shape[0]
    n_elem = rho.shape[0]
    inlet = prob['inlet']
    outlet = prob['outlet']
    bottom_sorted = prob['bottom_sorted']
    trib_len = prob['trib_len']

    # ========= STEP 1: FLUID (Stokes-Brinkman) =========
    t0 = time.perf_counter()
    alpha_e = alpha_max * rho * (1.0 + q_brink) / ((1.0 - rho) + q_brink)
    vel_ke_refs = (prob['Ke_ref'], prob['Me_ref'])
    vel_coeffs = (mu * jnp.ones(n_elem), alpha_e)

    F_u = jnp.zeros(n_nodes)
    bc_u_vals = u_in * prob['bc_u_vals_template']
    u_vel = sparse_solve.solve_scalar(
        elements, vel_coeffs, F_u, n_nodes,
        prob['bc_u_dofs'], bc_u_vals, vel_ke_refs)
    _block(u_vel)

    F_v = jnp.zeros(n_nodes)
    v_vel = sparse_solve.solve_scalar(
        elements, vel_coeffs, F_v, n_nodes,
        prob['bc_v_dofs'], prob['bc_v_vals'], vel_ke_refs)
    _block(v_vel)
    t_stokes = time.perf_counter() - t0

    # ========= STEP 2: THERMAL (Convection-Diffusion) =========
    t0 = time.perf_counter()
    k_e = k_fluid + (k_solid - k_fluid) * rho**p_simp
    fluid_frac = 1.0 - rho
    u_elem = jnp.mean(u_vel[elements], axis=1)
    v_elem = jnp.mean(v_vel[elements], axis=1)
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
    F_T = F_T.at[bottom_sorted].add(q_heat * trib_len)
    bc_t_vals = T_in * jnp.ones(len(prob['bc_t_dofs']))
    temperature = sparse_solve.solve_scalar(
        elements, therm_coeffs, F_T, n_nodes,
        prob['bc_t_dofs'], bc_t_vals, therm_ke_refs)
    _block(temperature)
    t_thermal = time.perf_counter() - t0

    # ========= STEP 3: STRUCTURAL (Elasticity + Thermal Stress) =========
    t0 = time.perf_counter()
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
    _block(disp_flat)

    # Stress post-processing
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
    _block(pnorm_von_mises)
    t_structural = time.perf_counter() - t0

    # ========= METRICS =========
    T_max = jnp.max(temperature)
    compliance = disp_flat @ F_S
    metrics = {
        'thermal_resistance': T_max - T_in,
        'T_max': T_max,
        'pressure_drop': jnp.sum(alpha_e * jnp.mean(u_vel[elements]**2, axis=1)),
        'compliance': compliance,
        'max_von_mises': jnp.max(von_mises),
        'pnorm_von_mises': pnorm_von_mises,
    }

    timings = {
        't_stokes': t_stokes,
        't_thermal': t_thermal,
        't_structural': t_structural,
    }
    return metrics, timings


# ---------------------------------------------------------------------------
# Main profiling routine
# ---------------------------------------------------------------------------

def profile_mesh(nelx, nely, volfrac=0.4, n_warmup=1, n_measure=5):
    """Profile a single mesh size.

    Returns dict with timing breakdown averaged over n_measure iterations.
    """
    n_elem = nelx * nely
    print(f"\n{'='*70}")
    print(f"Profiling: {nelx}x{nely} ({n_elem} elements)")
    print(f"{'='*70}")

    # Setup
    t_setup_start = time.perf_counter()
    prob = setup_heat_sink_problem(nelx, nely)
    t_setup = time.perf_counter() - t_setup_start
    print(f"  Problem setup: {t_setup:.3f}s")

    phys = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6,
        'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
        'w_pressure': 0.01, 'w_compliance': 1e-15,
        'w_stress': 1e-12,
    }

    rho = volfrac * jnp.ones(n_elem)
    beta = 1.0
    filter_radius = 1.5

    # Define objective for AD
    from src.solvers.heat_sink_solver import forward_solve, objective_3physics

    def filtered_objective(rho_raw):
        rho_filt = density_filter(rho_raw, nelx, nely, filter_radius)
        rho_phys = heaviside_projection(rho_filt, beta)
        return objective_3physics(rho_phys, prob, phys)

    # Collect timings
    all_timings = {
        't_stokes_fwd': [],
        't_thermal_fwd': [],
        't_structural_fwd': [],
        't_forward_total': [],
        't_ad_backward': [],
        't_grad_total': [],
        't_opt_step': [],
        't_iteration_total': [],
    }

    total_iters = n_warmup + n_measure
    for i in range(total_iters):
        label = "warmup" if i < n_warmup else f"measure {i - n_warmup + 1}/{n_measure}"
        print(f"  Iteration {i+1}/{total_iters} ({label})...", end=" ", flush=True)

        t_iter_start = time.perf_counter()

        # --- Forward pass with per-component timing ---
        rho_filt = density_filter(rho, nelx, nely, filter_radius)
        rho_phys = heaviside_projection(rho_filt, beta)
        _block(rho_phys)

        metrics, fwd_timings = timed_forward_solve(rho_phys, prob, phys)
        _block(metrics['thermal_resistance'])

        t_forward = fwd_timings['t_stokes'] + fwd_timings['t_thermal'] + fwd_timings['t_structural']

        # --- Full gradient (forward + backward through AD) ---
        t_grad_start = time.perf_counter()
        grad = jax.grad(filtered_objective)(rho)
        _block(grad)
        t_grad_total = time.perf_counter() - t_grad_start

        # Backward = total grad time - forward time (approximate)
        # Note: jax.grad recomputes the forward pass, so we measure the
        # full value_and_grad call and subtract the measured forward time.
        # The AD backward includes adjoint solves for each physics.
        t_ad_backward = max(t_grad_total - t_forward, 0.0)

        # --- Optimization step: MMA update ---
        t_opt_start = time.perf_counter()
        rho_new = mma_like_update(rho, grad, volfrac, move=0.2)
        _block(rho_new)
        t_opt_step = time.perf_counter() - t_opt_start

        t_iteration = time.perf_counter() - t_iter_start

        print(f"total={t_iteration:.3f}s", flush=True)

        # Record (skip warmup)
        if i >= n_warmup:
            all_timings['t_stokes_fwd'].append(fwd_timings['t_stokes'])
            all_timings['t_thermal_fwd'].append(fwd_timings['t_thermal'])
            all_timings['t_structural_fwd'].append(fwd_timings['t_structural'])
            all_timings['t_forward_total'].append(t_forward)
            all_timings['t_ad_backward'].append(t_ad_backward)
            all_timings['t_grad_total'].append(t_grad_total)
            all_timings['t_opt_step'].append(t_opt_step)
            all_timings['t_iteration_total'].append(t_iteration)

        # Use new design for next iteration (keeps it realistic)
        rho = rho_new

    # Compute averages
    avg = {k: float(np.mean(v)) for k, v in all_timings.items()}
    std = {k: float(np.std(v)) for k, v in all_timings.items()}

    # Percentage breakdown of the gradient computation
    total_grad = avg['t_grad_total']
    pct = {}
    if total_grad > 0:
        pct['stokes_fwd'] = avg['t_stokes_fwd'] / total_grad * 100
        pct['thermal_fwd'] = avg['t_thermal_fwd'] / total_grad * 100
        pct['structural_fwd'] = avg['t_structural_fwd'] / total_grad * 100
        pct['ad_backward'] = avg['t_ad_backward'] / total_grad * 100
    else:
        pct = {k: 0.0 for k in ['stokes_fwd', 'thermal_fwd', 'structural_fwd', 'ad_backward']}

    # Percentage of total iteration
    total_iter = avg['t_iteration_total']
    pct_iter = {}
    if total_iter > 0:
        pct_iter['stokes_fwd'] = avg['t_stokes_fwd'] / total_iter * 100
        pct_iter['thermal_fwd'] = avg['t_thermal_fwd'] / total_iter * 100
        pct_iter['structural_fwd'] = avg['t_structural_fwd'] / total_iter * 100
        pct_iter['ad_backward'] = avg['t_ad_backward'] / total_iter * 100
        pct_iter['opt_step'] = avg['t_opt_step'] / total_iter * 100
    else:
        pct_iter = {k: 0.0 for k in ['stokes_fwd', 'thermal_fwd', 'structural_fwd',
                                       'ad_backward', 'opt_step']}

    result = {
        'mesh': f'{nelx}x{nely}',
        'n_elements': n_elem,
        'n_nodes': int(prob['n_nodes']),
        'n_dof_fluid': int(prob['n_nodes']),
        'n_dof_thermal': int(prob['n_nodes']),
        'n_dof_structural': int(2 * prob['n_nodes']),
        'setup_time_s': t_setup,
        'n_warmup': n_warmup,
        'n_measure': n_measure,
        'avg_times_s': avg,
        'std_times_s': std,
        'pct_of_gradient': pct,
        'pct_of_iteration': pct_iter,
    }

    # Print summary
    print(f"\n  --- Timing Summary (avg of {n_measure} iterations) ---")
    print(f"  {'Component':<25} {'Time (s)':>10} {'% of grad':>10} {'% of iter':>10}")
    print(f"  {'-'*55}")
    print(f"  {'Stokes (fluid) fwd':<25} {avg['t_stokes_fwd']:>10.4f} "
          f"{pct['stokes_fwd']:>9.1f}% {pct_iter['stokes_fwd']:>9.1f}%")
    print(f"  {'Thermal (heat) fwd':<25} {avg['t_thermal_fwd']:>10.4f} "
          f"{pct['thermal_fwd']:>9.1f}% {pct_iter['thermal_fwd']:>9.1f}%")
    print(f"  {'Structural (elast) fwd':<25} {avg['t_structural_fwd']:>10.4f} "
          f"{pct['structural_fwd']:>9.1f}% {pct_iter['structural_fwd']:>9.1f}%")
    print(f"  {'AD backward pass':<25} {avg['t_ad_backward']:>10.4f} "
          f"{pct['ad_backward']:>9.1f}% {pct_iter['ad_backward']:>9.1f}%")
    print(f"  {'Optimization step':<25} {avg['t_opt_step']:>10.4f} "
          f"{'---':>10} {pct_iter['opt_step']:>9.1f}%")
    print(f"  {'-'*55}")
    print(f"  {'Gradient total':<25} {avg['t_grad_total']:>10.4f}")
    print(f"  {'Iteration total':<25} {avg['t_iteration_total']:>10.4f}")

    return result


def main():
    os.makedirs('results', exist_ok=True)

    print("=" * 70)
    print("Solver Profiling Benchmark")
    print("Multi-physics TO: Stokes + Thermal + Structural")
    print("Backend: scipy.sparse (CPU) + JAX custom_vjp AD")
    print("=" * 70)

    all_results = {}

    # 80x40 mesh (3,200 elements)
    r1 = profile_mesh(80, 40, n_warmup=1, n_measure=5)
    all_results[r1['mesh']] = r1

    # 160x80 mesh (12,800 elements)
    r2 = profile_mesh(160, 80, n_warmup=1, n_measure=5)
    all_results[r2['mesh']] = r2

    # Save results
    out_path = 'results/profiling_breakdown.json'
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\nResults saved to {out_path}")

    # Print comparative summary
    print(f"\n\n{'='*90}")
    print("COMPARATIVE PROFILING SUMMARY")
    print(f"{'='*90}")
    print(f"{'Component':<25} ", end="")
    for mesh, data in all_results.items():
        print(f"{'|':>2} {mesh + ' (s)':>12} {'%':>6}", end="")
    print()
    print("-" * 90)

    components = [
        ('Stokes (fluid)', 't_stokes_fwd', 'stokes_fwd'),
        ('Thermal (heat)', 't_thermal_fwd', 'thermal_fwd'),
        ('Structural (elast)', 't_structural_fwd', 'structural_fwd'),
        ('AD backward', 't_ad_backward', 'ad_backward'),
        ('Optimization step', 't_opt_step', 'opt_step'),
    ]

    for label, time_key, pct_key in components:
        print(f"  {label:<23} ", end="")
        for mesh, data in all_results.items():
            t = data['avg_times_s'][time_key]
            p = data['pct_of_iteration'].get(pct_key, 0.0)
            print(f"{'|':>2} {t:>12.4f} {p:>5.1f}%", end="")
        print()

    print("-" * 90)
    print(f"  {'TOTAL ITERATION':<23} ", end="")
    for mesh, data in all_results.items():
        t = data['avg_times_s']['t_iteration_total']
        print(f"{'|':>2} {t:>12.4f} {'100%':>6}", end="")
    print()

    # Scaling factor
    meshes = list(all_results.keys())
    if len(meshes) >= 2:
        n1 = all_results[meshes[0]]['n_elements']
        n2 = all_results[meshes[1]]['n_elements']
        t1 = all_results[meshes[0]]['avg_times_s']['t_iteration_total']
        t2 = all_results[meshes[1]]['avg_times_s']['t_iteration_total']
        if t1 > 0 and t2 > 0:
            ratio_n = n2 / n1
            ratio_t = t2 / t1
            scaling_exp = np.log(ratio_t) / np.log(ratio_n)
            print(f"\n  Mesh scaling: {n1} -> {n2} elements ({ratio_n:.1f}x)")
            print(f"  Time scaling: {t1:.3f}s -> {t2:.3f}s ({ratio_t:.1f}x)")
            print(f"  Empirical complexity: O(n^{scaling_exp:.2f})")


if __name__ == '__main__':
    main()
