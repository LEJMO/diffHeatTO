"""Augmented Lagrangian optimizer for stress-constrained topology optimization.

Wraps MMA as an inner solver. The AL outer loop manages per-element Lagrange
multipliers and penalty parameter for hard stress constraints.

Reference: Senhora et al. (2020), Giraldo-Londono & Paulino (2021) PolyStress.
"""
import jax
import jax.numpy as jnp
import numpy as np
from .mma_optimizer import run_mma_optimization
from .filters import density_filter, heaviside_projection


def run_al_stress_optimization(
    base_objective_from_metrics_fn,
    forward_solve_fn,
    rho_init,
    nelx, nely,
    prob, phys_params,
    sigma_lim=276e6,
    volfrac=0.4,
    n_outer=60,
    n_inner=5,
    mu_init=10.0,
    mu_max=10000.0,
    alpha_mu=1.1,
    filter_radius=1.5,
    move=0.2,
    beta_init=1.0,
    beta_max=32.0,
    beta_interval=25,
    callback=None,
):
    """Augmented Lagrangian + MMA for stress-constrained TO.

    Args:
        base_objective_from_metrics_fn: callable(metrics_dict) -> scalar.
            Computes the base objective from forward_solve output.
            Example: lambda m: m['thermal_resistance']/R0 + 0.01*m['pressure_drop']/dp0
        forward_solve_fn: callable(rho_phys, prob, phys) -> metrics dict.
            Must return 'von_mises' (per-element array).
        rho_init: (n_elem,) initial RAW design variables (pre-filter).
        sigma_lim: allowable stress [Pa].
        n_outer: max outer AL iterations.
        n_inner: MMA iterations per AL step.
        mu_init, mu_max, alpha_mu: AL penalty schedule.

    Returns:
        rho_opt: optimized physical density (post-filter+projection).
        al_history: list of outer iteration records.
    """
    n_elem = nelx * nely

    # AL state
    lambdas = jnp.zeros(n_elem)
    mu = mu_init

    total_iter = 0
    al_history = []
    rho_raw = rho_init.copy()
    current_beta = beta_init

    for k in range(n_outer):
        lam_k = lambdas
        mu_k = float(mu)

        # AL objective: single forward_solve call
        def al_objective(rho_phys, _lam=lam_k, _mu=mu_k):
            metrics = forward_solve_fn(rho_phys, prob, phys_params)

            # Base objective (computed from metrics, no extra forward_solve)
            f_base = base_objective_from_metrics_fn(metrics)

            # Per-element stress constraint
            von_mises = metrics['von_mises']
            g_j = von_mises / sigma_lim - 1.0
            h_j = jnp.maximum(g_j, -_lam / (_mu + 1e-30))

            # Normalized AL penalty
            al_penalty = (1.0 / n_elem) * jnp.sum(
                _lam * h_j + (_mu / 2.0) * h_j**2
            )
            return f_base + al_penalty

        # Volume constraints only
        def vol_upper(rho_phys):
            return jnp.mean(rho_phys) / volfrac - 1.0
        def vol_lower(rho_phys):
            return 0.95 - jnp.mean(rho_phys) / volfrac
        constraints = [(vol_upper, 'vu'), (vol_lower, 'vl')]

        # Run N_inner MMA iterations
        rho_phys, hist_inner, rho_raw_new, beta_out = run_mma_optimization(
            al_objective, constraints, rho_raw,
            nelx, nely, n_iter=n_inner, filter_radius=filter_radius,
            move=move, beta_init=current_beta, beta_max=beta_max,
            beta_interval=beta_interval, return_raw=True,
        )

        total_iter += len(hist_inner)
        rho_raw = rho_raw_new
        current_beta = beta_out

        # Evaluate for multiplier update
        rho_filt = density_filter(rho_raw, nelx, nely, filter_radius)
        rho_phys_eval = heaviside_projection(rho_filt, current_beta)
        metrics = forward_solve_fn(rho_phys_eval, prob, phys_params)
        von_mises = metrics['von_mises']
        g_j = von_mises / sigma_lim - 1.0

        # Multiplier update
        lambdas = jnp.maximum(0.0, lambdas + mu * g_j)

        # Penalty update
        mu = min(alpha_mu * mu, mu_max)

        # Record
        max_violation = float(jnp.max(g_j))
        max_stress_mpa = float(jnp.max(von_mises)) / 1e6
        n_violated = int(jnp.sum(g_j > 0))
        vf = float(jnp.mean(rho_phys_eval))

        al_record = {
            'outer_iter': k,
            'total_mma_iter': total_iter,
            'mu': float(mu),
            'max_lambda': float(jnp.max(lambdas)),
            'max_stress_MPa': max_stress_mpa,
            'max_violation': max_violation,
            'n_violated_elements': n_violated,
            'volume_fraction': vf,
            'thermal_resistance': float(metrics['thermal_resistance']),
            'compliance': float(metrics['compliance']),
            'beta': float(current_beta),
        }
        al_history.append(al_record)

        print(f"  AL[{k:3d}] iter={total_iter:4d} "
              f"mu={mu:.1f} max_vm={max_stress_mpa:.1f}MPa "
              f"violated={n_violated}/{n_elem} "
              f"R_th={float(metrics['thermal_resistance']):.1f} "
              f"vf={vf:.4f}")

        # Only stop if stress satisfied AND design change is small
        if k > 0:
            prev = al_history[-2] if len(al_history) >= 2 else al_history[-1]
            rth_change = abs(al_record['thermal_resistance'] - prev['thermal_resistance']) / (abs(prev['thermal_resistance']) + 1e-10)
        else:
            rth_change = 1.0

        if max_violation < 0.01 and rth_change < 0.01 and k > 10:
            print(f"  AL converged at outer iter {k} (stress OK + R_th change < 1%)")
            break

    # Final physical density
    rho_filt = density_filter(rho_raw, nelx, nely, filter_radius)
    rho_opt = heaviside_projection(rho_filt, current_beta)
    return rho_opt, al_history
