"""Topology optimization driver using JAX automatic differentiation.

Supports both 2-physics (thermal-fluidic) and 3-physics (thermal-fluidic-structural)
formulations. Uses augmented Lagrangian method with adaptive step for volume constraint.
"""
import jax
import jax.numpy as jnp
from .filters import density_filter, heaviside_projection, volume_fraction


def optimality_criteria_update(rho, grad, volfrac, move=0.2, eta_damp=0.5):
    """OC update with safe clamping for mixed-sign gradients."""
    lam_lo, lam_hi = 1e-10, 1e9

    for _ in range(50):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        Be = jnp.maximum(-grad / (lam_mid + 1e-30), 1e-10)
        rho_new = rho * Be**eta_damp
        rho_new = jnp.maximum(jnp.maximum(rho - move, 0.001), rho_new)
        rho_new = jnp.minimum(jnp.minimum(rho + move, 1.0), rho_new)

        if jnp.mean(rho_new) > volfrac:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid

    return rho_new


def mma_like_update(rho, grad, volfrac, move=0.15, rho_prev=None):
    """Simplified MMA-like update for volume-constrained TO.

    Uses gradient-based dual update with proper volume constraint handling.
    Works with mixed-sign gradients (unlike standard OC).
    """
    n = rho.shape[0]

    # Bisection for volume Lagrange multiplier
    lam_lo, lam_hi = -1e6, 1e6

    for _ in range(60):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        # Gradient of Lagrangian: ∂f/∂ρ + λ * ∂V/∂ρ = grad + λ/n
        lag_grad = grad + lam_mid / n

        # Steepest descent direction with adaptive step
        # Step size inversely proportional to max gradient magnitude
        grad_max = jnp.max(jnp.abs(lag_grad)) + 1e-10
        step = move / grad_max

        rho_new = rho - step * lag_grad
        rho_new = jnp.clip(rho_new, 0.001, 1.0)
        # Move limit
        rho_new = jnp.maximum(rho - move, rho_new)
        rho_new = jnp.minimum(rho + move, rho_new)

        if jnp.mean(rho_new) > volfrac:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid

    return rho_new


def run_topology_optimization(objective_fn, rho_init, nelx, nely,
                               volfrac=0.4, n_iter=100, filter_radius=1.5,
                               move=0.2, beta_init=1.0, beta_max=16.0,
                               beta_interval=40, method='mma',
                               callback=None, post_step_fn=None):
    """Main TO loop with density filter + design update.

    Args:
        objective_fn: callable(rho_physical) -> scalar objective.
            Must be JAX-differentiable.
        rho_init: (n_elem,) initial design
        nelx, nely: grid dimensions
        volfrac: target volume fraction
        n_iter: max iterations
        filter_radius: density filter radius (in element lengths)
        move: move limit per iteration
        beta_init, beta_max, beta_interval: Heaviside projection schedule
        method: 'mma' (recommended), 'oc', or 'pgd'
        callback: optional function(iter, rho_phys, obj, grad)
    Returns:
        rho_opt: optimized design (physical densities)
        history: list of dicts with iteration data
    """
    rho = rho_init.copy()
    rho_prev = rho.copy()
    beta = beta_init
    history = []

    for it in range(n_iter):
        # Update Heaviside sharpness
        if it > 0 and it % beta_interval == 0 and beta < beta_max:
            beta = min(2.0 * beta, beta_max)

        # Objective through filter + projection + physics
        # Redefine each time beta changes (closure over beta)
        def filtered_objective(rho_raw, _beta=beta):
            rho_filt = density_filter(rho_raw, nelx, nely, filter_radius)
            rho_phys = heaviside_projection(rho_filt, _beta)
            return objective_fn(rho_phys)

        # Compute objective and gradient
        rho_filt = density_filter(rho, nelx, nely, filter_radius)
        rho_phys = heaviside_projection(rho_filt, beta)
        obj = objective_fn(rho_phys)
        grad = jax.grad(filtered_objective)(rho)

        # Design update
        if method == 'oc':
            rho_new = optimality_criteria_update(rho, grad, volfrac, move)
        elif method == 'mma':
            rho_new = mma_like_update(rho, grad, volfrac, move, rho_prev)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Convergence check
        change = jnp.max(jnp.abs(rho_new - rho))

        # Record
        vf = volume_fraction(rho_phys)
        record = {
            'iteration': it,
            'objective': float(obj),
            'volume_fraction': float(vf),
            'change': float(change),
            'beta': float(beta),
        }
        history.append(record)

        if callback is not None:
            callback(it, rho_phys, obj, grad)

        rho_prev = rho
        rho = rho_new
        if post_step_fn is not None:
            rho = post_step_fn(rho)

        if change < 1e-3 and it > 20:
            break

    # Final physical density
    rho_filt = density_filter(rho, nelx, nely, filter_radius)
    rho_opt = heaviside_projection(rho_filt, beta)
    return rho_opt, history
