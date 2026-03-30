"""MMA-based topology optimization using Svanberg's Method of Moving Asymptotes.

Bridges JAX auto-differentiation with numpy-based MMA solver (mmapy).
Handles multi-physics objectives with explicit constraints.
"""
import jax
import jax.numpy as jnp
import numpy as np
from mmapy import mmasub
from .filters import density_filter, heaviside_projection, volume_fraction


def run_mma_optimization(objective_fn, constraint_fns, rho_init, nelx, nely,
                          n_iter=200, filter_radius=1.5, move=0.2,
                          beta_init=1.0, beta_max=32.0, beta_interval=40,
                          callback=None, return_raw=False):
    """MMA-based topology optimization with explicit constraints.

    Args:
        objective_fn: callable(rho_physical) -> scalar. Minimized.
        constraint_fns: list of (fn, name) tuples where fn(rho_physical) -> scalar.
            Each fn must return a value where <=0 means feasible.
            Example: [(lambda rho: jnp.mean(rho)/0.4 - 1, 'volume')]
        rho_init: (n_elem,) initial design variables
        nelx, nely: grid dimensions
        n_iter: max iterations
        filter_radius: density filter radius
        move: MMA move limit
        beta_init, beta_max, beta_interval: Heaviside projection schedule
        callback: optional fn(iter, rho_phys, obj_val, metrics_dict)
    Returns:
        rho_opt: optimized physical design
        history: list of iteration records
    """
    n = len(rho_init)
    m = len(constraint_fns)  # number of constraints

    # MMA parameters (all column vectors for mmapy)
    a0 = 1.0
    a_mma = np.zeros((m, 1))
    c_mma = 1000.0 * np.ones((m, 1))
    d_mma = np.zeros((m, 1))

    # Design variable bounds (column vectors)
    xmin = 0.001 * np.ones((n, 1))
    xmax = 1.0 * np.ones((n, 1))

    # State (column vectors)
    xval = np.array(rho_init, dtype=np.float64).reshape(-1, 1)
    xold1 = xval.copy()
    xold2 = xval.copy()
    low = xmin.copy()
    upp = xmax.copy()

    beta = beta_init
    history = []

    for it in range(n_iter):
        # Update Heaviside sharpness
        if it > 0 and it % beta_interval == 0 and beta < beta_max:
            beta = min(2.0 * beta, beta_max)

        # Apply filter + projection
        rho_raw = jnp.array(xval.flatten())

        def filtered_obj(rho_raw_in, _beta=beta):
            rho_filt = density_filter(rho_raw_in, nelx, nely, filter_radius)
            rho_phys = heaviside_projection(rho_filt, _beta)
            return objective_fn(rho_phys)

        # Compute objective + gradient via JAX
        f0val_jax, df0dx_jax = jax.value_and_grad(filtered_obj)(rho_raw)
        f0val = float(f0val_jax)
        df0dx = np.array(df0dx_jax, dtype=np.float64).reshape(-1, 1)

        # Physical density for evaluation
        rho_filt = density_filter(rho_raw, nelx, nely, filter_radius)
        rho_phys = heaviside_projection(rho_filt, beta)

        # Compute constraints + gradients
        fval = np.zeros((m, 1))
        dfdx = np.zeros((m, n))
        for ci, (cfn, cname) in enumerate(constraint_fns):
            def filtered_constraint(rho_raw_in, _cfn=cfn, _beta=beta):
                rf = density_filter(rho_raw_in, nelx, nely, filter_radius)
                rp = heaviside_projection(rf, _beta)
                return _cfn(rp)

            cv, cg = jax.value_and_grad(filtered_constraint)(rho_raw)
            fval[ci, 0] = float(cv)
            dfdx[ci, :] = np.array(cg, dtype=np.float64).flatten()

        # MMA update
        (xval_new, ymma, zmma, lam_mma, xsi, eta_mma,
         mu_mma, zet, s_mma, low, upp) = mmasub(
            m, n, it + 1,
            xval, xmin, xmax, xold1, xold2,
            f0val, df0dx, fval, dfdx,
            low, upp,
            a0, a_mma, c_mma, d_mma,
            move=move
        )

        # Update state
        xold2 = xold1.copy()
        xold1 = xval.copy()
        xval = xval_new.copy()

        change = float(np.max(np.abs(xval - xold1)))

        # Record
        vf = float(jnp.mean(rho_phys))
        record = {
            'iteration': it,
            'objective': f0val,
            'volume_fraction': vf,
            'change': float(change),
            'beta': float(beta),
            'constraints': {cname: float(fval[ci, 0]) for ci, (_, cname) in enumerate(constraint_fns)},
        }
        history.append(record)

        if callback is not None:
            callback(it, rho_phys, f0val, record)

        if change < 1e-4 and it > 30:
            break

    # Final physical density
    rho_raw_final = jnp.array(xval.flatten())
    rho_filt = density_filter(rho_raw_final, nelx, nely, filter_radius)
    rho_opt = heaviside_projection(rho_filt, beta)
    if return_raw:
        return rho_opt, history, rho_raw_final, beta
    return rho_opt, history
