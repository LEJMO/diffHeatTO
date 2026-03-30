"""GPU-native JAX iterative solvers for FEM systems.

Drop-in replacement for sparse_solve.py using JAX-native CG/BiCGSTAB
with matrix-free element-level matvec operations.

Runs on GPU (or CPU) without scipy dependency in the solve path.
Uses jax.custom_vjp for automatic differentiation compatibility.

Key design: Manual CG/BiCGSTAB via jax.lax.while_loop to avoid JAX
tracing the matvec for AD (scatter with non-unique indices is not
auto-transposable). All AD is handled explicitly in custom_vjp.
"""
import jax
import jax.numpy as jnp
from jax import custom_vjp


# ============================================================
# Manual CG solver (jax.lax.while_loop based)
# ============================================================

def _cg_solve(matvec_fn, b, x0=None, precond_diag=None, tol=1e-10,
              maxiter=2000):
    """Preconditioned Conjugate Gradient via jax.lax.while_loop.

    For symmetric positive definite systems.
    """
    n = b.shape[0]
    if x0 is None:
        x0 = jnp.zeros_like(b)

    if precond_diag is not None:
        inv_diag = 1.0 / precond_diag
        precond = lambda v: inv_diag * v
    else:
        precond = lambda v: v

    r0 = b - matvec_fn(x0)
    z0 = precond(r0)
    p0 = z0
    rz0 = jnp.dot(r0, z0)
    b_norm = jnp.linalg.norm(b) + 1e-30

    # State: (x, r, z, p, rz, k)
    init_state = (x0, r0, z0, p0, rz0, 0)

    def cond_fn(state):
        x, r, z, p, rz, k = state
        res_norm = jnp.linalg.norm(r) / b_norm
        return (res_norm > tol) & (k < maxiter)

    def body_fn(state):
        x, r, z, p, rz, k = state
        Ap = matvec_fn(p)
        pAp = jnp.dot(p, Ap)
        alpha = rz / (pAp + 1e-30)
        x_new = x + alpha * p
        r_new = r - alpha * Ap
        z_new = precond(r_new)
        rz_new = jnp.dot(r_new, z_new)
        beta = rz_new / (rz + 1e-30)
        p_new = z_new + beta * p
        return (x_new, r_new, z_new, p_new, rz_new, k + 1)

    x_final, r_final, _, _, _, k_final = jax.lax.while_loop(
        cond_fn, body_fn, init_state)
    return x_final


# ============================================================
# Manual BiCGSTAB solver (for non-symmetric systems)
# ============================================================

def _bicgstab_solve(matvec_fn, b, x0=None, precond_diag=None, tol=1e-10,
                    maxiter=2000):
    """Preconditioned BiCGSTAB via jax.lax.while_loop.

    For general (non-symmetric) systems. More robust than GMRES for
    our FEM systems with convection terms.
    """
    n = b.shape[0]
    if x0 is None:
        x0 = jnp.zeros_like(b)

    if precond_diag is not None:
        inv_diag = 1.0 / precond_diag
        precond = lambda v: inv_diag * v
    else:
        precond = lambda v: v

    r0 = b - matvec_fn(x0)
    r0_hat = r0.copy()  # shadow residual (fixed)
    b_norm = jnp.linalg.norm(b) + 1e-30

    rho0 = jnp.dot(r0_hat, r0)
    p0 = r0.copy()

    # State: (x, r, p, rho, k)
    init_state = (x0, r0, p0, rho0, 0)

    def cond_fn(state):
        x, r, p, rho, k = state
        res_norm = jnp.linalg.norm(r) / b_norm
        return (res_norm > tol) & (k < maxiter)

    def body_fn(state):
        x, r, p, rho, k = state

        # Preconditioned direction
        p_hat = precond(p)
        v = matvec_fn(p_hat)

        alpha = rho / (jnp.dot(r0_hat, v) + 1e-30)
        s = r - alpha * v

        # Preconditioned s
        s_hat = precond(s)
        t = matvec_fn(s_hat)

        omega = jnp.dot(t, s) / (jnp.dot(t, t) + 1e-30)

        x_new = x + alpha * p_hat + omega * s_hat
        r_new = s - omega * t

        rho_new = jnp.dot(r0_hat, r_new)
        beta = (rho_new / (rho + 1e-30)) * (alpha / (omega + 1e-30))
        p_new = r_new + beta * (p - omega * v)

        return (x_new, r_new, p_new, rho_new, k + 1)

    x_final, r_final, _, _, k_final = jax.lax.while_loop(
        cond_fn, body_fn, init_state)
    return x_final


# ============================================================
# Matrix-free matvec operations (scalar)
# ============================================================

def _matvec_scalar(x, elements, terms_coeffs, ke_refs, n_nodes, bc_dofs):
    """Matrix-free K @ x with BC rows/cols eliminated.

    Equivalent to (K with BC rows/cols zeroed + identity at BC) @ x.
    Zero out x at BC DOFs before element scatter to eliminate BC columns,
    then set identity rows at BC DOFs.
    """
    # Zero BC DOFs in input to eliminate BC column contributions
    x_mod = x.at[bc_dofs].set(0.0)
    result = jnp.zeros(n_nodes)
    for ke_ref, coeff in zip(ke_refs, terms_coeffs):
        x_e = x_mod[elements]  # (n_elem, npe)
        Kx_e = jnp.einsum('ij,nj->ni', ke_ref, x_e)  # (n_elem, npe)
        Kx_e = coeff[:, None] * Kx_e  # scale by element coefficient
        result = result.at[elements].add(Kx_e)
    # BC rows: identity (return x[bc_dof] unchanged)
    result = result.at[bc_dofs].set(x[bc_dofs])
    return result


def _matvec_scalar_transpose(x, elements, terms_coeffs, ke_refs, n_nodes, bc_dofs):
    """K^T @ x with BC rows/cols eliminated. Uses ke_ref^T instead of ke_ref."""
    x_mod = x.at[bc_dofs].set(0.0)
    result = jnp.zeros(n_nodes)
    for ke_ref, coeff in zip(ke_refs, terms_coeffs):
        x_e = x_mod[elements]  # (n_elem, npe)
        Kx_e = jnp.einsum('ji,nj->ni', ke_ref, x_e)  # transpose: ji not ij
        Kx_e = coeff[:, None] * Kx_e
        result = result.at[elements].add(Kx_e)
    result = result.at[bc_dofs].set(x[bc_dofs])
    return result


# ============================================================
# Matrix-free matvec operations (elasticity)
# ============================================================

def _matvec_elast(x, dofs_e, ke_ref, coeff, n_dof, bc_dofs):
    """Matrix-free K @ x with BC rows/cols eliminated for elasticity."""
    x_mod = x.at[bc_dofs].set(0.0)
    result = jnp.zeros(n_dof)
    x_e = x_mod[dofs_e]  # (n_elem, ndpe)
    Kx_e = jnp.einsum('ij,nj->ni', ke_ref, x_e)  # (n_elem, ndpe)
    Kx_e = coeff[:, None] * Kx_e
    result = result.at[dofs_e].add(Kx_e)
    # BC rows: identity
    result = result.at[bc_dofs].set(x[bc_dofs])
    return result


# ============================================================
# Dirichlet BC RHS correction
# ============================================================

def _bc_rhs_correction_scalar(elements, terms_coeffs, ke_refs, n_nodes,
                               bc_dofs, bc_vals):
    """Compute K[:, bc_dofs] @ bc_vals for RHS correction.

    Creates a vector with bc_vals at bc_dofs, applies matvec
    WITHOUT zeroing BC rows.
    """
    bc_vec = jnp.zeros(n_nodes).at[bc_dofs].set(bc_vals)
    correction = jnp.zeros(n_nodes)
    for ke_ref, coeff in zip(ke_refs, terms_coeffs):
        x_e = bc_vec[elements]
        Kx_e = coeff[:, None] * jnp.einsum('ij,nj->ni', ke_ref, x_e)
        correction = correction.at[elements].add(Kx_e)
    return correction


def _bc_rhs_correction_elast(dofs_e, ke_ref, coeff, n_dof,
                              bc_dofs, bc_vals):
    """Compute K[:, bc_dofs] @ bc_vals for elasticity RHS correction."""
    bc_vec = jnp.zeros(n_dof).at[bc_dofs].set(bc_vals)
    correction = jnp.zeros(n_dof)
    x_e = bc_vec[dofs_e]
    Kx_e = coeff[:, None] * jnp.einsum('ij,nj->ni', ke_ref, x_e)
    correction = correction.at[dofs_e].add(Kx_e)
    return correction


# ============================================================
# Jacobi preconditioner (diagonal of K)
# ============================================================

def _diagonal_precond_scalar(elements, terms_coeffs, ke_refs, n_nodes, bc_dofs):
    """Compute diagonal of K for Jacobi preconditioning (scalar)."""
    diag = jnp.zeros(n_nodes)
    for ke_ref, coeff in zip(ke_refs, terms_coeffs):
        ke_diag = jnp.diag(ke_ref)  # (npe,)
        diag = diag.at[elements].add(coeff[:, None] * ke_diag[None, :])
    diag = diag.at[bc_dofs].set(1.0)  # BC DOFs have identity
    return jnp.where(jnp.abs(diag) > 1e-30, diag, 1.0)


def _diagonal_precond_elast(dofs_e, ke_ref, coeff, n_dof, bc_dofs):
    """Compute diagonal of K for Jacobi preconditioning (elasticity)."""
    diag = jnp.zeros(n_dof)
    ke_diag = jnp.diag(ke_ref)  # (ndpe,)
    diag = diag.at[dofs_e].add(coeff[:, None] * ke_diag[None, :])
    diag = diag.at[bc_dofs].set(1.0)
    return jnp.where(jnp.abs(diag) > 1e-30, diag, 1.0)


# ============================================================
# solve_scalar with custom_vjp
# ============================================================

@custom_vjp
def solve_scalar(elements, terms_coeffs, rhs, n_nodes,
                 bc_dofs, bc_vals, ke_refs, tol=1e-10, maxiter=2000,
                 **kwargs):
    """Solve scalar FEM: Kx = rhs with Dirichlet BCs (GPU-native).

    API-compatible with sparse_solve.solve_scalar.
    """
    # RHS correction for Dirichlet BCs
    rhs_corr = _bc_rhs_correction_scalar(
        elements, terms_coeffs, ke_refs, n_nodes, bc_dofs, bc_vals)
    rhs_mod = rhs - rhs_corr
    rhs_mod = rhs_mod.at[bc_dofs].set(bc_vals)

    # Preconditioner
    diag = _diagonal_precond_scalar(elements, terms_coeffs, ke_refs,
                                     n_nodes, bc_dofs)

    # Matvec closure
    def matvec(x):
        return _matvec_scalar(x, elements, terms_coeffs, ke_refs,
                              n_nodes, bc_dofs)

    # Scalar system may be non-symmetric (convection terms) → BiCGSTAB
    x = _bicgstab_solve(matvec, rhs_mod, precond_diag=diag,
                        tol=tol, maxiter=maxiter)
    return x


def solve_scalar_fwd(elements, terms_coeffs, rhs, n_nodes,
                     bc_dofs, bc_vals, ke_refs, tol=1e-10, maxiter=2000,
                     **kwargs):
    x = solve_scalar(elements, terms_coeffs, rhs, n_nodes,
                     bc_dofs, bc_vals, ke_refs, tol=tol, maxiter=maxiter)
    return x, (elements, terms_coeffs, rhs, n_nodes, bc_dofs, bc_vals,
               ke_refs, x, tol, maxiter)


def solve_scalar_bwd(res, g):
    """Backward pass: adjoint solve for dL/d(coeffs) and dL/d(rhs)."""
    (elements, terms_coeffs, rhs, n_nodes, bc_dofs, bc_vals,
     ke_refs, x, tol, maxiter) = res

    # Zero gradient at BC DOFs
    g_adj = g.at[bc_dofs].set(0.0)

    # Preconditioner for adjoint
    diag = _diagonal_precond_scalar(elements, terms_coeffs, ke_refs,
                                     n_nodes, bc_dofs)

    # Adjoint solve: K^T @ lambda = g
    def matvec_T(v):
        return _matvec_scalar_transpose(v, elements, terms_coeffs, ke_refs,
                                        n_nodes, bc_dofs)

    lam = _bicgstab_solve(matvec_T, g_adj, precond_diag=diag,
                          tol=tol, maxiter=maxiter)

    # dL/d(coeff_k[e]) = -lam[elem_e]^T @ ke_ref_k @ x[elem_e]
    x_e = x[elements]      # (n_elem, npe)
    lam_e = lam[elements]   # (n_elem, npe)

    grad_coeffs = []
    for ke_ref in ke_refs:
        Kx_e = x_e @ ke_ref.T  # (n_elem, npe)
        dc = -jnp.sum(lam_e * Kx_e, axis=1)  # (n_elem,)
        grad_coeffs.append(dc)

    # dL/d(rhs) = lambda (free DOFs only)
    bc_mask = jnp.zeros(n_nodes).at[bc_dofs].set(1.0)
    grad_rhs = lam * (1.0 - bc_mask)

    return (None, tuple(grad_coeffs), grad_rhs, None, None, None, None,
            None, None)


solve_scalar.defvjp(solve_scalar_fwd, solve_scalar_bwd)


# ============================================================
# solve_elast with custom_vjp
# ============================================================

@custom_vjp
def solve_elast(dofs_e, ke_ref, coeff, rhs, n_dof,
                bc_dofs, bc_vals, tol=1e-10, maxiter=2000):
    """Solve elasticity FEM: K*d = rhs with Dirichlet BCs (GPU-native).

    API-compatible with sparse_solve.solve_elast.
    """
    # RHS correction
    rhs_corr = _bc_rhs_correction_elast(
        dofs_e, ke_ref, coeff, n_dof, bc_dofs, bc_vals)
    rhs_mod = rhs - rhs_corr
    rhs_mod = rhs_mod.at[bc_dofs].set(bc_vals)

    # Preconditioner
    diag = _diagonal_precond_elast(dofs_e, ke_ref, coeff, n_dof, bc_dofs)

    # Matvec closure
    def matvec(x):
        return _matvec_elast(x, dofs_e, ke_ref, coeff, n_dof, bc_dofs)

    # Elasticity is always symmetric → CG
    d = _cg_solve(matvec, rhs_mod, precond_diag=diag,
                  tol=tol, maxiter=maxiter)
    return d


def solve_elast_fwd(dofs_e, ke_ref, coeff, rhs, n_dof,
                    bc_dofs, bc_vals, tol=1e-10, maxiter=2000):
    d = solve_elast(dofs_e, ke_ref, coeff, rhs, n_dof,
                    bc_dofs, bc_vals, tol=tol, maxiter=maxiter)
    return d, (dofs_e, ke_ref, coeff, rhs, n_dof, bc_dofs, bc_vals,
               d, tol, maxiter)


def solve_elast_bwd(res, g):
    """Adjoint solve for elasticity (symmetric K => K^T = K)."""
    dofs_e, ke_ref, coeff, rhs, n_dof, bc_dofs, bc_vals, d, tol, maxiter = res

    # Zero gradient at BC DOFs
    g_adj = g.at[bc_dofs].set(0.0)

    # Preconditioner
    diag = _diagonal_precond_elast(dofs_e, ke_ref, coeff, n_dof, bc_dofs)

    # K is symmetric for elasticity
    def matvec(v):
        return _matvec_elast(v, dofs_e, ke_ref, coeff, n_dof, bc_dofs)

    lam = _cg_solve(matvec, g_adj, precond_diag=diag,
                    tol=tol, maxiter=maxiter)

    # dL/d(coeff[e]) = -lam[dofs_e]^T @ ke_ref @ d[dofs_e]
    d_e = d[dofs_e]       # (n_elem, ndpe)
    lam_e = lam[dofs_e]   # (n_elem, ndpe)
    Kd_e = d_e @ ke_ref.T  # (n_elem, ndpe)
    grad_coeff = -jnp.sum(lam_e * Kd_e, axis=1)  # (n_elem,)

    # dL/d(rhs) = lambda (free DOFs only)
    bc_mask = jnp.zeros(n_dof).at[bc_dofs].set(1.0)
    grad_rhs = lam * (1.0 - bc_mask)

    return (None, None, grad_coeff, grad_rhs, None, None, None, None, None)


solve_elast.defvjp(solve_elast_fwd, solve_elast_bwd)
