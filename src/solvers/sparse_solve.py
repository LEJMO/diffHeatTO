"""Sparse iterative solvers for FEM systems.

Uses scipy.sparse as the solver backend for robust convergence,
with jax.custom_vjp wrappers for automatic differentiation.

Memory: O(nnz) instead of O(n^2).
Compute: O(nnz * n_iter) instead of O(n^3).

Row/column zeroing for Dirichlet BCs (well-conditioned, no penalty).
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import custom_vjp
from scipy import sparse as sp
from scipy.sparse import linalg as spla


def _build_triplets_scalar(elements, terms, n_nodes):
    """Build COO triplets from element-level terms.

    Works with any element type (Q4: 4 nodes, H8: 8 nodes, etc.).
    """
    elem_np = np.asarray(elements)  # (n_elem, npe)
    npe = elem_np.shape[1]
    rows_list, cols_list, vals_list = [], [], []
    for ke_ref, coeff in terms:
        ke_np = np.asarray(ke_ref)   # (npe, npe)
        c_np = np.asarray(coeff)     # (n_elem,)
        r = np.repeat(elem_np[:, :, None], npe, axis=2)  # (n_elem,npe,npe)
        c = np.repeat(elem_np[:, None, :], npe, axis=1)  # (n_elem,npe,npe)
        v = c_np[:, None, None] * ke_np[None, :, :]      # (n_elem,npe,npe)
        rows_list.append(r.ravel())
        cols_list.append(c.ravel())
        vals_list.append(v.ravel())
    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    return rows, cols, vals


def _build_triplets_elast(dofs_e, ke_ref, coeff, n_dof):
    """Build COO triplets for elasticity.

    Works with any DOF-per-element count (2D: 8 DOF, 3D: 24 DOF).
    """
    de = np.asarray(dofs_e)    # (n_elem, ndpe)
    ndpe = de.shape[1]
    ke_np = np.asarray(ke_ref) # (ndpe, ndpe)
    c_np = np.asarray(coeff)   # (n_elem,)
    r = np.repeat(de[:, :, None], ndpe, axis=2)
    c = np.repeat(de[:, None, :], ndpe, axis=1)
    v = c_np[:, None, None] * ke_np[None, :, :]
    return r.ravel(), c.ravel(), v.ravel()


def _apply_bc_and_build(rows, cols, vals, n, bc_dofs, bc_vals):
    """Apply Dirichlet BCs by filtering triplets, then build CSR.

    Vectorized: O(nnz) with numpy broadcasting, no Python loops.
    """
    bc_d = np.asarray(bc_dofs)
    bc_v = np.asarray(bc_vals)

    # Build full matrix for RHS correction
    K_full = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    K_full.sum_duplicates()

    # RHS correction: K[:, bc_dofs] @ bc_vals
    rhs_correction = np.zeros(n)
    if len(bc_d) > 0:
        rhs_correction = np.asarray(K_full[:, bc_d] @ bc_v).ravel()

    # Vectorized filter: remove entries in BC rows or columns
    is_bc_row = np.isin(rows, bc_d)
    is_bc_col = np.isin(cols, bc_d)
    keep = ~(is_bc_row | is_bc_col)

    # Append identity entries for BC DOFs
    new_rows = np.concatenate([rows[keep], bc_d])
    new_cols = np.concatenate([cols[keep], bc_d])
    new_vals = np.concatenate([vals[keep], np.ones(len(bc_d))])

    K_bc = sp.csr_matrix((new_vals, (new_rows, new_cols)), shape=(n, n))
    K_bc.sum_duplicates()

    return K_bc, rhs_correction


def _solve_scipy(K_csr, rhs, tol=1e-10, maxiter=2000, symmetric=False):
    """Solve with scipy sparse.

    Uses direct solve (spsolve) for small/medium systems,
    iterative (ILU+CG/GMRES) for large systems.
    """
    n = K_csr.shape[0]

    # Direct solve is fast and robust for n < 100K
    if n < 100000:
        return spla.spsolve(K_csr, rhs)

    # Iterative for large systems
    try:
        ilu = spla.spilu(K_csr.tocsc(), fill_factor=5)
        M = spla.LinearOperator((n, n), matvec=ilu.solve)
    except Exception:
        M = None

    if symmetric and M is not None:
        x, info = spla.cg(K_csr, rhs, M=M, atol=tol, maxiter=maxiter)
    elif M is not None:
        x, info = spla.gmres(K_csr, rhs, M=M, atol=tol, maxiter=maxiter,
                              restart=min(100, n))
    else:
        x, info = spla.gmres(K_csr, rhs, atol=tol, maxiter=maxiter,
                              restart=min(100, n))

    if info != 0:
        x = spla.spsolve(K_csr, rhs)
    return x


# ============================================================
# JAX-compatible wrappers with custom_vjp for AD
# ============================================================

@custom_vjp
def solve_scalar(elements, terms_coeffs, rhs, n_nodes,
                 bc_dofs, bc_vals, ke_refs, tol=1e-10, maxiter=2000,
                 **kwargs):
    """Solve scalar FEM: Kx = rhs with Dirichlet BCs.

    Args:
        elements: (n_elem, 4) connectivity
        terms_coeffs: tuple of coefficient arrays, one per term
        rhs: (n_nodes,) RHS vector
        n_nodes: int
        bc_dofs: BC DOF indices
        bc_vals: BC values
        ke_refs: tuple of (4,4) reference matrices (static, not differentiated)
    """
    terms = list(zip(ke_refs, terms_coeffs))
    rows, cols, vals = _build_triplets_scalar(elements, terms, n_nodes)
    K_bc, rhs_corr = _apply_bc_and_build(rows, cols, vals, n_nodes,
                                          bc_dofs, bc_vals)
    rhs_np = np.asarray(rhs) - rhs_corr
    rhs_np[np.asarray(bc_dofs)] = np.asarray(bc_vals)
    x_np = _solve_scipy(K_bc, rhs_np, tol=tol, maxiter=maxiter)
    return jnp.array(x_np)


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

    terms = list(zip(ke_refs, terms_coeffs))
    rows, cols, vals = _build_triplets_scalar(elements, terms, n_nodes)
    K_bc, _ = _apply_bc_and_build(rows, cols, vals, n_nodes, bc_dofs, bc_vals)

    # For non-symmetric K, adjoint uses K^T
    KT_bc = K_bc.T.tocsr()

    g_np = np.asarray(g)
    # Zero out gradient at BC DOFs (solution is prescribed there)
    g_adj = g_np.copy()
    g_adj[np.asarray(bc_dofs)] = 0.0

    lam_np = _solve_scipy(KT_bc, g_adj, tol=tol, maxiter=maxiter)
    lam = jnp.array(lam_np)

    # dL/d(coeff_k[e]) = -lam[elem_e]^T @ ke_ref_k @ x[elem_e]
    x_e = x[elements]      # (n_elem, npe)
    lam_e = lam[elements]   # (n_elem, npe)

    grad_coeffs = []
    for ke_ref in ke_refs:
        Kx_e = x_e @ ke_ref.T  # (n_elem, 4)
        dc = -jnp.sum(lam_e * Kx_e, axis=1)  # (n_elem,)
        grad_coeffs.append(dc)

    # dL/d(rhs) = lambda (free DOFs only)
    bc_mask_np = np.zeros(n_nodes)
    bc_mask_np[np.asarray(bc_dofs)] = 1.0
    grad_rhs = lam * jnp.array(1.0 - bc_mask_np)

    return (None, tuple(grad_coeffs), grad_rhs, None, None, None, None, None, None)


solve_scalar.defvjp(solve_scalar_fwd, solve_scalar_bwd)


@custom_vjp
def solve_elast(dofs_e, ke_ref, coeff, rhs, n_dof,
                bc_dofs, bc_vals, tol=1e-10, maxiter=2000):
    """Solve elasticity FEM: K*d = rhs with Dirichlet BCs."""
    rows, cols, vals = _build_triplets_elast(dofs_e, ke_ref, coeff, n_dof)
    K_bc, rhs_corr = _apply_bc_and_build(rows, cols, vals, n_dof,
                                          bc_dofs, bc_vals)
    rhs_np = np.asarray(rhs) - rhs_corr
    rhs_np[np.asarray(bc_dofs)] = np.asarray(bc_vals)
    d_np = _solve_scipy(K_bc, rhs_np, tol=tol, maxiter=maxiter, symmetric=True)
    return jnp.array(d_np)


def solve_elast_fwd(dofs_e, ke_ref, coeff, rhs, n_dof,
                    bc_dofs, bc_vals, tol=1e-10, maxiter=2000):
    d = solve_elast(dofs_e, ke_ref, coeff, rhs, n_dof,
                    bc_dofs, bc_vals, tol=tol, maxiter=maxiter)
    return d, (dofs_e, ke_ref, coeff, rhs, n_dof, bc_dofs, bc_vals, d, tol, maxiter)


def solve_elast_bwd(res, g):
    """Adjoint solve for elasticity (symmetric K => K^T = K)."""
    dofs_e, ke_ref, coeff, rhs, n_dof, bc_dofs, bc_vals, d, tol, maxiter = res

    rows, cols, vals = _build_triplets_elast(dofs_e, ke_ref, coeff, n_dof)
    K_bc, _ = _apply_bc_and_build(rows, cols, vals, n_dof, bc_dofs, bc_vals)

    g_np = np.asarray(g)
    g_adj = g_np.copy()
    g_adj[np.asarray(bc_dofs)] = 0.0

    # K is symmetric for elasticity, so K^T = K
    lam_np = _solve_scipy(K_bc, g_adj, tol=tol, maxiter=maxiter, symmetric=True)
    lam = jnp.array(lam_np)

    # dL/d(coeff[e]) = -lam[dofs_e]^T @ ke_ref @ d[dofs_e]
    d_e = d[dofs_e]       # (n_elem, ndpe)
    lam_e = lam[dofs_e]   # (n_elem, ndpe)
    Kd_e = d_e @ ke_ref.T # (n_elem, ndpe)
    grad_coeff = -jnp.sum(lam_e * Kd_e, axis=1)  # (n_elem,)

    bc_mask_np = np.zeros(n_dof)
    bc_mask_np[np.asarray(bc_dofs)] = 1.0
    grad_rhs = lam * jnp.array(1.0 - bc_mask_np)

    return (None, None, grad_coeff, grad_rhs, None, None, None, None, None)


solve_elast.defvjp(solve_elast_fwd, solve_elast_bwd)
