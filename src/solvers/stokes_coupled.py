"""Coupled Stokes-Brinkman solver with Taylor-Hood Q2-Q1 elements.

Solves the saddle-point system:
    [A   B^T] [u]   [f]
    [B    0 ] [p] = [0]

where:
    A = mu * K_vel + alpha(rho) * M_vel   (velocity block, SPD)
    B = [B_x | B_y | B_z]                 (divergence operator)
    u = [u_x; u_y; u_z]                   (velocity vector)
    p                                      (pressure)

Solution via Schur complement:
    1. S p = B A^{-1} f,  where S = B A^{-1} B^T
    2. A u = f - B^T p

The Schur complement is solved iteratively (CG) with matrix-free
matvec (each application requires solving with A, which decomposes
into 3 identical scalar solves).

All wrapped with jax.custom_vjp for automatic differentiation.
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax import custom_vjp
from scipy import sparse as sp
from scipy.sparse import linalg as spla


# ============================================================
# Borrvall-Petersson inverse permeability
# ============================================================

def inverse_permeability(rho, alpha_max=2.5e4, q=0.1):
    """Compute Borrvall-Petersson inverse permeability.

    alpha(rho) = alpha_max * rho * (1 + q) / ((1 - rho) + q)

    rho=0 (fluid): alpha -> 0
    rho=1 (solid): alpha -> alpha_max * (1+q)/q
    """
    return alpha_max * rho * (1.0 + q) / ((1.0 - rho) + q)


# ============================================================
# Assembly helpers
# ============================================================

def _assemble_velocity_block(vel_elements, Ke_vel, Me_vel, mu, alpha_e, n_vel_nodes):
    """Assemble scalar velocity stiffness: A_s = mu*K + alpha*M.

    Since A is block-diagonal (same for u,v,w), we only need one
    n_vel_nodes x n_vel_nodes matrix. Applied to each component.

    Returns scipy CSR matrix.
    """
    elem_np = np.asarray(vel_elements)  # (n_elem, 27)
    n_elem, npe = elem_np.shape
    Ke_np = np.asarray(Ke_vel)
    Me_np = np.asarray(Me_vel)
    mu_np = np.float64(mu)
    alpha_np = np.asarray(alpha_e)  # (n_elem,)

    # Build triplets
    rows = np.repeat(elem_np[:, :, None], npe, axis=2).ravel()
    cols = np.repeat(elem_np[:, None, :], npe, axis=1).ravel()

    # A_e = mu * Ke + alpha_e * Me
    A_e = mu_np * Ke_np[None, :, :] + alpha_np[:, None, None] * Me_np[None, :, :]
    vals = A_e.ravel()

    A_s = sp.csr_matrix((vals, (rows, cols)), shape=(n_vel_nodes, n_vel_nodes))
    A_s.sum_duplicates()
    return A_s


def _assemble_divergence_block(vel_elements, pres_elements, Be_x, Be_y, Be_z,
                                n_vel_nodes, n_pres_nodes):
    """Assemble divergence operator B (n_pres_nodes, 3*n_vel_nodes).

    B = [B_x | B_y | B_z]

    where B_alpha[i,j] = sum_e Be_alpha[local_pres_i, local_vel_j]

    Returns scipy CSR matrix of shape (n_pres, 3*n_vel).
    """
    vel_np = np.asarray(vel_elements)   # (n_elem, 27)
    pres_np = np.asarray(pres_elements)  # (n_elem, 8)
    n_elem = vel_np.shape[0]
    npe_v, npe_p = 27, 8

    rows_list, cols_list, vals_list = [], [], []

    for comp, Be_comp in enumerate([Be_x, Be_y, Be_z]):
        Be_np = np.asarray(Be_comp)  # (8, 27)

        # Row indices: pressure DOFs
        r = np.repeat(pres_np[:, :, None], npe_v, axis=2)  # (n_elem, 8, 27)
        # Col indices: velocity DOFs offset by component
        c = np.repeat(vel_np[:, None, :], npe_p, axis=1)   # (n_elem, 8, 27)
        c = c + comp * n_vel_nodes  # offset for u/v/w component

        # Values
        v = np.broadcast_to(Be_np[None, :, :], (n_elem, npe_p, npe_v))

        rows_list.append(r.ravel())
        cols_list.append(c.ravel())
        vals_list.append(v.ravel())

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)

    n_vel_dofs = 3 * n_vel_nodes
    B = sp.csr_matrix((vals, (rows, cols)), shape=(n_pres_nodes, n_vel_dofs))
    B.sum_duplicates()
    return B


def _assemble_pressure_mass(pres_elements, Me_pres, n_pres_nodes):
    """Assemble pressure mass matrix for Schur complement preconditioner."""
    pres_np = np.asarray(pres_elements)
    npe = 8
    n_elem = pres_np.shape[0]

    rows = np.repeat(pres_np[:, :, None], npe, axis=2).ravel()
    cols = np.repeat(pres_np[:, None, :], npe, axis=1).ravel()
    vals = np.broadcast_to(np.asarray(Me_pres)[None, :, :],
                           (n_elem, npe, npe)).ravel()

    Mp = sp.csr_matrix((vals, (rows, cols)), shape=(n_pres_nodes, n_pres_nodes))
    Mp.sum_duplicates()
    return Mp


# ============================================================
# Dirichlet BC application
# ============================================================

def _apply_vel_bcs(A_s, bc_dofs_comp, bc_vals_comp, n_vel_nodes):
    """Apply Dirichlet BCs to scalar velocity block.

    Returns modified A and RHS correction vector.
    """
    bc_d = np.asarray(bc_dofs_comp)
    bc_v = np.asarray(bc_vals_comp)

    if len(bc_d) == 0:
        return A_s, np.zeros(n_vel_nodes)

    # RHS correction
    rhs_corr = np.asarray(A_s[:, bc_d] @ bc_v).ravel()

    # Zero BC rows/cols, add identity — vectorized CSR approach
    A_csc = A_s.tocsc()
    # Zero columns
    bc_set = set(bc_d.tolist())
    col_mask = np.ones(A_csc.shape[1], dtype=bool)
    col_mask[bc_d] = False
    D_col = sp.diags(col_mask.astype(float))
    A_mod = (D_col @ A_csc.T).T.tocsr()  # Zero columns via D @ A^T transpose trick
    # Zero rows
    row_mask = np.ones(A_mod.shape[0], dtype=bool)
    row_mask[bc_d] = False
    D_row = sp.diags(row_mask.astype(float))
    A_mod = D_row @ A_mod
    # Add identity at BC DOFs
    bc_identity = sp.csr_matrix(
        (np.ones(len(bc_d)), (bc_d, bc_d)),
        shape=A_mod.shape)
    A_mod = A_mod + bc_identity

    return A_mod.tocsr(), rhs_corr


def _apply_pres_bcs(B, BT, bc_p_dofs, n_pres_nodes, n_vel_dofs):
    """Zero out pressure BC rows in B and corresponding columns in B^T."""
    bc_d = np.asarray(bc_p_dofs)
    if len(bc_d) == 0:
        return B, BT

    # Zero rows in B via diagonal mask
    row_mask = np.ones(n_pres_nodes, dtype=float)
    row_mask[bc_d] = 0.0
    D_row = sp.diags(row_mask)
    B_mod = (D_row @ B).tocsr()

    # Zero columns in BT via diagonal mask
    col_mask = np.ones(n_pres_nodes, dtype=float)
    col_mask[bc_d] = 0.0
    D_col = sp.diags(col_mask)
    BT_mod = (BT @ D_col).tocsr()

    return B_mod, BT_mod


# ============================================================
# Schur complement solver
# ============================================================

class _VelocitySolver:
    """Cached velocity block solver — factorize once, solve many times.

    Strategy by size:
      < LU_THRESHOLD:  sparse LU (exact, fastest for small systems)
      >= LU_THRESHOLD: AMG-preconditioned CG (scales to 100K+ DOFs)
      fallback:        ILU-preconditioned CG or direct spsolve
    """
    LU_THRESHOLD = 50000  # Switch from LU to AMG+CG above this DOF count

    def __init__(self, A_csr, tol=1e-10):
        self.A = A_csr.tocsc()
        self.n = A_csr.shape[0]
        self.tol = tol
        self._lu = None
        self._amg = None
        self._M = None

        if self.n < self.LU_THRESHOLD:
            self._lu = spla.splu(self.A)
        else:
            # Try AMG preconditioner (best for large scalar elliptic systems)
            try:
                import pyamg
                self._amg = pyamg.smoothed_aggregation_solver(
                    self.A.tocsr(),
                    max_coarse=500,
                    max_levels=10,
                )
                self._M = self._amg.aspreconditioner(cycle='V')
            except Exception:
                # Fallback to ILU
                try:
                    ilu = spla.spilu(self.A, fill_factor=10)
                    self._M = spla.LinearOperator(
                        (self.n, self.n), matvec=ilu.solve)
                except Exception:
                    pass

    def solve(self, rhs):
        """Solve A @ x = rhs using cached factorization."""
        if self._lu is not None:
            return self._lu.solve(rhs)

        if self._M is not None:
            x, info = spla.cg(self.A, rhs, M=self._M,
                              atol=self.tol, maxiter=2000)
            if info == 0:
                return x

        # Ultimate fallback
        return spla.spsolve(self.A.tocsr(), rhs)


def solve_stokes_schur(A_s_bc, B, BT, f_vel, n_vel_nodes, n_pres_nodes,
                        bc_vel_dofs, bc_vel_vals, bc_p_dofs,
                        Mp=None, mu=1.0, tol=1e-10, maxiter=200):
    """Solve coupled Stokes system via Schur complement.

    System: [A B^T; B 0] [u; p] = [f; 0]
    where A = blkdiag(A_s, A_s, A_s) and u = [u_x; u_y; u_z].

    Uses cached LU/ILU factorization for the velocity block A_s to avoid
    re-factorizing on every Schur CG iteration.

    Returns:
        u_vel: (3*n_vel_nodes,) velocity solution
        pressure: (n_pres_nodes,) pressure solution
    """
    n_vel = n_vel_nodes
    n_pres = n_pres_nodes

    # Pre-factorize A_s once (reused in all subsequent solves)
    vel_solver = _VelocitySolver(A_s_bc, tol=tol)

    # Step 1: Compute A^{-1} f for each velocity component
    Ainv_f = np.zeros(3 * n_vel)
    for comp in range(3):
        f_comp = f_vel[comp * n_vel:(comp + 1) * n_vel]
        Ainv_f[comp * n_vel:(comp + 1) * n_vel] = vel_solver.solve(f_comp)

    # Step 2: Schur complement RHS: rhs_p = B @ A^{-1} @ f
    rhs_p = B @ Ainv_f
    bc_p = np.asarray(bc_p_dofs)
    rhs_p[bc_p] = 0.0

    # Step 3: Solve S @ p = rhs_p  where S = B A^{-1} B^T (matrix-free)
    def schur_matvec(p_trial):
        bt_p = BT @ p_trial
        Ainv_bt_p = np.zeros(3 * n_vel)
        for comp in range(3):
            rhs_comp = bt_p[comp * n_vel:(comp + 1) * n_vel].copy()
            bc_d = np.asarray(bc_vel_dofs[comp])
            rhs_comp[bc_d] = 0.0
            Ainv_bt_p[comp * n_vel:(comp + 1) * n_vel] = \
                vel_solver.solve(rhs_comp)
        result = B @ Ainv_bt_p
        result[bc_p] = p_trial[bc_p]
        return result

    S_op = spla.LinearOperator((n_pres, n_pres), matvec=schur_matvec)

    # Preconditioner: BFBt (B diag(A)^{-1} B^T) — appropriate for Brinkman.
    # Falls back to unpreconditioned CG if BFBt is singular.
    M_prec = None
    try:
        diag_A = A_s_bc.diagonal()
        diag_A_inv = 1.0 / np.maximum(diag_A, 1e-15)
        D_inv_full = sp.diags(np.tile(diag_A_inv, 3))
        S_approx = B @ D_inv_full @ BT
        # Regularize pressure BC rows
        if len(bc_p) > 0:
            S_approx = S_approx.tolil()
            for d in bc_p:
                S_approx[d, :] = 0
                S_approx[d, d] = 1.0
            S_approx = S_approx.tocsc()
        S_approx_lu = spla.splu(S_approx.tocsc())
        def bfbt_prec(x):
            return S_approx_lu.solve(x)
        M_prec = spla.LinearOperator((n_pres, n_pres), matvec=bfbt_prec)
    except Exception:
        pass  # Fall back to unpreconditioned CG

    # CG for Schur complement (S is SPD)
    pressure, info = spla.cg(S_op, rhs_p, M=M_prec, atol=tol, maxiter=maxiter)
    if info != 0:
        # Retry without preconditioner
        pressure, info = spla.cg(S_op, rhs_p, atol=tol, maxiter=maxiter * 3)
    if info != 0:
        # Last resort: GMRES
        pressure, info = spla.gmres(S_op, rhs_p, atol=tol,
                                     maxiter=maxiter, restart=50)

    pressure[bc_p] = 0.0

    # Step 4: Back-substitute velocity: A u = f - B^T p
    bt_p = BT @ pressure
    u_vel = np.zeros(3 * n_vel)
    for comp in range(3):
        rhs_comp = f_vel[comp * n_vel:(comp + 1) * n_vel] - \
                   bt_p[comp * n_vel:(comp + 1) * n_vel]
        bc_d = np.asarray(bc_vel_dofs[comp])
        bc_v = np.asarray(bc_vel_vals[comp])
        rhs_comp[bc_d] = bc_v
        u_vel[comp * n_vel:(comp + 1) * n_vel] = vel_solver.solve(rhs_comp)

    return u_vel, pressure


# ============================================================
# Main solver: JAX-compatible wrapper with custom_vjp
# ============================================================

@custom_vjp
def solve_stokes_coupled(vel_elements, pres_elements,
                          rho, n_vel_nodes, n_pres_nodes,
                          Ke_vel, Me_vel, Be_x, Be_y, Be_z, Me_pres,
                          bc_config, mu=1e-3, alpha_max=2.5e4, q_brink=0.1):
    """Solve coupled Stokes-Brinkman with Taylor-Hood Q2-Q1.

    Args:
        vel_elements: (n_elem, 27) Q2 connectivity
        pres_elements: (n_elem, 8) Q1 connectivity
        rho: (n_elem,) design densities
        n_vel_nodes, n_pres_nodes: node counts
        Ke_vel, Me_vel: (27,27) reference velocity matrices
        Be_x, Be_y, Be_z: (8,27) coupling matrices
        Me_pres: (8,8) pressure mass
        bc_config: dict with inlet/outlet/wall nodes and inlet_velocity
        mu: dynamic viscosity
        alpha_max: max inverse permeability
        q_brink: Brinkman convexity parameter

    Returns:
        u_vel: (n_vel_nodes,) x-velocity at Q2 nodes
        v_vel: (n_vel_nodes,) y-velocity
        w_vel: (n_vel_nodes,) z-velocity
        pressure: (n_pres_nodes,) pressure at Q1 nodes
        pressure_drop: scalar (Brinkman-based estimate)
    """
    # Inverse permeability per element
    alpha_e = inverse_permeability(rho, alpha_max, q_brink)

    # Assemble scalar velocity block A_s = mu*K + alpha*M
    A_s = _assemble_velocity_block(vel_elements, Ke_vel, Me_vel, mu, alpha_e,
                                    n_vel_nodes)

    # Assemble divergence operator B
    B = _assemble_divergence_block(vel_elements, pres_elements,
                                    Be_x, Be_y, Be_z,
                                    n_vel_nodes, n_pres_nodes)
    BT = B.T.tocsr()

    # Assemble pressure mass matrix
    Mp = _assemble_pressure_mass(pres_elements, Me_pres, n_pres_nodes)

    # Setup boundary conditions
    inlet = np.asarray(bc_config['inlet_nodes'])
    outlet = np.asarray(bc_config['outlet_nodes'])
    walls = np.asarray(bc_config['walls'])
    u_in = float(bc_config['inlet_velocity'])

    all_bc = np.unique(np.concatenate([inlet, outlet, walls]))

    # Per-component velocity BCs
    # u (x-component): inlet=u_in, outlet/walls=0
    bc_u_dofs = all_bc
    bc_u_vals = np.zeros(len(all_bc))
    inlet_mask = np.isin(all_bc, inlet)
    bc_u_vals[inlet_mask] = u_in

    # v,w: zero on all boundaries
    bc_v_dofs = all_bc
    bc_v_vals = np.zeros(len(all_bc))
    bc_w_dofs = all_bc
    bc_w_vals = np.zeros(len(all_bc))

    bc_vel_dofs = [bc_u_dofs, bc_v_dofs, bc_w_dofs]
    bc_vel_vals = [bc_u_vals, bc_v_vals, bc_w_vals]

    # Apply BCs to A
    A_s_bc, rhs_corr_u = _apply_vel_bcs(A_s, bc_u_dofs, bc_u_vals, n_vel_nodes)
    # v and w have same BC structure (all zero on boundaries)
    _, rhs_corr_v = _apply_vel_bcs(A_s, bc_v_dofs, bc_v_vals, n_vel_nodes)
    _, rhs_corr_w = _apply_vel_bcs(A_s, bc_w_dofs, bc_w_vals, n_vel_nodes)

    # Note: A_s_bc is the same for all components (same BC DOFs)
    # The rhs corrections differ because inlet u ≠ 0 but v=w=0

    # Build velocity RHS: f = -rhs_correction (from BC application)
    f_u = -rhs_corr_u
    f_u[bc_u_dofs] = bc_u_vals
    f_v = -rhs_corr_v
    f_v[bc_v_dofs] = bc_v_vals
    f_w = -rhs_corr_w
    f_w[bc_w_dofs] = bc_w_vals
    f_vel = np.concatenate([f_u, f_v, f_w])

    # Pressure BCs
    # Pressure outlet nodes in Q1 space
    pres_outlet = np.asarray(bc_config.get('pres_outlet_nodes', np.array([], dtype=int)))
    if len(pres_outlet) == 0:
        # Default: use the mapping if not provided
        # We need outlet nodes in Q1 numbering
        pres_outlet = bc_config.get('pres_outlet', np.array([], dtype=int))

    # Zero rows in B and B^T for pressure BCs
    B_bc, BT_bc = _apply_pres_bcs(B, BT, pres_outlet, n_pres_nodes, 3 * n_vel_nodes)

    # Solve
    u_sol, p_sol = solve_stokes_schur(
        A_s_bc, B_bc, BT_bc, f_vel,
        n_vel_nodes, n_pres_nodes,
        bc_vel_dofs, bc_vel_vals, pres_outlet,
        Mp=Mp, mu=mu, tol=1e-10, maxiter=200
    )

    # Extract velocity components
    u_vel = jnp.array(u_sol[:n_vel_nodes])
    v_vel = jnp.array(u_sol[n_vel_nodes:2 * n_vel_nodes])
    w_vel = jnp.array(u_sol[2 * n_vel_nodes:])
    pressure = jnp.array(p_sol)

    # Pressure drop estimate (Brinkman-based)
    vel_elem = vel_elements
    alpha_e_jnp = jnp.array(np.asarray(alpha_e))
    u_e = jnp.mean(u_vel[vel_elem], axis=1)
    v_e = jnp.mean(v_vel[vel_elem], axis=1)
    w_e = jnp.mean(w_vel[vel_elem], axis=1)
    speed_sq = u_e ** 2 + v_e ** 2 + w_e ** 2
    n_elem = vel_elements.shape[0]
    pressure_drop = jnp.sum(alpha_e_jnp * speed_sq) / n_elem

    return u_vel, v_vel, w_vel, pressure, pressure_drop


# ============================================================
# Custom VJP for AD
# ============================================================

def solve_stokes_coupled_fwd(vel_elements, pres_elements,
                              rho, n_vel_nodes, n_pres_nodes,
                              Ke_vel, Me_vel, Be_x, Be_y, Be_z, Me_pres,
                              bc_config, mu, alpha_max, q_brink):
    result = solve_stokes_coupled(
        vel_elements, pres_elements,
        rho, n_vel_nodes, n_pres_nodes,
        Ke_vel, Me_vel, Be_x, Be_y, Be_z, Me_pres,
        bc_config, mu, alpha_max, q_brink)

    u_vel, v_vel, w_vel, pressure, pressure_drop = result
    residuals = (vel_elements, pres_elements, rho,
                 n_vel_nodes, n_pres_nodes,
                 Ke_vel, Me_vel, Be_x, Be_y, Be_z, Me_pres,
                 bc_config, mu, alpha_max, q_brink,
                 u_vel, v_vel, w_vel, pressure)
    return result, residuals


def solve_stokes_coupled_bwd(residuals, g):
    """Backward pass: adjoint solve for dL/d(rho).

    The saddle-point system is symmetric, so the adjoint system
    has the same structure:
        [A  B^T] [lam_u]   [g_u]
        [B   0 ] [lam_p] = [g_p]

    Then: dL/d(alpha_e) = -lam_u^T @ M_vel_e @ u_e  (per component)
    And: dL/d(rho) = dL/d(alpha) * d(alpha)/d(rho) + direct dp/drho term
    """
    (vel_elements, pres_elements, rho,
     n_vel_nodes, n_pres_nodes,
     Ke_vel, Me_vel, Be_x, Be_y, Be_z, Me_pres,
     bc_config, mu, alpha_max, q_brink,
     u_vel, v_vel, w_vel, pressure) = residuals

    g_u, g_v, g_w, g_p, g_dp = g

    # Reassemble the system (same as forward)
    alpha_e = inverse_permeability(rho, alpha_max, q_brink)
    A_s = _assemble_velocity_block(vel_elements, Ke_vel, Me_vel, mu, alpha_e,
                                    n_vel_nodes)
    B = _assemble_divergence_block(vel_elements, pres_elements,
                                    Be_x, Be_y, Be_z,
                                    n_vel_nodes, n_pres_nodes)
    BT = B.T.tocsr()
    Mp = _assemble_pressure_mass(pres_elements, Me_pres, n_pres_nodes)

    # Setup BCs (same as forward)
    inlet = np.asarray(bc_config['inlet_nodes'])
    outlet = np.asarray(bc_config['outlet_nodes'])
    walls = np.asarray(bc_config['walls'])
    all_bc = np.unique(np.concatenate([inlet, outlet, walls]))

    bc_vel_dofs = [all_bc, all_bc, all_bc]
    # All zeros for adjoint (homogeneous BCs)
    bc_vel_vals_adj = [np.zeros(len(all_bc))] * 3

    A_s_bc, _ = _apply_vel_bcs(A_s, all_bc, np.zeros(len(all_bc)), n_vel_nodes)

    pres_outlet = np.asarray(bc_config.get('pres_outlet_nodes', np.array([], dtype=int)))
    if len(pres_outlet) == 0:
        pres_outlet = np.asarray(bc_config.get('pres_outlet', np.array([], dtype=int)))
    B_bc, BT_bc = _apply_pres_bcs(B, BT, pres_outlet, n_pres_nodes, 3 * n_vel_nodes)

    # Build adjoint RHS (copy because JAX arrays are read-only)
    g_u_np = np.array(g_u, copy=True)
    g_v_np = np.array(g_v, copy=True)
    g_w_np = np.array(g_w, copy=True)
    g_p_np = np.array(g_p, copy=True)

    # Add pressure_drop gradient through velocity to adjoint RHS.
    # dp = sum_e(alpha_e * mean(u_e)^2 + mean(v_e)^2 + mean(w_e)^2)) / n_elem
    # d(dp)/d(u_vel[j]) = sum_{e: j in elem_e} alpha_e * 2*mean(u_e) / (27*n_elem)
    g_dp_val = float(g_dp)
    if g_dp_val != 0.0:
        n_elem = vel_elements.shape[0]
        vel_elem_np = np.asarray(vel_elements)
        alpha_e_np = np.asarray(alpha_e)
        u_e_mean = np.mean(np.asarray(u_vel)[vel_elem_np], axis=1)
        v_e_mean = np.mean(np.asarray(v_vel)[vel_elem_np], axis=1)
        w_e_mean = np.mean(np.asarray(w_vel)[vel_elem_np], axis=1)

        coeff = g_dp_val * 2.0 / (27.0 * n_elem)
        # Per-element contribution to each of its 27 nodes
        du = (coeff * alpha_e_np * u_e_mean)[:, None] * np.ones((1, 27))
        dv = (coeff * alpha_e_np * v_e_mean)[:, None] * np.ones((1, 27))
        dw = (coeff * alpha_e_np * w_e_mean)[:, None] * np.ones((1, 27))
        np.add.at(g_u_np, vel_elem_np, du)
        np.add.at(g_v_np, vel_elem_np, dv)
        np.add.at(g_w_np, vel_elem_np, dw)

    # Zero gradient at BC DOFs
    g_u_np[all_bc] = 0.0
    g_v_np[all_bc] = 0.0
    g_w_np[all_bc] = 0.0
    g_p_np[pres_outlet] = 0.0

    g_vel = np.concatenate([g_u_np, g_v_np, g_w_np])

    # Solve adjoint saddle-point system
    lam_vel, lam_p = solve_stokes_schur(
        A_s_bc, B_bc, BT_bc, g_vel,
        n_vel_nodes, n_pres_nodes,
        bc_vel_dofs, bc_vel_vals_adj, pres_outlet,
        Mp=Mp, mu=mu, tol=1e-10, maxiter=200
    )

    lam_u = jnp.array(lam_vel[:n_vel_nodes])
    lam_v = jnp.array(lam_vel[n_vel_nodes:2 * n_vel_nodes])
    lam_w = jnp.array(lam_vel[2 * n_vel_nodes:])

    # Gradient w.r.t. alpha_e:
    # dL/d(alpha_e) = -sum over components of: lam_comp^T @ Me_vel @ u_comp
    #              = -sum_comp [lam_comp[elem] @ Me_vel @ u_comp[elem]]
    vel_elem = np.asarray(vel_elements)
    Me_np = np.asarray(Me_vel)

    u_e = u_vel[vel_elem]     # (n_elem, 27)
    v_e = v_vel[vel_elem]
    w_e = w_vel[vel_elem]
    lu_e = lam_u[vel_elem]
    lv_e = lam_v[vel_elem]
    lw_e = lam_w[vel_elem]

    # M_vel @ u_e for each element
    Mu_e = u_e @ Me_np.T   # (n_elem, 27)
    Mv_e = v_e @ Me_np.T
    Mw_e = w_e @ Me_np.T

    grad_alpha = -(jnp.sum(lu_e * Mu_e, axis=1) +
                   jnp.sum(lv_e * Mv_e, axis=1) +
                   jnp.sum(lw_e * Mw_e, axis=1))

    # Chain rule: dL/d(rho) = dL/d(alpha) * d(alpha)/d(rho)
    # alpha = alpha_max * rho * (1+q) / ((1-rho) + q)
    # d(alpha)/d(rho) = alpha_max * (1+q)^2 / ((1-rho) + q)^2
    q = q_brink
    dalpha_drho = alpha_max * (1.0 + q) ** 2 / ((1.0 - rho) + q) ** 2

    grad_rho_from_stokes = grad_alpha * dalpha_drho

    # Gradient from pressure_drop term (direct dependence on alpha and u)
    # dp = sum(alpha_e * speed_sq_e) / n_elem
    # d(dp)/d(rho) via alpha: g_dp * speed_sq_e / n_elem * dalpha/drho
    n_elem = vel_elements.shape[0]
    u_e_mean = jnp.mean(u_vel[vel_elements], axis=1)
    v_e_mean = jnp.mean(v_vel[vel_elements], axis=1)
    w_e_mean = jnp.mean(w_vel[vel_elements], axis=1)
    speed_sq = u_e_mean ** 2 + v_e_mean ** 2 + w_e_mean ** 2

    grad_rho_from_dp = g_dp * speed_sq / n_elem * dalpha_drho

    grad_rho = grad_rho_from_stokes + grad_rho_from_dp

    # Return: no grad for static args, grad for rho only
    return (None, None,  # vel_elements, pres_elements
            grad_rho,    # rho
            None, None,  # n_vel_nodes, n_pres_nodes
            None, None, None, None, None, None,  # Ke, Me, Be_x/y/z, Me_pres
            None,        # bc_config
            None, None, None)  # mu, alpha_max, q_brink


solve_stokes_coupled.defvjp(solve_stokes_coupled_fwd, solve_stokes_coupled_bwd)


# ============================================================
# Divergence metric
# ============================================================

def compute_divergence_metric(u_vel, v_vel, w_vel, vel_elements,
                               pres_elements, Be_x, Be_y, Be_z,
                               n_vel_nodes, n_pres_nodes):
    """Compute ||div(u)||_2 / ||u||_2 using the assembled B matrix.

    Returns (div_norm, vel_norm, ratio).
    """
    B = _assemble_divergence_block(
        np.asarray(vel_elements), np.asarray(pres_elements),
        np.asarray(Be_x), np.asarray(Be_y), np.asarray(Be_z),
        n_vel_nodes, n_pres_nodes)

    u_vec = np.concatenate([np.asarray(u_vel), np.asarray(v_vel), np.asarray(w_vel)])
    div_u = B @ u_vec

    div_norm = np.linalg.norm(div_u)
    vel_norm = np.linalg.norm(u_vec)
    ratio = div_norm / (vel_norm + 1e-30)

    return div_norm, vel_norm, ratio
