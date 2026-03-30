"""GPU-native JAX Schur complement Stokes-Brinkman solver (Q2-Q1).

Drop-in replacement for stokes_coupled.py using JAX-native CG
with matrix-free element-level matvec operations.

Runs on GPU (or CPU) without scipy dependency in the solve path.
Uses jax.custom_vjp for automatic differentiation compatibility.

Key design:
  - Velocity block A_s = mu*K_vel + alpha*M_vel is applied matrix-free
  - B @ x and B^T @ x are element-level (matrix-free, no dense storage)
  - Inner velocity CG uses Jacobi preconditioning
  - Schur complement S = B A^{-1} B^T applied via nested CG
  - BFBt preconditioner: diag(B diag(A)^{-1} B^T) assembled once
  - All CG via jax.lax.while_loop (no tracing issues)
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax import custom_vjp

from .gpu_solve import _cg_solve
from .stokes_coupled import inverse_permeability


# ============================================================
# Matrix-free velocity block matvec
# ============================================================

def _vel_block_matvec(x, vel_elements, Ke_vel, Me_vel, mu, alpha_e,
                      n_vel_nodes, bc_dofs):
    """(mu*K + alpha*M) @ x with BC elimination, GPU-compatible.

    Operates on a single velocity component (scalar field on Q2 nodes).
    BC DOFs get identity rows (x[bc] passed through).
    """
    # Zero BC DOFs in input to eliminate BC column contributions
    x_mod = x.at[bc_dofs].set(0.0)

    x_e = x_mod[vel_elements]  # (n_elem, 27)

    # mu * K @ x + alpha * M @ x
    Kx_e = mu * jnp.einsum('ij,nj->ni', Ke_vel, x_e)  # (n_elem, 27)
    Mx_e = alpha_e[:, None] * jnp.einsum('ij,nj->ni', Me_vel, x_e)

    result = jnp.zeros(n_vel_nodes)
    result = result.at[vel_elements].add(Kx_e + Mx_e)

    # BC rows: identity
    result = result.at[bc_dofs].set(x[bc_dofs])
    return result


def _vel_block_diagonal(vel_elements, Ke_vel, Me_vel, mu, alpha_e,
                        n_vel_nodes, bc_dofs):
    """Diagonal of A_s = mu*K + alpha*M for Jacobi preconditioning."""
    ke_diag = jnp.diag(Ke_vel)  # (27,)
    me_diag = jnp.diag(Me_vel)  # (27,)

    diag = jnp.zeros(n_vel_nodes)
    diag = diag.at[vel_elements].add(
        mu * ke_diag[None, :] + alpha_e[:, None] * me_diag[None, :])
    diag = diag.at[bc_dofs].set(1.0)
    return jnp.where(jnp.abs(diag) > 1e-30, diag, 1.0)


# ============================================================
# BC RHS correction for velocity block
# ============================================================

def _vel_bc_rhs_correction(vel_elements, Ke_vel, Me_vel, mu, alpha_e,
                           n_vel_nodes, bc_dofs, bc_vals):
    """Compute A_s[:, bc_dofs] @ bc_vals for RHS correction."""
    bc_vec = jnp.zeros(n_vel_nodes).at[bc_dofs].set(bc_vals)
    x_e = bc_vec[vel_elements]  # (n_elem, 27)

    Kx_e = mu * jnp.einsum('ij,nj->ni', Ke_vel, x_e)
    Mx_e = alpha_e[:, None] * jnp.einsum('ij,nj->ni', Me_vel, x_e)

    correction = jnp.zeros(n_vel_nodes)
    correction = correction.at[vel_elements].add(Kx_e + Mx_e)
    return correction


# ============================================================
# Inner velocity CG solver
# ============================================================

def _solve_velocity_component(rhs, vel_elements, Ke_vel, Me_vel, mu, alpha_e,
                              n_vel_nodes, bc_dofs, bc_vals, diag_precond,
                              tol=1e-10, maxiter=3000):
    """Solve A_s @ x = rhs for one velocity component using CG on GPU."""
    # RHS correction for BCs
    rhs_corr = _vel_bc_rhs_correction(
        vel_elements, Ke_vel, Me_vel, mu, alpha_e,
        n_vel_nodes, bc_dofs, bc_vals)
    rhs_mod = rhs - rhs_corr
    rhs_mod = rhs_mod.at[bc_dofs].set(bc_vals)

    matvec = lambda x: _vel_block_matvec(
        x, vel_elements, Ke_vel, Me_vel, mu, alpha_e, n_vel_nodes, bc_dofs)

    x = _cg_solve(matvec, rhs_mod, precond_diag=diag_precond,
                  tol=tol, maxiter=maxiter)
    return x


# ============================================================
# Matrix-free B @ x and B^T @ x (element-level)
# ============================================================

def _B_matvec(x_u, x_v, x_w, vel_elements, pres_elements,
              Be_x, Be_y, Be_z, n_pres_nodes):
    """B @ [x_u; x_v; x_w] via element-level scatter.

    B = [B_x | B_y | B_z], shape (n_pres, 3*n_vel).
    Result: (n_pres,)
    """
    # Gather velocity DOFs per element
    xu_e = x_u[vel_elements]  # (n_elem, 27)
    xv_e = x_v[vel_elements]
    xw_e = x_w[vel_elements]

    # B_comp @ x_comp per element: Be_comp (8,27) @ x_e (n_elem,27) -> (n_elem,8)
    Bx_e = jnp.einsum('ij,nj->ni', Be_x, xu_e)  # (n_elem, 8)
    By_e = jnp.einsum('ij,nj->ni', Be_y, xv_e)
    Bz_e = jnp.einsum('ij,nj->ni', Be_z, xw_e)

    result = jnp.zeros(n_pres_nodes)
    result = result.at[pres_elements].add(Bx_e + By_e + Bz_e)
    return result


def _BT_matvec(p, vel_elements, pres_elements,
               Be_x, Be_y, Be_z, n_vel_nodes):
    """B^T @ p, returning 3 components separately.

    Returns: (bt_x, bt_y, bt_z) each (n_vel,)
    """
    p_e = p[pres_elements]  # (n_elem, 8)

    # Be_comp^T @ p_e for each component
    # Be_comp: (8, 27), transpose is (27, 8)
    # (27, 8) @ (n_elem, 8)^T -> but we want per-element
    # einsum: 'ji,nj->ni' means sum over j: Be[j,i] * p_e[n,j] = BT[i] * p[j]
    BTp_x_e = jnp.einsum('ji,nj->ni', Be_x, p_e)  # (n_elem, 27)
    BTp_y_e = jnp.einsum('ji,nj->ni', Be_y, p_e)
    BTp_z_e = jnp.einsum('ji,nj->ni', Be_z, p_e)

    bt_x = jnp.zeros(n_vel_nodes)
    bt_x = bt_x.at[vel_elements].add(BTp_x_e)

    bt_y = jnp.zeros(n_vel_nodes)
    bt_y = bt_y.at[vel_elements].add(BTp_y_e)

    bt_z = jnp.zeros(n_vel_nodes)
    bt_z = bt_z.at[vel_elements].add(BTp_z_e)

    return bt_x, bt_y, bt_z


# ============================================================
# Schur complement matvec (GPU, matrix-free)
# ============================================================

def _schur_matvec(p, vel_elements, pres_elements,
                  Be_x, Be_y, Be_z,
                  vel_solve_fn, n_vel_nodes, n_pres_nodes, bc_p_dofs):
    """S @ p = B @ A^{-1} @ B^T @ p on GPU (matrix-free)."""
    # B^T @ p -> 3 velocity-space vectors
    bt_x, bt_y, bt_z = _BT_matvec(p, vel_elements, pres_elements,
                                    Be_x, Be_y, Be_z, n_vel_nodes)

    # A^{-1} @ (B^T @ p) — solve 3 velocity components
    Ainv_bt_x = vel_solve_fn(bt_x)
    Ainv_bt_y = vel_solve_fn(bt_y)
    Ainv_bt_z = vel_solve_fn(bt_z)

    # B @ (A^{-1} B^T p)
    result = _B_matvec(Ainv_bt_x, Ainv_bt_y, Ainv_bt_z,
                       vel_elements, pres_elements,
                       Be_x, Be_y, Be_z, n_pres_nodes)

    # Pressure BC: identity rows
    result = result.at[bc_p_dofs].set(p[bc_p_dofs])
    return result


# ============================================================
# BFBt preconditioner (diagonal approximation)
# ============================================================

def _build_bfbt_precond_diag(vel_elements, pres_elements,
                              Be_x, Be_y, Be_z,
                              diag_A_inv, n_pres_nodes, bc_p_dofs):
    """Build diagonal of BFBt Schur complement preconditioner.

    S_approx = B @ diag(A)^{-1} @ B^T
    We compute diag(S_approx) for Jacobi preconditioning.

    diag(S_approx)[i] = sum_j B[i,j]^2 * d_inv[j]

    For element-level: each element e contributes
       Be_comp @ diag(d_inv_e) @ Be_comp^T to the (pres x pres) block.
    Diagonal contribution from element e, pressure node p_loc:
       sum over 3 comps: sum_v Be_comp[p_loc, v]^2 * d_inv[vel_elem[e, v]]
    """
    d_inv_e = diag_A_inv[vel_elements]  # (n_elem, 27)

    diag_S = jnp.zeros(n_pres_nodes)
    for Be_comp in [Be_x, Be_y, Be_z]:
        # Be_comp: (8, 27)
        # Be_comp^2: (8, 27) — element-level
        Be_sq = Be_comp ** 2  # (8, 27)
        # For each element: sum_v Be_sq[p, v] * d_inv_e[e, v]
        # = (n_elem, 8): each element contributes to its 8 pressure nodes
        contrib = jnp.einsum('pv,nv->np', Be_sq, d_inv_e)  # (n_elem, 8)
        diag_S = diag_S.at[pres_elements].add(contrib)

    diag_S = diag_S.at[bc_p_dofs].set(1.0)
    return jnp.where(jnp.abs(diag_S) > 1e-30, diag_S, 1.0)


# ============================================================
# Main GPU Stokes solver
# ============================================================

def solve_stokes_gpu(vel_elements, pres_elements,
                     rho, n_vel_nodes, n_pres_nodes,
                     Ke_vel, Me_vel, Be_x, Be_y, Be_z, Me_pres,
                     bc_config, mu=1e-3, alpha_max=2.5e4, q_brink=0.1,
                     tol_inner=1e-10, tol_outer=1e-8,
                     maxiter_inner=3000, maxiter_outer=200):
    """Solve coupled Stokes-Brinkman with Q2-Q1 on GPU.

    Same interface as stokes_coupled.solve_stokes_coupled.

    Returns:
        u_vel, v_vel, w_vel: (n_vel_nodes,) velocity components
        pressure: (n_pres_nodes,) pressure
        pressure_drop: scalar
    """
    # Inverse permeability per element
    alpha_e = inverse_permeability(rho, alpha_max, q_brink)

    # Setup BCs (numpy — not JAX-traced, static)
    inlet_np = np.asarray(bc_config['inlet_nodes'])
    outlet_np = np.asarray(bc_config['outlet_nodes'])
    walls_np = np.asarray(bc_config['walls'])
    u_in = float(bc_config['inlet_velocity'])

    all_bc_np = np.unique(np.concatenate([inlet_np, outlet_np, walls_np]))
    all_bc = jnp.array(all_bc_np, dtype=jnp.int32)

    # Per-component velocity BCs
    bc_u_vals_np = np.zeros(len(all_bc_np))
    inlet_mask = np.isin(all_bc_np, inlet_np)
    bc_u_vals_np[inlet_mask] = u_in
    bc_u_vals = jnp.array(bc_u_vals_np)

    bc_vw_vals = jnp.zeros(len(all_bc_np))

    # Pressure BCs
    pres_outlet_np = np.asarray(bc_config.get('pres_outlet_nodes',
                                              np.array([], dtype=np.int32)))
    pres_outlet = jnp.array(pres_outlet_np, dtype=jnp.int32)

    # Diagonal preconditioner for velocity block
    diag_A = _vel_block_diagonal(vel_elements, Ke_vel, Me_vel, mu, alpha_e,
                                 n_vel_nodes, all_bc)

    # Zero pressure BC rows in Be components for B matvec
    # We need modified Be matrices where contributions to pres BC nodes are zeroed.
    # Instead, we zero the result at pres_outlet after B matvec — simpler.
    # For B^T, pres BC columns are zeroed by zeroing p at those DOFs before BT matvec.

    # Inner velocity solve function (reused in Schur matvec)
    def vel_solve_schur(rhs):
        """Solve A_s @ x = rhs with homogeneous BCs (for Schur iterations)."""
        rhs_mod = rhs.at[all_bc].set(0.0)
        matvec = lambda x: _vel_block_matvec(
            x, vel_elements, Ke_vel, Me_vel, mu, alpha_e,
            n_vel_nodes, all_bc)
        return _cg_solve(matvec, rhs_mod, precond_diag=diag_A,
                        tol=tol_inner, maxiter=maxiter_inner)

    # Step 1: Compute A^{-1} f for each velocity component
    Ainv_f_u = _solve_velocity_component(
        jnp.zeros(n_vel_nodes), vel_elements, Ke_vel, Me_vel, mu, alpha_e,
        n_vel_nodes, all_bc, bc_u_vals, diag_A, tol_inner, maxiter_inner)
    Ainv_f_v = _solve_velocity_component(
        jnp.zeros(n_vel_nodes), vel_elements, Ke_vel, Me_vel, mu, alpha_e,
        n_vel_nodes, all_bc, bc_vw_vals, diag_A, tol_inner, maxiter_inner)
    Ainv_f_w = Ainv_f_v  # Same as v (both zero BC)

    # Step 2: Schur RHS: rhs_p = B @ A^{-1} f
    rhs_p = _B_matvec(Ainv_f_u, Ainv_f_v, Ainv_f_w,
                       vel_elements, pres_elements,
                       Be_x, Be_y, Be_z, n_pres_nodes)
    rhs_p = rhs_p.at[pres_outlet].set(0.0)

    # Step 3: Solve S @ p = rhs_p using CG
    diag_A_inv = 1.0 / diag_A
    diag_S = _build_bfbt_precond_diag(
        vel_elements, pres_elements, Be_x, Be_y, Be_z,
        diag_A_inv, n_pres_nodes, pres_outlet)

    def schur_mv(p):
        # Zero pres BC DOFs in p before BT matvec (eliminates BC columns in B^T)
        p_mod = p.at[pres_outlet].set(0.0)
        return _schur_matvec(p_mod, vel_elements, pres_elements,
                            Be_x, Be_y, Be_z,
                            vel_solve_schur, n_vel_nodes, n_pres_nodes,
                            pres_outlet)

    pressure = _cg_solve(schur_mv, rhs_p, precond_diag=diag_S,
                         tol=tol_outer, maxiter=maxiter_outer)
    pressure = pressure.at[pres_outlet].set(0.0)

    # Step 4: Back-substitute velocity: A u = f - B^T p
    bt_x, bt_y, bt_z = _BT_matvec(pressure, vel_elements, pres_elements,
                                    Be_x, Be_y, Be_z, n_vel_nodes)

    u_vel = _solve_velocity_component(
        -bt_x, vel_elements, Ke_vel, Me_vel, mu, alpha_e,
        n_vel_nodes, all_bc, bc_u_vals, diag_A, tol_inner, maxiter_inner)
    v_vel = _solve_velocity_component(
        -bt_y, vel_elements, Ke_vel, Me_vel, mu, alpha_e,
        n_vel_nodes, all_bc, bc_vw_vals, diag_A, tol_inner, maxiter_inner)
    w_vel = _solve_velocity_component(
        -bt_z, vel_elements, Ke_vel, Me_vel, mu, alpha_e,
        n_vel_nodes, all_bc, bc_vw_vals, diag_A, tol_inner, maxiter_inner)

    # Pressure drop estimate
    u_e = jnp.mean(u_vel[vel_elements], axis=1)
    v_e = jnp.mean(v_vel[vel_elements], axis=1)
    w_e = jnp.mean(w_vel[vel_elements], axis=1)
    speed_sq = u_e ** 2 + v_e ** 2 + w_e ** 2
    alpha_e_jnp = jnp.asarray(alpha_e)
    n_elem = vel_elements.shape[0]
    pressure_drop = jnp.sum(alpha_e_jnp * speed_sq) / n_elem

    return u_vel, v_vel, w_vel, pressure, pressure_drop


# ============================================================
# Custom VJP wrapper (same interface as stokes_coupled)
# ============================================================

@custom_vjp
def solve_stokes_coupled_gpu(vel_elements, pres_elements,
                             rho, n_vel_nodes, n_pres_nodes,
                             Ke_vel, Me_vel, Be_x, Be_y, Be_z, Me_pres,
                             bc_config, mu=1e-3, alpha_max=2.5e4, q_brink=0.1):
    """GPU-accelerated Stokes-Brinkman solver with custom_vjp.

    Drop-in replacement for stokes_coupled.solve_stokes_coupled.
    """
    return solve_stokes_gpu(
        vel_elements, pres_elements,
        rho, n_vel_nodes, n_pres_nodes,
        Ke_vel, Me_vel, Be_x, Be_y, Be_z, Me_pres,
        bc_config, mu, alpha_max, q_brink)


def solve_stokes_coupled_gpu_fwd(vel_elements, pres_elements,
                                  rho, n_vel_nodes, n_pres_nodes,
                                  Ke_vel, Me_vel, Be_x, Be_y, Be_z, Me_pres,
                                  bc_config, mu, alpha_max, q_brink):
    result = solve_stokes_coupled_gpu(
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


def solve_stokes_coupled_gpu_bwd(residuals, g):
    """Backward pass: adjoint solve for dL/d(rho).

    Same math as stokes_coupled_bwd but using GPU solvers.
    """
    (vel_elements, pres_elements, rho,
     n_vel_nodes, n_pres_nodes,
     Ke_vel, Me_vel, Be_x, Be_y, Be_z, Me_pres,
     bc_config, mu, alpha_max, q_brink,
     u_vel, v_vel, w_vel, pressure) = residuals

    g_u, g_v, g_w, g_p, g_dp = g

    alpha_e = inverse_permeability(rho, alpha_max, q_brink)

    # BC setup (numpy — static)
    inlet_np = np.asarray(bc_config['inlet_nodes'])
    outlet_np = np.asarray(bc_config['outlet_nodes'])
    walls_np = np.asarray(bc_config['walls'])
    all_bc_np = np.unique(np.concatenate([inlet_np, outlet_np, walls_np]))
    all_bc = jnp.array(all_bc_np, dtype=jnp.int32)
    pres_outlet_np = np.asarray(bc_config.get('pres_outlet_nodes',
                                              np.array([], dtype=np.int32)))
    pres_outlet = jnp.array(pres_outlet_np, dtype=jnp.int32)

    # Add pressure_drop gradient through velocity
    g_u_mod = g_u
    g_v_mod = g_v
    g_w_mod = g_w

    g_dp_val = g_dp
    n_elem = vel_elements.shape[0]
    u_e_mean = jnp.mean(u_vel[vel_elements], axis=1)
    v_e_mean = jnp.mean(v_vel[vel_elements], axis=1)
    w_e_mean = jnp.mean(w_vel[vel_elements], axis=1)
    alpha_e_jnp = jnp.asarray(alpha_e)

    coeff = g_dp_val * 2.0 / (27.0 * n_elem)
    du = (coeff * alpha_e_jnp * u_e_mean)[:, None] * jnp.ones((1, 27))
    dv = (coeff * alpha_e_jnp * v_e_mean)[:, None] * jnp.ones((1, 27))
    dw = (coeff * alpha_e_jnp * w_e_mean)[:, None] * jnp.ones((1, 27))

    g_u_mod = g_u_mod.at[vel_elements].add(du)
    g_v_mod = g_v_mod.at[vel_elements].add(dv)
    g_w_mod = g_w_mod.at[vel_elements].add(dw)

    # Zero gradient at BC DOFs
    g_u_mod = g_u_mod.at[all_bc].set(0.0)
    g_v_mod = g_v_mod.at[all_bc].set(0.0)
    g_w_mod = g_w_mod.at[all_bc].set(0.0)

    # Diagonal preconditioner
    diag_A = _vel_block_diagonal(vel_elements, Ke_vel, Me_vel, mu, alpha_e,
                                 n_vel_nodes, all_bc)

    def vel_solve_adj(rhs):
        rhs_mod = rhs.at[all_bc].set(0.0)
        matvec = lambda x: _vel_block_matvec(
            x, vel_elements, Ke_vel, Me_vel, mu, alpha_e,
            n_vel_nodes, all_bc)
        return _cg_solve(matvec, rhs_mod, precond_diag=diag_A,
                        tol=1e-10, maxiter=3000)

    # Adjoint Step 1: A^{-1} g for each component
    Ainv_g_u = vel_solve_adj(g_u_mod)
    Ainv_g_v = vel_solve_adj(g_v_mod)
    Ainv_g_w = vel_solve_adj(g_w_mod)

    # Adjoint Step 2: Schur RHS
    rhs_p = _B_matvec(Ainv_g_u, Ainv_g_v, Ainv_g_w,
                       vel_elements, pres_elements,
                       Be_x, Be_y, Be_z, n_pres_nodes)
    rhs_p = rhs_p.at[pres_outlet].set(0.0)

    # Adjoint Step 3: Solve Schur
    diag_A_inv = 1.0 / diag_A
    diag_S = _build_bfbt_precond_diag(
        vel_elements, pres_elements, Be_x, Be_y, Be_z,
        diag_A_inv, n_pres_nodes, pres_outlet)

    def schur_mv(p):
        p_mod = p.at[pres_outlet].set(0.0)
        return _schur_matvec(p_mod, vel_elements, pres_elements,
                            Be_x, Be_y, Be_z,
                            vel_solve_adj, n_vel_nodes, n_pres_nodes,
                            pres_outlet)

    lam_p = _cg_solve(schur_mv, rhs_p, precond_diag=diag_S,
                      tol=1e-8, maxiter=200)
    lam_p = lam_p.at[pres_outlet].set(0.0)

    # Adjoint Step 4: Back-substitute
    bt_x, bt_y, bt_z = _BT_matvec(lam_p, vel_elements, pres_elements,
                                    Be_x, Be_y, Be_z, n_vel_nodes)

    lam_u = vel_solve_adj(g_u_mod - bt_x)
    lam_v = vel_solve_adj(g_v_mod - bt_y)
    lam_w = vel_solve_adj(g_w_mod - bt_z)

    # Gradient w.r.t. alpha_e:
    # dL/d(alpha_e) = -sum_comp [lam_comp[elem] @ Me_vel @ u_comp[elem]]
    u_e = u_vel[vel_elements]     # (n_elem, 27)
    v_e = v_vel[vel_elements]
    w_e = w_vel[vel_elements]
    lu_e = lam_u[vel_elements]
    lv_e = lam_v[vel_elements]
    lw_e = lam_w[vel_elements]

    Mu_e = jnp.einsum('ij,nj->ni', Me_vel, u_e)  # (n_elem, 27)
    Mv_e = jnp.einsum('ij,nj->ni', Me_vel, v_e)
    Mw_e = jnp.einsum('ij,nj->ni', Me_vel, w_e)

    grad_alpha = -(jnp.sum(lu_e * Mu_e, axis=1) +
                   jnp.sum(lv_e * Mv_e, axis=1) +
                   jnp.sum(lw_e * Mw_e, axis=1))

    # Chain rule: dL/d(rho) = dL/d(alpha) * d(alpha)/d(rho)
    q = q_brink
    dalpha_drho = alpha_max * (1.0 + q) ** 2 / ((1.0 - rho) + q) ** 2

    grad_rho_from_stokes = grad_alpha * dalpha_drho

    # Gradient from pressure_drop (direct alpha dependence)
    speed_sq = u_e_mean ** 2 + v_e_mean ** 2 + w_e_mean ** 2
    grad_rho_from_dp = g_dp * speed_sq / n_elem * dalpha_drho

    grad_rho = grad_rho_from_stokes + grad_rho_from_dp

    return (None, None,  # vel_elements, pres_elements
            grad_rho,    # rho
            None, None,  # n_vel_nodes, n_pres_nodes
            None, None, None, None, None, None,  # Ke, Me, Be_x/y/z, Me_pres
            None,        # bc_config
            None, None, None)  # mu, alpha_max, q_brink


solve_stokes_coupled_gpu.defvjp(solve_stokes_coupled_gpu_fwd,
                                 solve_stokes_coupled_gpu_bwd)
