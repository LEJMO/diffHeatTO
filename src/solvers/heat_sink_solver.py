"""Integrated multi-physics solver for 2D heat sink topology optimization.

Optimized for JAX JIT compilation on structured rectangular grids.
All problem setup is done once; the forward solve takes only `rho` as traced input.
"""
import jax
import jax.numpy as jnp
from functools import partial
from dataclasses import dataclass
from . import fem
from . import sparse_solve


def setup_heat_sink_problem(nelx, nely, lx=1.0, ly=1.0):
    """Pre-compute everything needed for the heat sink TO problem.

    Boundary layout:
    - Left edge: fluid inlet (u=u_in, T=T_in)
    - Right edge: fluid outlet (p=0)
    - Bottom edge: heated wall (no-slip, heat flux Q)
    - Top edge: wall (no-slip, insulated)

    Returns a dict of all precomputed arrays (all JAX arrays).
    """
    nodes, elements = fem.create_mesh(nelx, nely, lx, ly)
    n_nodes = nodes.shape[0]
    n_elem = nelx * nely
    ny = nely + 1

    hx = lx / nelx
    hy = ly / nely

    # Node sets
    inlet = jnp.arange(ny, dtype=jnp.int32)
    outlet = jnp.arange(nelx * ny, (nelx + 1) * ny, dtype=jnp.int32)
    bottom = jnp.where(nodes[:, 1] < 1e-10, size=nelx + 1)[0].astype(jnp.int32)
    top = jnp.where(nodes[:, 1] > ly - 1e-10, size=nelx + 1)[0].astype(jnp.int32)
    left = jnp.where(nodes[:, 0] < 1e-10, size=nely + 1)[0].astype(jnp.int32)

    # Wall nodes (exclude inlet/outlet)
    is_inlet_or_outlet = jnp.zeros(n_nodes, dtype=bool)
    is_inlet_or_outlet = is_inlet_or_outlet.at[inlet].set(True)
    is_inlet_or_outlet = is_inlet_or_outlet.at[outlet].set(True)
    is_boundary = jnp.zeros(n_nodes, dtype=bool)
    is_boundary = is_boundary.at[bottom].set(True)
    is_boundary = is_boundary.at[top].set(True)
    wall_mask = is_boundary & ~is_inlet_or_outlet
    # Wall nodes count: bottom has nelx+1, top has nelx+1
    # Minus corners shared with inlet (2) and outlet (2) = 2*(nelx+1) - 4
    n_wall = 2 * (nelx + 1) - 4
    # Use size parameter for JIT-safe static shape
    wall_nodes = jnp.where(wall_mask, size=max(n_wall, 1))[0].astype(jnp.int32)

    # Reference element matrices
    xe_ref = jnp.array([[0, 0], [hx, 0], [hx, hy], [0, hy]])
    Ke_ref = jnp.zeros((4, 4))
    Me_ref = jnp.zeros((4, 4))
    Ce_x_ref = jnp.zeros((4, 4))
    Ce_y_ref = jnp.zeros((4, 4))

    for gp in range(4):
        N, dN = fem.shape_functions_at_gp(gp)
        J = dN @ xe_ref
        detJ = jnp.linalg.det(J)
        Jinv = jnp.linalg.inv(J)
        dNdx = Jinv @ dN
        w = fem.GAUSS_WTS[gp] * detJ

        Ke_ref = Ke_ref + w * (dNdx.T @ dNdx)
        Me_ref = Me_ref + w * jnp.outer(N, N)
        Ce_x_ref = Ce_x_ref + w * jnp.outer(N, dNdx[0])
        Ce_y_ref = Ce_y_ref + w * jnp.outer(N, dNdx[1])

    # Elasticity: reference B matrix at centroid
    xi_c, eta_c = 0.0, 0.0
    dN_c = jnp.array([[-(1-eta_c)/4, (1-eta_c)/4, (1+eta_c)/4, -(1+eta_c)/4],
                       [-(1-xi_c)/4, -(1+xi_c)/4, (1+xi_c)/4, (1-xi_c)/4]])
    J_c = dN_c @ xe_ref
    Jinv_c = jnp.linalg.inv(J_c)
    dNdx_c = Jinv_c @ dN_c
    B_center = jnp.zeros((3, 8))
    B_center = B_center.at[0, 0::2].set(dNdx_c[0])
    B_center = B_center.at[1, 1::2].set(dNdx_c[1])
    B_center = B_center.at[2, 0::2].set(dNdx_c[1])
    B_center = B_center.at[2, 1::2].set(dNdx_c[0])

    # Reference elasticity stiffness with D(1, 0.3)
    # Ke_elast_D = Σ_gp w * B^T @ D(1,nu) @ B  (scaled by E at assembly)
    D_unit_elast = fem.plane_stress_D(1.0, 0.3)
    Ke_elast_D = jnp.zeros((8, 8))
    for gp in range(4):
        N, dN = fem.shape_functions_at_gp(gp)
        J = dN @ xe_ref
        detJ = jnp.linalg.det(J)
        Jinv = jnp.linalg.inv(J)
        dNdx = Jinv @ dN
        w = fem.GAUSS_WTS[gp] * detJ
        B = jnp.zeros((3, 8))
        B = B.at[0, 0::2].set(dNdx[0])
        B = B.at[1, 1::2].set(dNdx[1])
        B = B.at[2, 0::2].set(dNdx[1])
        B = B.at[2, 1::2].set(dNdx[0])
        Ke_elast_D = Ke_elast_D + w * (B.T @ D_unit_elast @ B)

    # Precompute assembly index arrays
    # Scalar: (n_elem, 4, 4) index pairs
    rows_s = elements[:, :, None] * jnp.ones((1, 1, 4), dtype=jnp.int32)
    cols_s = elements[:, None, :] * jnp.ones((1, 4, 1), dtype=jnp.int32)

    # Elasticity: (n_elem, 8) DOF mapping
    dofs_e = jnp.zeros((n_elem, 8), dtype=jnp.int32)
    for i in range(4):
        dofs_e = dofs_e.at[:, 2*i].set(2 * elements[:, i])
        dofs_e = dofs_e.at[:, 2*i+1].set(2 * elements[:, i] + 1)
    rows_e = dofs_e[:, :, None] * jnp.ones((1, 1, 8), dtype=jnp.int32)
    cols_e = dofs_e[:, None, :] * jnp.ones((1, 8, 1), dtype=jnp.int32)

    # Heat flux load on bottom edge
    # Sort bottom nodes by x-coordinate
    sorted_idx = jnp.argsort(nodes[bottom, 0])
    bottom_sorted = bottom[sorted_idx]
    # Tributary lengths
    n_bot = len(bottom_sorted)
    trib_len = jnp.zeros(n_bot)
    coords_bot = nodes[bottom_sorted, 0]
    for i in range(n_bot):
        if i == 0:
            trib_len = trib_len.at[i].set((coords_bot[1] - coords_bot[0]) / 2.0)
        elif i == n_bot - 1:
            trib_len = trib_len.at[i].set((coords_bot[-1] - coords_bot[-2]) / 2.0)
        else:
            trib_len = trib_len.at[i].set((coords_bot[i+1] - coords_bot[i-1]) / 2.0)

    # Precomputed BC dof arrays for fluid
    bc_u_dofs = jnp.concatenate([inlet, wall_nodes]).astype(jnp.int32)
    bc_u_vals_template = jnp.concatenate([jnp.ones(len(inlet)), jnp.zeros(len(wall_nodes))])
    bc_v_dofs = jnp.concatenate([inlet, outlet, wall_nodes]).astype(jnp.int32)
    bc_v_vals = jnp.zeros(len(bc_v_dofs))
    # Structural fixed BCs
    bc_s_dofs = jnp.concatenate([2 * left, 2 * left + 1]).astype(jnp.int32)
    bc_s_vals = jnp.zeros(len(bc_s_dofs))
    # Thermal inlet BC
    bc_t_dofs = inlet.astype(jnp.int32)

    # Thermal load reference for structural
    # f_th_ref_i = Σ_gp w · B_gp^T · D_unit · [1,1,0] · mean(N)
    # This is an approximation for uniform dT within element
    D_unit = fem.plane_stress_D(1.0, 0.3)  # unit E
    eps_th_vec = jnp.array([1.0, 1.0, 0.0])
    f_th_ref = jnp.zeros(8)
    for gp in range(4):
        N, dN = fem.shape_functions_at_gp(gp)
        J = dN @ xe_ref
        detJ = jnp.linalg.det(J)
        Jinv = jnp.linalg.inv(J)
        dNdx = Jinv @ dN
        w = fem.GAUSS_WTS[gp] * detJ
        B = jnp.zeros((3, 8))
        B = B.at[0, 0::2].set(dNdx[0])
        B = B.at[1, 1::2].set(dNdx[1])
        B = B.at[2, 0::2].set(dNdx[1])
        B = B.at[2, 1::2].set(dNdx[0])
        BtDe = B.T @ (D_unit @ eps_th_vec)
        f_th_ref = f_th_ref + w * BtDe * jnp.mean(N)

    return {
        'nodes': nodes, 'elements': elements,
        'n_nodes': n_nodes, 'n_elem': n_elem,
        'nelx': nelx, 'nely': nely, 'hx': hx, 'hy': hy,
        'inlet': inlet, 'outlet': outlet,
        'bottom': bottom, 'top': top, 'left': left,
        'wall_nodes': wall_nodes,
        'bottom_sorted': bottom_sorted, 'trib_len': trib_len,
        'Ke_ref': Ke_ref, 'Me_ref': Me_ref,
        'Ce_x_ref': Ce_x_ref, 'Ce_y_ref': Ce_y_ref,
        'Ke_elast_D': Ke_elast_D,
        'B_center': B_center, 'D_unit': D_unit,
        'f_th_ref': f_th_ref,
        'rows_s': rows_s, 'cols_s': cols_s,
        'rows_e': rows_e, 'cols_e': cols_e,
        'dofs_e': dofs_e,
        'bc_u_dofs': bc_u_dofs, 'bc_u_vals_template': bc_u_vals_template,
        'bc_v_dofs': bc_v_dofs, 'bc_v_vals': bc_v_vals,
        'bc_s_dofs': bc_s_dofs, 'bc_s_vals': bc_s_vals,
        'bc_t_dofs': bc_t_dofs,
    }


def _assemble_scalar(rows, cols, ke_ref, coeff, n_nodes):
    """Fast scalar assembly using precomputed indices."""
    K = jnp.zeros((n_nodes, n_nodes))
    ke_scaled = coeff[:, None, None] * ke_ref[None, :, :]
    K = K.at[rows.ravel(), cols.ravel()].add(ke_scaled.ravel())
    return K


def _assemble_elast(rows, cols, ke_ref, coeff, n_dof):
    """Fast elasticity assembly using precomputed indices."""
    K = jnp.zeros((n_dof, n_dof))
    ke_scaled = coeff[:, None, None] * ke_ref[None, :, :]
    K = K.at[rows.ravel(), cols.ravel()].add(ke_scaled.ravel())
    return K


def forward_solve(rho, prob, phys_params):
    """Full multi-physics forward solve: Fluid -> Thermal -> Structural.

    This is the main function to differentiate with jax.grad().
    Uses matrix-free iterative solvers (CG/BiCGSTAB) for scalability.

    Args:
        rho: (n_elem,) design densities (0=fluid, 1=solid)
        prob: precomputed problem dict from setup_heat_sink_problem()
        phys_params: dict of physical parameters

    Returns:
        metrics dict with all quantities of interest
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
    u_in = phys_params.get('u_in', 1.0)
    T_in = phys_params.get('T_in', 300.0)
    q_heat = phys_params.get('q_heat', 5000.0)

    nodes = prob['nodes']
    elements = prob['elements']
    n_nodes = nodes.shape[0]  # static shape, JIT-safe
    n_elem = rho.shape[0]     # static shape, JIT-safe
    inlet = prob['inlet']
    outlet = prob['outlet']
    wall_nodes = prob['wall_nodes']
    left = prob['left']
    bottom_sorted = prob['bottom_sorted']
    trib_len = prob['trib_len']

    # ========= STEP 1: FLUID (Stokes-Brinkman) =========
    # Inverse permeability: alpha(rho) = alpha_max * rho*(1+q)/((1-rho)+q)
    alpha_e = alpha_max * rho * (1.0 + q_brink) / ((1.0 - rho) + q_brink)

    # Velocity terms: ke_refs (static) + coeffs (differentiable)
    vel_ke_refs = (prob['Ke_ref'], prob['Me_ref'])
    vel_coeffs = (mu * jnp.ones(n_elem), alpha_e)

    # u-component
    F_u = jnp.zeros(n_nodes)
    bc_u_vals = u_in * prob['bc_u_vals_template']
    u_vel = sparse_solve.solve_scalar(
        elements, vel_coeffs, F_u, n_nodes,
        prob['bc_u_dofs'], bc_u_vals, vel_ke_refs)

    # v-component: v=0 everywhere on boundaries
    F_v = jnp.zeros(n_nodes)
    v_vel = sparse_solve.solve_scalar(
        elements, vel_coeffs, F_v, n_nodes,
        prob['bc_v_dofs'], prob['bc_v_vals'], vel_ke_refs)

    # ========= STEP 2: THERMAL (Convection-Diffusion) =========
    # Conductivity: k(rho) = k_f + (k_s-k_f)*rho^p
    k_e = k_fluid + (k_solid - k_fluid) * rho**p_simp

    # Convection coefficients
    fluid_frac = 1.0 - rho
    u_elem = jnp.mean(u_vel[elements], axis=1)
    v_elem = jnp.mean(v_vel[elements], axis=1)

    # Artificial diffusion (SUPG-like stabilization)
    he = jnp.sqrt(prob['hx']**2 + prob['hy']**2)
    u_mag = jnp.sqrt(u_elem**2 + v_elem**2 + 1e-10)
    Pe = rho_f * cp_f * u_mag * he / (2.0 * k_e + 1e-10)
    art_diff = rho_f * cp_f * u_mag * he / 2.0 * jnp.where(
        Pe > 1, 1 - 1/(Pe+1e-10), 0.0) * fluid_frac

    # Thermal terms: ke_refs (static) + coeffs (differentiable)
    therm_ke_refs = (prob['Ke_ref'], prob['Ce_x_ref'], prob['Ce_y_ref'])
    therm_coeffs = (
        k_e + art_diff,  # diffusion + artificial diffusion
        rho_f * cp_f * fluid_frac * u_elem,
        rho_f * cp_f * fluid_frac * v_elem,
    )

    # Heat flux load
    F_T = jnp.zeros(n_nodes)
    F_T = F_T.at[bottom_sorted].add(q_heat * trib_len)

    # Inlet temperature BC
    bc_t_vals = T_in * jnp.ones(len(prob['bc_t_dofs']))
    temperature = sparse_solve.solve_scalar(
        elements, therm_coeffs, F_T, n_nodes,
        prob['bc_t_dofs'], bc_t_vals, therm_ke_refs)

    # ========= STEP 3: STRUCTURAL (Elasticity + Thermal Stress) =========
    # Young's modulus: E(rho) = E_min + (E0-E_min)*rho^p
    E_e = E_min + (E0 - E_min) * rho**p_simp

    n_dof = 2 * n_nodes  # static shape, JIT-safe

    # Thermal load
    dT_elem = jnp.mean(temperature[elements], axis=1) - T_ref
    f_th_coeff = E_e * alpha_th * dT_elem
    f_th_elem = f_th_coeff[:, None] * prob['f_th_ref'][None, :]
    F_S = jnp.zeros(n_dof)
    F_S = F_S.at[prob['dofs_e'].ravel()].add(f_th_elem.ravel())

    # Solve with matrix-free CG
    disp_flat = sparse_solve.solve_elast(
        prob['dofs_e'], prob['Ke_elast_D'], E_e,
        F_S, n_dof, prob['bc_s_dofs'], prob['bc_s_vals'])

    # Stresses at element centroids (qp-relaxation: q < p for stress eval)
    q_stress = phys_params.get('q_stress', 0.5)
    E_stress = E_min + (E0 - E_min) * rho**q_stress

    disp_elem = disp_flat[prob['dofs_e']]
    eps_elem = jnp.einsum('ij,nj->ni', prob['B_center'], disp_elem)
    eps_th_elem = alpha_th * dT_elem[:, None] * jnp.array([[1, 1, 0]])
    net_strain = eps_elem - eps_th_elem
    stress_elem = E_stress[:, None] * jnp.einsum('ij,nj->ni', prob['D_unit'], net_strain)

    sx, sy, txy = stress_elem[:, 0], stress_elem[:, 1], stress_elem[:, 2]
    von_mises = jnp.sqrt(sx**2 + sy**2 - sx*sy + 3*txy**2 + 1e-12)

    # P-norm stress aggregation (smooth approximation to max)
    p_norm_exp = phys_params.get('p_stress_norm', 8.0)
    vm_normalized = von_mises / (jnp.max(von_mises) + 1e-10)
    pnorm_von_mises = jnp.max(von_mises) * (jnp.mean(vm_normalized**p_norm_exp))**(1.0/p_norm_exp)

    # ========= METRICS =========
    T_max = jnp.max(temperature)
    compliance = disp_flat @ F_S
    p_in = jnp.mean(u_vel[inlet] * alpha_e[0])  # simplified pressure estimate
    p_out = 0.0

    return {
        'thermal_resistance': T_max - T_in,
        'T_max': T_max,
        'T_mean': jnp.mean(temperature),
        'pressure_drop': jnp.sum(alpha_e * jnp.mean(u_vel[elements]**2, axis=1)),
        'compliance': compliance,
        'von_mises': von_mises,
        'max_von_mises': jnp.max(von_mises),
        'mean_von_mises': jnp.mean(von_mises),
        'pnorm_von_mises': pnorm_von_mises,
        'velocity_u': u_vel,
        'velocity_v': v_vel,
        'temperature': temperature,
        'displacement': disp_flat.reshape(n_nodes, 2),
    }


def objective_2physics(rho, prob, phys_params):
    """2-physics objective: thermal resistance + pressure penalty."""
    metrics = forward_solve(rho, prob, phys_params)
    w_dp = phys_params.get('w_pressure', 0.01)
    return metrics['thermal_resistance'] + w_dp * metrics['pressure_drop']


def objective_3physics(rho, prob, phys_params):
    """3-physics objective: thermal + pressure + compliance + stress penalties."""
    metrics = forward_solve(rho, prob, phys_params)
    w_dp = phys_params.get('w_pressure', 0.01)
    w_c = phys_params.get('w_compliance', 1e-15)
    w_s = phys_params.get('w_stress', 1e-12)
    return (metrics['thermal_resistance']
            + w_dp * metrics['pressure_drop']
            + w_c * metrics['compliance']
            + w_s * metrics['pnorm_von_mises'])
