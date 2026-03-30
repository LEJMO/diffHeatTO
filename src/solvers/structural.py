"""2D linear elasticity solver with thermal stress coupling.

Vectorized implementation. Solves: ∇·σ + f = 0
where σ = D:(ε - ε_thermal) and ε_thermal = α·ΔT·[1,1,0]^T
"""
import jax
import jax.numpy as jnp
from . import fem


def youngs_modulus(rho, E0=200e9, E_min=1e-3, p=3.0):
    """SIMP interpolation for Young's modulus."""
    return E_min + (E0 - E_min) * rho**p


def solve_structural(nodes, elements, rho, temperature, bc_config,
                     E0=200e9, nu=0.3, alpha_th=12e-6, T_ref=300.0,
                     p_simp=3.0, E_min=1e-3):
    """Solve 2D linear elasticity with thermal stress (vectorized)."""
    n_nodes = nodes.shape[0]
    n_elem = elements.shape[0]
    n_dof = 2 * n_nodes

    hx = nodes[elements[0, 1], 0] - nodes[elements[0, 0], 0]
    hy = nodes[elements[0, 3], 1] - nodes[elements[0, 0], 1]

    # Element Young's modulus via SIMP
    E_e = youngs_modulus(rho, E0, E_min, p_simp)

    # Reference element stiffness with unit D
    D_unit = fem.plane_stress_D(1.0, nu)
    Ke_unit = fem.compute_element_stiffness_elasticity(hx, hy, D_unit)

    # Assemble: K = Σ E_e · Ke_unit (since D = E · D_unit_normalized)
    # Note: plane_stress_D(E,nu) = E/(1-nu²) · [...], and D(1,nu) = 1/(1-nu²) · [...]
    # So D(E,nu) = E · D(1,nu), and Ke(E,nu) = E · Ke(1,nu)
    K = fem.assemble_elasticity_matrix(elements, Ke_unit, E_e, n_nodes)

    # Thermal load: f_th = Σ ∫ B^T D ε_th dΩ
    # For regular grid, compute reference thermal load contribution
    xe_ref = jnp.array([[0, 0], [hx, 0], [hx, hy], [0, hy]], dtype=jnp.float64)
    B_center, _ = fem._compute_ref_element_elasticity_stiffness(hx, hy)

    # Thermal load per element: for each element with temperature at nodes,
    # f_th_e = E_e · α · Σ_gp w · B^T · D_unit · [1,1,0]^T · (N · ΔT_e)
    eps_th_vec = jnp.array([1.0, 1.0, 0.0])
    D_eps_th = D_unit @ eps_th_vec  # (3,) - unit thermal stress direction

    # Reference thermal load vector (integrated)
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

        # For each node's shape function contributing to dT at gp:
        # f_th += w · B^T · D · α · (N_i · dT_i) · [1,1,0]
        # = w · (B^T · D_eps_th) · (N_i · dT_i) for each node
        BtD = B.T @ D_eps_th  # (8,)
        # Contribution: outer product with N gives (8, 4) matrix
        # f_th_e = α · E · Σ_gp w · BtD ⊗ N · ΔT_e
        f_th_ref = f_th_ref + w * BtD * jnp.mean(N)  # simplified: uniform dT

    # Per-element thermal load assembly
    F_th = jnp.zeros(n_dof)
    dT_elem = jnp.mean(temperature[elements], axis=1) - T_ref  # (n_elem,)

    # Build DOF connectivity
    dofs = jnp.zeros((n_elem, 8), dtype=jnp.int32)
    dofs = dofs.at[:, 0].set(2 * elements[:, 0])
    dofs = dofs.at[:, 1].set(2 * elements[:, 0] + 1)
    dofs = dofs.at[:, 2].set(2 * elements[:, 1])
    dofs = dofs.at[:, 3].set(2 * elements[:, 1] + 1)
    dofs = dofs.at[:, 4].set(2 * elements[:, 2])
    dofs = dofs.at[:, 5].set(2 * elements[:, 2] + 1)
    dofs = dofs.at[:, 6].set(2 * elements[:, 3])
    dofs = dofs.at[:, 7].set(2 * elements[:, 3] + 1)

    # Thermal load: f_th_e = E_e · α · dT_e · f_th_ref
    f_th_coeff = E_e * alpha_th * dT_elem  # (n_elem,)
    f_th_elem = f_th_coeff[:, None] * f_th_ref[None, :]  # (n_elem, 8)

    # Scatter to global
    F_th = F_th.at[dofs.ravel()].add(f_th_elem.ravel())

    # Mechanical loads
    F_mech = jnp.zeros(n_dof)
    if 'mechanical_loads' in bc_config:
        for load in bc_config['mechanical_loads']:
            node_id = load['node']
            fx, fy = load['force']
            F_mech = F_mech.at[2*node_id].add(fx)
            F_mech = F_mech.at[2*node_id+1].add(fy)

    F_total = F_th + F_mech

    # Dirichlet BCs
    bc_dofs_list = []
    bc_vals_list = []
    if 'fixed_nodes' in bc_config:
        fixed = jnp.array(bc_config['fixed_nodes'], dtype=jnp.int32)
        bc_dofs_list.extend([2 * fixed, 2 * fixed + 1])
        bc_vals_list.extend([jnp.zeros(len(fixed)), jnp.zeros(len(fixed))])

    if len(bc_dofs_list) > 0:
        bc_dofs = jnp.concatenate(bc_dofs_list)
        bc_vals = jnp.concatenate(bc_vals_list)
        K_mod, F_mod = fem.apply_dirichlet_penalty(K, F_total, bc_dofs, bc_vals)
    else:
        K_mod, F_mod = K, F_total

    displacement_flat = jnp.linalg.solve(K_mod, F_mod)
    displacement = displacement_flat.reshape(n_nodes, 2)

    # Element stresses at centroid using B_center
    disp_elem = displacement_flat[dofs]  # (n_elem, 8)
    eps_elem = jnp.einsum('ij,nj->ni', B_center, disp_elem)  # (n_elem, 3)

    # Thermal strain
    eps_th_elem = alpha_th * dT_elem[:, None] * eps_th_vec[None, :]  # (n_elem, 3)

    # Stress: σ = E · D_unit · (ε - ε_th)
    net_strain = eps_elem - eps_th_elem
    stress_elem = E_e[:, None] * jnp.einsum('ij,nj->ni', D_unit, net_strain)

    # Von Mises
    sx, sy, txy = stress_elem[:, 0], stress_elem[:, 1], stress_elem[:, 2]
    von_mises = jnp.sqrt(sx**2 + sy**2 - sx*sy + 3*txy**2)

    compliance = displacement_flat @ F_total
    max_vm = jnp.max(von_mises)

    return displacement, stress_elem, compliance, max_vm
