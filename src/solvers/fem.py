"""Core 2D FEM infrastructure on structured quadrilateral meshes.

Regular grid of Q4 elements with Gauss quadrature.
All operations are JAX-compatible for automatic differentiation.
Uses vectorized operations — NO Python for-loops in hot paths.
"""
import jax
import jax.numpy as jnp
from functools import partial

# 2x2 Gauss quadrature
_g = 1.0 / jnp.sqrt(3.0)
GAUSS_PTS = jnp.array([[-_g, -_g], [_g, -_g], [_g, _g], [-_g, _g]])
GAUSS_WTS = jnp.array([1.0, 1.0, 1.0, 1.0])


def create_mesh(nelx, nely, lx=1.0, ly=1.0):
    """Create structured quad mesh."""
    nx, ny = nelx + 1, nely + 1
    x = jnp.linspace(0, lx, nx)
    y = jnp.linspace(0, ly, ny)
    X, Y = jnp.meshgrid(x, y, indexing='ij')
    nodes = jnp.stack([X.ravel(), Y.ravel()], axis=-1)

    ix, iy = jnp.unravel_index(jnp.arange(nelx * nely), (nelx, nely))
    n0 = ix * ny + iy
    n1 = (ix + 1) * ny + iy
    n2 = (ix + 1) * ny + iy + 1
    n3 = ix * ny + iy + 1
    elements = jnp.stack([n0, n1, n2, n3], axis=-1)

    return nodes, elements


def shape_functions_at_gp(gp_idx):
    """Q4 shape functions and derivatives at a Gauss point."""
    xi, eta = GAUSS_PTS[gp_idx]
    N = jnp.array([(1-xi)*(1-eta)/4, (1+xi)*(1-eta)/4,
                    (1+xi)*(1+eta)/4, (1-xi)*(1+eta)/4])
    dN = jnp.array([[-(1-eta)/4, (1-eta)/4, (1+eta)/4, -(1+eta)/4],
                     [-(1-xi)/4, -(1+xi)/4, (1+xi)/4,  (1-xi)/4]])
    return N, dN


def _compute_ref_element_scalar_stiffness(hx, hy):
    """Compute reference element stiffness for scalar field on regular grid.

    For a regular grid, all elements have the same geometry, so compute once.
    """
    xe_ref = jnp.array([[0, 0], [hx, 0], [hx, hy], [0, hy]], dtype=jnp.float64)
    Ke = jnp.zeros((4, 4))
    Me = jnp.zeros((4, 4))
    for gp in range(4):
        N, dN = shape_functions_at_gp(gp)
        J = dN @ xe_ref
        detJ = jnp.linalg.det(J)
        Jinv = jnp.linalg.inv(J)
        dNdx = Jinv @ dN
        w = GAUSS_WTS[gp] * detJ
        Ke = Ke + w * (dNdx.T @ dNdx)
        Me = Me + w * jnp.outer(N, N)
    return Ke, Me


def _compute_ref_element_elasticity_stiffness(hx, hy):
    """Reference element stiffness for 2D elasticity (unit E, nu=0.3)."""
    xe_ref = jnp.array([[0, 0], [hx, 0], [hx, hy], [0, hy]], dtype=jnp.float64)
    Ke = jnp.zeros((8, 8))
    B_center = None
    for gp in range(4):
        N, dN = shape_functions_at_gp(gp)
        J = dN @ xe_ref
        detJ = jnp.linalg.det(J)
        Jinv = jnp.linalg.inv(J)
        dNdx = Jinv @ dN
        w = GAUSS_WTS[gp] * detJ

        B = jnp.zeros((3, 8))
        B = B.at[0, 0::2].set(dNdx[0])
        B = B.at[1, 1::2].set(dNdx[1])
        B = B.at[2, 0::2].set(dNdx[1])
        B = B.at[2, 1::2].set(dNdx[0])

        # Unit constitutive (will be scaled by D later)
        # Store B for stress computation
        Ke = Ke + w * (B.T @ B)  # Will be wrong — need D

    # Actually, for regular grid we return B matrices at center for stress comp
    N_c, dN_c = shape_functions_at_gp(0)  # approximate center
    # Use actual center
    xi_c, eta_c = 0.0, 0.0
    N_c = jnp.array([(1-xi_c)*(1-eta_c)/4, (1+xi_c)*(1-eta_c)/4,
                      (1+xi_c)*(1+eta_c)/4, (1-xi_c)*(1+eta_c)/4])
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

    return B_center, xe_ref


def compute_element_stiffness_elasticity(hx, hy, D):
    """Compute element stiffness for 2D elasticity with given D matrix."""
    xe_ref = jnp.array([[0, 0], [hx, 0], [hx, hy], [0, hy]], dtype=jnp.float64)
    Ke = jnp.zeros((8, 8))
    for gp in range(4):
        N, dN = shape_functions_at_gp(gp)
        J = dN @ xe_ref
        detJ = jnp.linalg.det(J)
        Jinv = jnp.linalg.inv(J)
        dNdx = Jinv @ dN
        w = GAUSS_WTS[gp] * detJ
        B = jnp.zeros((3, 8))
        B = B.at[0, 0::2].set(dNdx[0])
        B = B.at[1, 1::2].set(dNdx[1])
        B = B.at[2, 0::2].set(dNdx[1])
        B = B.at[2, 1::2].set(dNdx[0])
        Ke = Ke + w * (B.T @ D @ B)
    return Ke


def plane_stress_D(E, nu):
    """2D plane stress constitutive matrix."""
    c = E / (1 - nu**2)
    return c * jnp.array([[1.0, nu, 0.0],
                           [nu, 1.0, 0.0],
                           [0.0, 0.0, (1-nu)/2]])


def assemble_scalar_matrix(elements, ke_ref, coeff, n_nodes):
    """Vectorized assembly: K = Σ coeff[e] * ke_ref using scatter.

    For regular grids, all elements share the same reference stiffness,
    just scaled by per-element coefficient.

    Args:
        elements: (n_elem, 4) connectivity
        ke_ref: (4, 4) reference element matrix
        coeff: (n_elem,) per-element scaling coefficients
        n_nodes: number of nodes
    Returns:
        K: (n_nodes, n_nodes) assembled matrix
    """
    n_elem = elements.shape[0]
    K = jnp.zeros((n_nodes, n_nodes))

    # Expand connectivity to (n_elem, 4, 4) index pairs
    rows = elements[:, :, None].repeat(4, axis=2)  # (n_elem, 4, 4)
    cols = elements[:, None, :].repeat(4, axis=1)   # (n_elem, 4, 4)

    # Scale element matrices by coefficient
    ke_scaled = coeff[:, None, None] * ke_ref[None, :, :]  # (n_elem, 4, 4)

    # Scatter-add
    K = K.at[rows.ravel(), cols.ravel()].add(ke_scaled.ravel())
    return K


def assemble_elasticity_matrix(elements, ke_ref, coeff, n_nodes):
    """Vectorized assembly for 2D elasticity (2 DOF/node).

    Args:
        elements: (n_elem, 4) connectivity
        ke_ref: (8, 8) reference element stiffness
        coeff: (n_elem,) per-element scaling (e.g., E(ρ)/E0)
        n_nodes: number of nodes
    Returns:
        K: (2*n_nodes, 2*n_nodes) assembled stiffness
    """
    n_dof = 2 * n_nodes
    K = jnp.zeros((n_dof, n_dof))

    # Build DOF connectivity: (n_elem, 8)
    dofs = jnp.zeros((elements.shape[0], 8), dtype=jnp.int32)
    dofs = dofs.at[:, 0].set(2 * elements[:, 0])
    dofs = dofs.at[:, 1].set(2 * elements[:, 0] + 1)
    dofs = dofs.at[:, 2].set(2 * elements[:, 1])
    dofs = dofs.at[:, 3].set(2 * elements[:, 1] + 1)
    dofs = dofs.at[:, 4].set(2 * elements[:, 2])
    dofs = dofs.at[:, 5].set(2 * elements[:, 2] + 1)
    dofs = dofs.at[:, 6].set(2 * elements[:, 3])
    dofs = dofs.at[:, 7].set(2 * elements[:, 3] + 1)

    rows = dofs[:, :, None].repeat(8, axis=2)  # (n_elem, 8, 8)
    cols = dofs[:, None, :].repeat(8, axis=1)

    ke_scaled = coeff[:, None, None] * ke_ref[None, :, :]

    K = K.at[rows.ravel(), cols.ravel()].add(ke_scaled.ravel())
    return K


def apply_dirichlet_penalty(K, F, bc_dofs, bc_vals, penalty=1e20):
    """Apply Dirichlet BC via penalty method."""
    K_mod = K.at[bc_dofs, bc_dofs].add(penalty)
    F_mod = F.at[bc_dofs].add(penalty * bc_vals)
    return K_mod, F_mod
