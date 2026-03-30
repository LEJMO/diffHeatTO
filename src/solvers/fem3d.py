"""3D FEM infrastructure on structured hexahedral meshes.

H8 (8-node hexahedral) elements with 2x2x2 Gauss quadrature.
All operations are JAX-compatible for automatic differentiation.
"""
import jax
import jax.numpy as jnp

# 2x2x2 Gauss quadrature for hexahedra
_g = 1.0 / jnp.sqrt(3.0)
_gp = jnp.array([
    [-_g, -_g, -_g], [_g, -_g, -_g], [_g, _g, -_g], [-_g, _g, -_g],
    [-_g, -_g,  _g], [_g, -_g,  _g], [_g, _g,  _g], [-_g, _g,  _g],
])
GAUSS_PTS_3D = _gp
GAUSS_WTS_3D = jnp.ones(8)  # all weights = 1 for 2x2x2


def shape_functions_3d(xi, eta, zeta):
    """H8 shape functions and natural derivatives.

    Node ordering:
    0: (-1,-1,-1), 1: (+1,-1,-1), 2: (+1,+1,-1), 3: (-1,+1,-1)
    4: (-1,-1,+1), 5: (+1,-1,+1), 6: (+1,+1,+1), 7: (-1,+1,+1)

    Returns:
        N: (8,) shape function values
        dN: (3, 8) derivatives [dN/dxi, dN/deta, dN/dzeta]
    """
    xm, xp = 1.0 - xi, 1.0 + xi
    em, ep = 1.0 - eta, 1.0 + eta
    zm, zp = 1.0 - zeta, 1.0 + zeta

    N = 0.125 * jnp.array([
        xm*em*zm, xp*em*zm, xp*ep*zm, xm*ep*zm,
        xm*em*zp, xp*em*zp, xp*ep*zp, xm*ep*zp,
    ])

    dN = 0.125 * jnp.array([
        [-em*zm, em*zm, ep*zm, -ep*zm, -em*zp, em*zp, ep*zp, -ep*zp],
        [-xm*zm, -xp*zm, xp*zm, xm*zm, -xm*zp, -xp*zp, xp*zp, xm*zp],
        [-xm*em, -xp*em, -xp*ep, -xm*ep, xm*em, xp*em, xp*ep, xm*ep],
    ])

    return N, dN


def create_mesh_3d(nelx, nely, nelz, lx=1.0, ly=1.0, lz=1.0):
    """Create structured hexahedral mesh.

    Node numbering: node(i,j,k) = i*(ny*nz) + j*nz + k
    where nx=nelx+1, ny=nely+1, nz=nelz+1.
    """
    nx, ny, nz = nelx + 1, nely + 1, nelz + 1
    x = jnp.linspace(0, lx, nx)
    y = jnp.linspace(0, ly, ny)
    z = jnp.linspace(0, lz, nz)

    X, Y, Z = jnp.meshgrid(x, y, z, indexing='ij')
    nodes = jnp.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)

    # Element connectivity
    n_elem = nelx * nely * nelz
    ix, iy, iz = jnp.unravel_index(jnp.arange(n_elem), (nelx, nely, nelz))

    n0 = ix * (ny * nz) + iy * nz + iz
    n1 = (ix + 1) * (ny * nz) + iy * nz + iz
    n2 = (ix + 1) * (ny * nz) + (iy + 1) * nz + iz
    n3 = ix * (ny * nz) + (iy + 1) * nz + iz
    n4 = ix * (ny * nz) + iy * nz + (iz + 1)
    n5 = (ix + 1) * (ny * nz) + iy * nz + (iz + 1)
    n6 = (ix + 1) * (ny * nz) + (iy + 1) * nz + (iz + 1)
    n7 = ix * (ny * nz) + (iy + 1) * nz + (iz + 1)

    elements = jnp.stack([n0, n1, n2, n3, n4, n5, n6, n7], axis=-1)

    return nodes, elements


def compute_ref_matrices_3d(hx, hy, hz):
    """Compute H8 reference element matrices.

    Returns:
        Ke_ref: (8,8) diffusion stiffness
        Me_ref: (8,8) mass matrix
        Ce_x_ref, Ce_y_ref, Ce_z_ref: (8,8) convection matrices
    """
    xe_ref = jnp.array([
        [0, 0, 0], [hx, 0, 0], [hx, hy, 0], [0, hy, 0],
        [0, 0, hz], [hx, 0, hz], [hx, hy, hz], [0, hy, hz],
    ])

    Ke = jnp.zeros((8, 8))
    Me = jnp.zeros((8, 8))
    Ce_x = jnp.zeros((8, 8))
    Ce_y = jnp.zeros((8, 8))
    Ce_z = jnp.zeros((8, 8))

    for gp in range(8):
        xi, eta, zeta = GAUSS_PTS_3D[gp]
        N, dN = shape_functions_3d(xi, eta, zeta)

        J = dN @ xe_ref  # (3, 3)
        detJ = jnp.linalg.det(J)
        Jinv = jnp.linalg.inv(J)
        dNdx = Jinv @ dN  # (3, 8)

        w = GAUSS_WTS_3D[gp] * detJ

        Ke = Ke + w * (dNdx.T @ dNdx)
        Me = Me + w * jnp.outer(N, N)
        Ce_x = Ce_x + w * jnp.outer(N, dNdx[0])
        Ce_y = Ce_y + w * jnp.outer(N, dNdx[1])
        Ce_z = Ce_z + w * jnp.outer(N, dNdx[2])

    return Ke, Me, Ce_x, Ce_y, Ce_z


def compute_elast_ref_3d(hx, hy, hz, nu=0.3):
    """Compute 3D elasticity reference stiffness.

    Uses unit Young's modulus E=1, scaled by actual E at assembly.

    Returns:
        Ke_elast: (24, 24) reference stiffness (3 DOF per node × 8 nodes)
        B_center: (6, 24) strain-displacement at centroid
    """
    xe_ref = jnp.array([
        [0, 0, 0], [hx, 0, 0], [hx, hy, 0], [0, hy, 0],
        [0, 0, hz], [hx, 0, hz], [hx, hy, hz], [0, hy, hz],
    ])

    # 3D isotropic D matrix (unit E)
    D = isotropic_D_3d(1.0, nu)

    Ke = jnp.zeros((24, 24))

    for gp in range(8):
        xi, eta, zeta = GAUSS_PTS_3D[gp]
        N, dN = shape_functions_3d(xi, eta, zeta)
        J = dN @ xe_ref
        detJ = jnp.linalg.det(J)
        Jinv = jnp.linalg.inv(J)
        dNdx = Jinv @ dN  # (3, 8)
        w = GAUSS_WTS_3D[gp] * detJ

        B = strain_displacement_3d(dNdx)  # (6, 24)
        Ke = Ke + w * (B.T @ D @ B)

    # B at centroid
    N_c, dN_c = shape_functions_3d(0.0, 0.0, 0.0)
    J_c = dN_c @ xe_ref
    Jinv_c = jnp.linalg.inv(J_c)
    dNdx_c = Jinv_c @ dN_c
    B_center = strain_displacement_3d(dNdx_c)

    return Ke, B_center


def strain_displacement_3d(dNdx):
    """Build 3D strain-displacement matrix B (6×24).

    Strain vector: [eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_xz]
    """
    B = jnp.zeros((6, 24))
    for i in range(8):
        B = B.at[0, 3*i].set(dNdx[0, i])     # eps_xx
        B = B.at[1, 3*i+1].set(dNdx[1, i])   # eps_yy
        B = B.at[2, 3*i+2].set(dNdx[2, i])   # eps_zz
        B = B.at[3, 3*i].set(dNdx[1, i])      # gamma_xy
        B = B.at[3, 3*i+1].set(dNdx[0, i])
        B = B.at[4, 3*i+1].set(dNdx[2, i])    # gamma_yz
        B = B.at[4, 3*i+2].set(dNdx[1, i])
        B = B.at[5, 3*i].set(dNdx[2, i])      # gamma_xz
        B = B.at[5, 3*i+2].set(dNdx[0, i])
    return B


def isotropic_D_3d(E, nu):
    """3D isotropic elasticity matrix (6×6)."""
    lam = E * nu / ((1 + nu) * (1 - 2*nu))
    mu = E / (2 * (1 + nu))

    D = jnp.array([
        [lam + 2*mu, lam, lam, 0, 0, 0],
        [lam, lam + 2*mu, lam, 0, 0, 0],
        [lam, lam, lam + 2*mu, 0, 0, 0],
        [0, 0, 0, mu, 0, 0],
        [0, 0, 0, 0, mu, 0],
        [0, 0, 0, 0, 0, mu],
    ])
    return D
