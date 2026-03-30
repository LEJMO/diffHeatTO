"""Q2-Q1 Taylor-Hood hexahedral elements for 3D Stokes-Brinkman.

Velocity: 27-node tri-quadratic (Q2) hexahedral elements.
Pressure:  8-node tri-linear  (Q1) hexahedral elements.
Gauss quadrature: 3x3x3 = 27 points.

The Q2-Q1 pair satisfies the inf-sup (LBB) stability condition,
ensuring a stable velocity-pressure discretization without spurious
pressure modes.

Node ordering within Q2 element:
  Local index = a*9 + b*3 + c, where a,b,c in {0,1,2}
  Reference coordinates: xi = a-1, eta = b-1, zeta = c-1
  Corners (8):   a,b,c in {0,2}  -> H8-compatible subset
  Mid-edges (12): exactly one index = 1
  Mid-faces (6):  exactly two indices = 1
  Center (1):     a=b=c=1

Q1 pressure nodes coincide with the 8 corner nodes of Q2.
"""
import numpy as np
import jax.numpy as jnp


# ============================================================
# 1D quadratic Lagrange basis on [-1, 1]
# ============================================================

def _L(idx, xi):
    """1D quadratic Lagrange basis at node idx in {0,1,2}.

    idx 0: node at xi=-1,  L0(xi) = xi*(xi-1)/2
    idx 1: node at xi=0,   L1(xi) = 1 - xi^2
    idx 2: node at xi=+1,  L2(xi) = xi*(xi+1)/2
    """
    if idx == 0:
        return xi * (xi - 1.0) / 2.0
    elif idx == 1:
        return 1.0 - xi * xi
    else:
        return xi * (xi + 1.0) / 2.0


def _dL(idx, xi):
    """Derivative of 1D quadratic Lagrange basis."""
    if idx == 0:
        return xi - 0.5
    elif idx == 1:
        return -2.0 * xi
    else:
        return xi + 0.5


# ============================================================
# Q2 shape functions (27 nodes)
# ============================================================

def shape_q2(xi, eta, zeta):
    """Tri-quadratic Q2 shape functions and natural derivatives.

    Returns:
        N:  (27,)   shape function values
        dN: (3, 27) derivatives [dN/dxi, dN/deta, dN/dzeta]
    """
    N = np.zeros(27)
    dN = np.zeros((3, 27))

    for a in range(3):
        La = _L(a, xi)
        dLa = _dL(a, xi)
        for b in range(3):
            Lb = _L(b, eta)
            dLb = _dL(b, eta)
            for c in range(3):
                Lc = _L(c, zeta)
                dLc = _dL(c, zeta)
                idx = a * 9 + b * 3 + c
                N[idx] = La * Lb * Lc
                dN[0, idx] = dLa * Lb * Lc
                dN[1, idx] = La * dLb * Lc
                dN[2, idx] = La * Lb * dLc

    return N, dN


# ============================================================
# Q1 shape functions (8 nodes) — tri-linear, same as H8
# ============================================================

# H8 corner reference coordinates
_Q1_CORNERS = np.array([
    [-1, -1, -1], [+1, -1, -1], [+1, +1, -1], [-1, +1, -1],
    [-1, -1, +1], [+1, -1, +1], [+1, +1, +1], [-1, +1, +1],
], dtype=np.float64)


def shape_q1(xi, eta, zeta):
    """Tri-linear Q1 (H8) shape functions.

    Returns:
        N:  (8,)   shape function values
        dN: (3, 8) derivatives
    """
    N = np.zeros(8)
    dN = np.zeros((3, 8))

    for i in range(8):
        xi0, eta0, zeta0 = _Q1_CORNERS[i]
        N[i] = 0.125 * (1 + xi0 * xi) * (1 + eta0 * eta) * (1 + zeta0 * zeta)
        dN[0, i] = 0.125 * xi0 * (1 + eta0 * eta) * (1 + zeta0 * zeta)
        dN[1, i] = 0.125 * (1 + xi0 * xi) * eta0 * (1 + zeta0 * zeta)
        dN[2, i] = 0.125 * (1 + xi0 * xi) * (1 + eta0 * eta) * zeta0

    return N, dN


# ============================================================
# Gauss quadrature 3x3x3 = 27 points
# ============================================================

_GP_1D = np.array([-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)])
_GW_1D = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])


def gauss_points_3x3x3():
    """Return (27, 3) points and (27,) weights for 3x3x3 quadrature."""
    pts = np.zeros((27, 3))
    wts = np.zeros(27)
    idx = 0
    for i in range(3):
        for j in range(3):
            for k in range(3):
                pts[idx] = [_GP_1D[i], _GP_1D[j], _GP_1D[k]]
                wts[idx] = _GW_1D[i] * _GW_1D[j] * _GW_1D[k]
                idx += 1
    return pts, wts


# Precompute Gauss points/weights (module-level constant)
GAUSS_PTS_27, GAUSS_WTS_27 = gauss_points_3x3x3()


# ============================================================
# Q2 corner ↔ Q1 mapping
# ============================================================

# Map from Q1 local index (0-7) to Q2 local index (0-26).
# Q1 corner i has reference coords _Q1_CORNERS[i].
# Q2 local index = a*9 + b*3 + c, where (a,b,c) = (xi0+1, eta0+1, zeta0+1)
Q2_CORNER_MAP = np.array([
    0 * 9 + 0 * 3 + 0,   # Q1 corner 0: (-1,-1,-1) → Q2 (0,0,0)
    2 * 9 + 0 * 3 + 0,   # Q1 corner 1: (+1,-1,-1) → Q2 (2,0,0)
    2 * 9 + 2 * 3 + 0,   # Q1 corner 2: (+1,+1,-1) → Q2 (2,2,0)
    0 * 9 + 2 * 3 + 0,   # Q1 corner 3: (-1,+1,-1) → Q2 (0,2,0)
    0 * 9 + 0 * 3 + 2,   # Q1 corner 4: (-1,-1,+1) → Q2 (0,0,2)
    2 * 9 + 0 * 3 + 2,   # Q1 corner 5: (+1,-1,+1) → Q2 (2,0,2)
    2 * 9 + 2 * 3 + 2,   # Q1 corner 6: (+1,+1,+1) → Q2 (2,2,2)
    0 * 9 + 2 * 3 + 2,   # Q1 corner 7: (-1,+1,+1) → Q2 (0,2,2)
], dtype=np.int32)
# Result: [0, 18, 24, 6, 2, 20, 26, 8]


# ============================================================
# Mesh creation
# ============================================================

def create_q2q1_mesh(nelx, nely, nelz, lx=1.0, ly=1.0, lz=1.0):
    """Create structured Q2-Q1 hexahedral mesh.

    Q2 velocity grid:  (2*nelx+1) x (2*nely+1) x (2*nelz+1) nodes
    Q1 pressure grid:  (nelx+1)   x (nely+1)   x (nelz+1)   nodes

    The Q1 nodes are a subset of Q2 nodes (at even grid indices).

    Returns dict with:
        vel_nodes:     (n_vel_nodes, 3) physical coordinates
        vel_elements:  (n_elem, 27) Q2 connectivity
        pres_elements: (n_elem, 8)  Q1 connectivity
        q1_to_q2:     (n_pres_nodes,) mapping from Q1 global to Q2 global
        ... and metadata
    """
    # Q2 grid dimensions
    nx_q2 = 2 * nelx + 1
    ny_q2 = 2 * nely + 1
    nz_q2 = 2 * nelz + 1
    n_vel_nodes = nx_q2 * ny_q2 * nz_q2

    # Q1 grid dimensions
    nx_q1 = nelx + 1
    ny_q1 = nely + 1
    nz_q1 = nelz + 1
    n_pres_nodes = nx_q1 * ny_q1 * nz_q1

    # Node coordinates (Q2 grid)
    x = np.linspace(0, lx, nx_q2)
    y = np.linspace(0, ly, ny_q2)
    z = np.linspace(0, lz, nz_q2)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    vel_nodes = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    # Element connectivity — vectorized over all elements
    n_elem = nelx * nely * nelz
    e_idx = np.arange(n_elem)
    ex = e_idx // (nely * nelz)
    ey = (e_idx % (nely * nelz)) // nelz
    ez = e_idx % nelz

    # Q2 velocity connectivity (27 nodes per element)
    vel_elements = np.zeros((n_elem, 27), dtype=np.int32)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                local = a * 9 + b * 3 + c
                gi = 2 * ex + a
                gj = 2 * ey + b
                gk = 2 * ez + c
                vel_elements[:, local] = gi * ny_q2 * nz_q2 + gj * nz_q2 + gk

    # Q1 pressure connectivity (8 corner nodes per element)
    pres_elements = np.zeros((n_elem, 8), dtype=np.int32)
    corners_offsets = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                       (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    for i, (di, dj, dk) in enumerate(corners_offsets):
        pi = ex + di
        pj = ey + dj
        pk = ez + dk
        pres_elements[:, i] = pi * ny_q1 * nz_q1 + pj * nz_q1 + pk

    # Q1-to-Q2 global node mapping (pressure node k → velocity node)
    # Q1 node (ix,iy,iz) in Q1 grid → Q2 node (2*ix, 2*iy, 2*iz) in Q2 grid
    q1_to_q2 = np.zeros(n_pres_nodes, dtype=np.int32)
    for ix in range(nx_q1):
        for iy in range(ny_q1):
            for iz in range(nz_q1):
                q1_idx = ix * ny_q1 * nz_q1 + iy * nz_q1 + iz
                q2_idx = (2 * ix) * ny_q2 * nz_q2 + (2 * iy) * nz_q2 + (2 * iz)
                q1_to_q2[q1_idx] = q2_idx

    return {
        'vel_nodes': vel_nodes,
        'vel_elements': vel_elements,
        'pres_elements': pres_elements,
        'n_vel_nodes': n_vel_nodes,
        'n_pres_nodes': n_pres_nodes,
        'n_elem': n_elem,
        'q1_to_q2': q1_to_q2,
        'nelx': nelx, 'nely': nely, 'nelz': nelz,
        'lx': lx, 'ly': ly, 'lz': lz,
        'nx_q2': nx_q2, 'ny_q2': ny_q2, 'nz_q2': nz_q2,
    }


# ============================================================
# Reference element matrices
# ============================================================

def compute_ref_matrices_q2q1(hx, hy, hz):
    """Compute reference element matrices for Q2-Q1 Taylor-Hood.

    For a uniform structured mesh, the Jacobian is constant:
        J = diag(hx/2, hy/2, hz/2),  detJ = hx*hy*hz/8

    Returns dict with:
        Ke_vel:  (27, 27) velocity stiffness (diffusion)
        Me_vel:  (27, 27) velocity mass (Brinkman term)
        Be_x:   (8, 27)  coupling: int(N_p * dN_v/dx)
        Be_y:   (8, 27)  coupling: int(N_p * dN_v/dy)
        Be_z:   (8, 27)  coupling: int(N_p * dN_v/dz)
        Me_pres: (8, 8)  pressure mass (for preconditioner)
    """
    # Jacobian for uniform hex: J = diag(hx/2, hy/2, hz/2)
    Jinv_diag = np.array([2.0 / hx, 2.0 / hy, 2.0 / hz])
    detJ = hx * hy * hz / 8.0

    # Initialize matrices
    Ke_vel = np.zeros((27, 27))
    Me_vel = np.zeros((27, 27))
    Be_x = np.zeros((8, 27))
    Be_y = np.zeros((8, 27))
    Be_z = np.zeros((8, 27))
    Me_pres = np.zeros((8, 8))

    # Convection matrices for thermal solver (Q2-Q2)
    Ce_x = np.zeros((27, 27))
    Ce_y = np.zeros((27, 27))
    Ce_z = np.zeros((27, 27))

    for gp in range(27):
        xi, eta, zeta = GAUSS_PTS_27[gp]
        w = GAUSS_WTS_27[gp] * detJ

        # Q2 shape functions (velocity)
        N_v, dN_v_ref = shape_q2(xi, eta, zeta)
        # Physical derivatives: dN_v_phys[i,:] = Jinv_diag[i] * dN_v_ref[i,:]
        dN_v = np.diag(Jinv_diag) @ dN_v_ref  # (3, 27)

        # Q1 shape functions (pressure)
        N_p, dN_p_ref = shape_q1(xi, eta, zeta)

        # Velocity stiffness: int(grad(N_v) . grad(N_v))
        Ke_vel += w * (dN_v.T @ dN_v)

        # Velocity mass: int(N_v * N_v)
        Me_vel += w * np.outer(N_v, N_v)

        # Pressure-velocity coupling: int(N_p * div(N_v))
        # B_x[i,j] = int(N_p_i * dN_v_j/dx)
        Be_x += w * np.outer(N_p, dN_v[0])
        Be_y += w * np.outer(N_p, dN_v[1])
        Be_z += w * np.outer(N_p, dN_v[2])

        # Pressure mass
        Me_pres += w * np.outer(N_p, N_p)

        # Q2 convection matrices (for thermal solver)
        Ce_x += w * np.outer(N_v, dN_v[0])
        Ce_y += w * np.outer(N_v, dN_v[1])
        Ce_z += w * np.outer(N_v, dN_v[2])

    return {
        'Ke_vel': Ke_vel,
        'Me_vel': Me_vel,
        'Be_x': Be_x,
        'Be_y': Be_y,
        'Be_z': Be_z,
        'Me_pres': Me_pres,
        'Ce_x': Ce_x,
        'Ce_y': Ce_y,
        'Ce_z': Ce_z,
    }


# ============================================================
# Thermal (scalar) reference matrices on Q1 mesh
# ============================================================

def compute_scalar_ref_matrices_q1(hx, hy, hz):
    """Compute Q1 (H8) reference matrices for thermal/scalar PDEs.

    Same as fem3d.compute_ref_matrices_3d but using numpy (not JAX).
    Uses 2x2x2 Gauss quadrature (sufficient for Q1).

    Returns:
        Ke: (8,8) diffusion stiffness
        Me: (8,8) mass matrix
    """
    Jinv_diag = np.array([2.0 / hx, 2.0 / hy, 2.0 / hz])
    detJ = hx * hy * hz / 8.0

    # 2x2x2 Gauss points
    g = 1.0 / np.sqrt(3.0)
    gpts = np.array([
        [-g, -g, -g], [g, -g, -g], [g, g, -g], [-g, g, -g],
        [-g, -g, g], [g, -g, g], [g, g, g], [-g, g, g],
    ])

    Ke = np.zeros((8, 8))
    Me = np.zeros((8, 8))

    for gp in range(8):
        xi, eta, zeta = gpts[gp]
        N_p, dN_p_ref = shape_q1(xi, eta, zeta)
        dN_p = np.diag(Jinv_diag) @ dN_p_ref
        w = 1.0 * detJ  # weight = 1 for 2x2x2

        Ke += w * (dN_p.T @ dN_p)
        Me += w * np.outer(N_p, N_p)

    return Ke, Me


# ============================================================
# Utility: identify boundary nodes on Q2 mesh
# ============================================================

def identify_boundary_nodes_q2(vel_nodes, lx, ly, lz, tol=1e-10):
    """Identify boundary node sets on the Q2 velocity mesh.

    Returns dict with arrays of node indices for:
        inlet:  x ≈ 0
        outlet: x ≈ lx
        walls:  y,z boundaries (excluding inlet/outlet)
        bottom: z ≈ 0
        top:    z ≈ lz
    """
    x = vel_nodes[:, 0]
    y = vel_nodes[:, 1]
    z = vel_nodes[:, 2]

    inlet = np.where(x < tol)[0]
    outlet = np.where(x > lx - tol)[0]

    is_io = np.isin(np.arange(len(x)), np.concatenate([inlet, outlet]))
    is_bdry = (y < tol) | (y > ly - tol) | (z < tol) | (z > lz - tol)
    walls = np.where(is_bdry & ~is_io)[0]

    bottom = np.where(z < tol)[0]
    top = np.where(z > lz - tol)[0]

    return {
        'inlet': inlet,
        'outlet': outlet,
        'walls': walls,
        'bottom': bottom,
        'top': top,
    }


def identify_boundary_nodes_q1(pres_nodes_coords, lx, ly, lz, tol=1e-10):
    """Identify boundary node sets on the Q1 pressure mesh.

    For pressure, typically only outlet (p=0) is needed.
    """
    x = pres_nodes_coords[:, 0]

    outlet = np.where(x > lx - tol)[0]

    return {
        'outlet': outlet,
    }
