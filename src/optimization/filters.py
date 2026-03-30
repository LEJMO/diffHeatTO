"""Density filters and projection for topology optimization."""
import numpy as np
import scipy.sparse as sp
import jax
import jax.numpy as jnp
from jax import custom_vjp


def density_filter(rho, nelx, nely, radius=1.5):
    """Cone-weighted density filter on structured grid.

    Smooths the design field to ensure mesh-independent and checkerboard-free results.

    Args:
        rho: (nelx*nely,) raw design variables
        nelx, nely: grid dimensions
        radius: filter radius in element lengths
    Returns:
        rho_filtered: (nelx*nely,) filtered densities
    """
    rho_2d = rho.reshape(nelx, nely)
    r_int = int(jnp.ceil(radius))

    # Build filter kernel
    ix = jnp.arange(-r_int, r_int + 1)
    iy = jnp.arange(-r_int, r_int + 1)
    IX, IY = jnp.meshgrid(ix, iy, indexing='ij')
    dist = jnp.sqrt(IX**2 + IY**2)
    kernel = jnp.maximum(radius - dist, 0.0)

    # Apply filter with padding
    padded = jnp.pad(rho_2d, r_int, mode='edge')
    filtered = jnp.zeros_like(rho_2d)
    weight_sum = jnp.zeros_like(rho_2d)

    for di in range(2 * r_int + 1):
        for dj in range(2 * r_int + 1):
            w = kernel[di, dj]
            filtered = filtered + w * padded[di:di+nelx, dj:dj+nely]
            weight_sum = weight_sum + w

    return (filtered / weight_sum).ravel()


def heaviside_projection(rho, beta=1.0, eta=0.5):
    """Smooth Heaviside projection for crisp 0/1 designs.

    Args:
        rho: filtered densities
        beta: sharpness parameter (increase during optimization)
        eta: threshold (typically 0.5)
    Returns:
        rho_proj: projected densities closer to 0/1
    """
    num = jnp.tanh(beta * eta) + jnp.tanh(beta * (rho - eta))
    den = jnp.tanh(beta * eta) + jnp.tanh(beta * (1.0 - eta))
    return num / den


def volume_fraction(rho):
    """Compute volume fraction."""
    return jnp.mean(rho)


# ============================================================
# Sparse filter matrix approach (efficient for large meshes)
# ============================================================

def build_filter_matrix_3d(nelx, nely, nelz, radius=1.5, hx=1.0, hy=1.0, hz=1.0):
    """Build sparse filter matrix H for 3D structured grid.

    H[i,j] = w(d_ij) / sum_k w(d_ik) where w(d) = max(0, R - d)
    and d_ij is the distance between element centers i and j.

    Args:
        nelx, nely, nelz: grid dimensions
        radius: filter radius in element lengths (before scaling by h)
        hx, hy, hz: element sizes

    Returns:
        H: (n_elem, n_elem) sparse CSR matrix (row-normalized)
    """
    n_elem = nelx * nely * nelz
    r_int = int(np.ceil(radius))

    # Element center offsets within radius
    di = np.arange(-r_int, r_int + 1)
    dj = np.arange(-r_int, r_int + 1)
    dk = np.arange(-r_int, r_int + 1)
    DI, DJ, DK = np.meshgrid(di, dj, dk, indexing='ij')
    dist = np.sqrt((DI * hx) ** 2 + (DJ * hy) ** 2 + (DK * hz) ** 2)
    R_phys = radius * min(hx, hy, hz)
    weights = np.maximum(R_phys - dist, 0.0)
    mask = weights > 0

    # Flatten to list of (offset, weight) pairs
    offsets_i = DI[mask]
    offsets_j = DJ[mask]
    offsets_k = DK[mask]
    w_vals = weights[mask]

    # Build sparse triplets vectorized
    # Source element (ex, ey, ez) with flat index ex*nely*nelz + ey*nelz + ez
    e_idx = np.arange(n_elem)
    ex = e_idx // (nely * nelz)
    ey = (e_idx % (nely * nelz)) // nelz
    ez = e_idx % nelz

    rows_list = []
    cols_list = []
    vals_list = []

    for s in range(len(offsets_i)):
        oi, oj, ok = int(offsets_i[s]), int(offsets_j[s]), int(offsets_k[s])
        w = float(w_vals[s])

        # Neighbor coordinates (clamp to boundary)
        nx_ = np.clip(ex + oi, 0, nelx - 1)
        ny_ = np.clip(ey + oj, 0, nely - 1)
        nz_ = np.clip(ez + ok, 0, nelz - 1)

        # Neighbor flat indices
        j_idx = nx_ * nely * nelz + ny_ * nelz + nz_

        rows_list.append(e_idx)
        cols_list.append(j_idx)
        vals_list.append(np.full(n_elem, w))

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)

    H_raw = sp.csr_matrix((vals, (rows, cols)), shape=(n_elem, n_elem))
    H_raw.sum_duplicates()

    # Row-normalize
    row_sums = np.asarray(H_raw.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    D_inv = sp.diags(1.0 / row_sums)
    H = D_inv @ H_raw

    return H


def build_filter_matrix_2d(nelx, nely, radius=1.5):
    """Build sparse filter matrix H for 2D structured grid.

    Uses edge-clamped (same as edge-padded) boundary treatment.
    """
    n_elem = nelx * nely
    r_int = int(np.ceil(radius))

    di = np.arange(-r_int, r_int + 1)
    dj = np.arange(-r_int, r_int + 1)
    DI, DJ = np.meshgrid(di, dj, indexing='ij')
    dist = np.sqrt(DI ** 2 + DJ ** 2)
    weights = np.maximum(radius - dist, 0.0)
    mask = weights > 0

    offsets_i = DI[mask]
    offsets_j = DJ[mask]
    w_vals = weights[mask]

    e_idx = np.arange(n_elem)
    ex = e_idx // nely
    ey = e_idx % nely

    rows_list, cols_list, vals_list = [], [], []
    for s in range(len(offsets_i)):
        oi, oj = int(offsets_i[s]), int(offsets_j[s])
        w = float(w_vals[s])
        nx_ = np.clip(ex + oi, 0, nelx - 1)
        ny_ = np.clip(ey + oj, 0, nely - 1)
        j_idx = nx_ * nely + ny_
        rows_list.append(e_idx)
        cols_list.append(j_idx)
        vals_list.append(np.full(n_elem, w))

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    H_raw = sp.csr_matrix((vals, (rows, cols)), shape=(n_elem, n_elem))
    H_raw.sum_duplicates()
    row_sums = np.asarray(H_raw.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    return sp.diags(1.0 / row_sums) @ H_raw


@custom_vjp
def sparse_density_filter(rho, H_data, H_indices, H_indptr, n_elem):
    """Apply precomputed sparse filter: rho_filt = H @ rho.

    Args:
        rho: (n_elem,) design variables (JAX array)
        H_data, H_indices, H_indptr: CSR components of filter matrix H
        n_elem: number of elements
    Returns:
        rho_filtered: (n_elem,) filtered densities
    """
    H = sp.csr_matrix((np.asarray(H_data), np.asarray(H_indices),
                        np.asarray(H_indptr)), shape=(n_elem, n_elem))
    rho_np = np.asarray(rho)
    return jnp.array(H @ rho_np)


def sparse_density_filter_fwd(rho, H_data, H_indices, H_indptr, n_elem):
    result = sparse_density_filter(rho, H_data, H_indices, H_indptr, n_elem)
    return result, (H_data, H_indices, H_indptr, n_elem)


def sparse_density_filter_bwd(residuals, g):
    H_data, H_indices, H_indptr, n_elem = residuals
    H = sp.csr_matrix((np.asarray(H_data), np.asarray(H_indices),
                        np.asarray(H_indptr)), shape=(n_elem, n_elem))
    g_np = np.asarray(g)
    # Linear filter: dL/drho = H^T @ dL/drho_filt
    grad_rho = jnp.array(H.T @ g_np)
    return (grad_rho, None, None, None, None)


sparse_density_filter.defvjp(sparse_density_filter_fwd, sparse_density_filter_bwd)
