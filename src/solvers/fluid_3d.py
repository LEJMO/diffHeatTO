"""3D Stokes-Brinkman fluid solver for topology optimization.

Decoupled velocity solve on H8 hexahedral mesh with pressure-correction
projection to approximately enforce the incompressibility constraint:
  Step 1: Solve decoupled momentum equations for u*, v*, w*
  Step 2: Solve pressure Poisson: nabla^2 p = div(u*)
  Step 3: Project: u = u* - M_L^{-1} grad(p)

Each velocity component is solved independently as a scalar system
using the sparse solver with custom_vjp for JAX AD.
"""
import jax.numpy as jnp
from . import fem3d
from . import sparse_solve


def inverse_permeability(rho, alpha_max=2.5e4, q=0.1):
    """Borrvall-Petersson interpolation. rho=1 -> solid (blocked), rho=0 -> fluid (open)."""
    return alpha_max * rho * (1.0 + q) / ((1.0 - rho) + q)


def _compute_divergence(u_vel, v_vel, w_vel, elements, Ce_x, Ce_y, Ce_z, n_nodes):
    """Compute weak divergence: assembled (Ce_x^T u + Ce_y^T v + Ce_z^T w)."""
    u_loc = u_vel[elements]  # (n_elem, 8)
    v_loc = v_vel[elements]
    w_loc = w_vel[elements]
    # Ce_x^T @ u_e per element = u_loc @ Ce_x (see note in docstring)
    div_loc = u_loc @ Ce_x + v_loc @ Ce_y + w_loc @ Ce_z  # (n_elem, 8)
    div_rhs = jnp.zeros(n_nodes)
    div_rhs = div_rhs.at[elements.ravel()].add(div_loc.ravel())
    return div_rhs


def _pressure_correction(u_vel, v_vel, w_vel, elements, n_nodes, n_elem,
                          Ke_ref, Me_ref, Ce_x, Ce_y, Ce_z,
                          bc_config):
    """One-step pressure-correction projection.

    Solves pressure Poisson from velocity divergence, then corrects
    velocities using the lumped mass matrix inverse.
    """
    inlet = bc_config['inlet_nodes']
    outlet = bc_config['outlet_nodes']
    walls = bc_config['wall_nodes']
    u_in = bc_config['inlet_velocity']

    # Compute divergence source
    div_rhs = _compute_divergence(u_vel, v_vel, w_vel, elements,
                                  Ce_x, Ce_y, Ce_z, n_nodes)

    # Solve pressure Poisson: Ke @ p = div_rhs, with p = 0 at outlet
    p_bc_dofs = outlet.astype(jnp.int32)
    p_bc_vals = jnp.zeros(len(p_bc_dofs))
    pressure = sparse_solve.solve_scalar(
        elements, (jnp.ones(n_elem),), div_rhs, n_nodes,
        p_bc_dofs, p_bc_vals, (Ke_ref,))

    # Compute weak pressure gradient: Ce_x @ p per element
    p_loc = pressure[elements]  # (n_elem, 8)
    corr_x_loc = p_loc @ Ce_x.T  # (n_elem, 8)
    corr_y_loc = p_loc @ Ce_y.T
    corr_z_loc = p_loc @ Ce_z.T

    # Assemble corrections
    corr_x = jnp.zeros(n_nodes).at[elements.ravel()].add(corr_x_loc.ravel())
    corr_y = jnp.zeros(n_nodes).at[elements.ravel()].add(corr_y_loc.ravel())
    corr_z = jnp.zeros(n_nodes).at[elements.ravel()].add(corr_z_loc.ravel())

    # Lumped mass matrix (row sum of consistent mass matrix)
    mass_row = jnp.sum(Me_ref, axis=1)  # (8,)
    M_lumped = jnp.zeros(n_nodes)
    M_lumped = M_lumped.at[elements.ravel()].add(
        jnp.broadcast_to(mass_row, (n_elem, 8)).ravel())
    M_lumped = jnp.maximum(M_lumped, 1e-30)

    # Correct velocities
    u_vel = u_vel - corr_x / M_lumped
    v_vel = v_vel - corr_y / M_lumped
    w_vel = w_vel - corr_z / M_lumped

    # Re-impose Dirichlet BCs
    u_vel = u_vel.at[inlet].set(u_in)
    u_vel = u_vel.at[walls].set(0.0)
    v_vel = v_vel.at[inlet].set(0.0)
    v_vel = v_vel.at[outlet].set(0.0)
    v_vel = v_vel.at[walls].set(0.0)
    w_vel = w_vel.at[inlet].set(0.0)
    w_vel = w_vel.at[outlet].set(0.0)
    w_vel = w_vel.at[walls].set(0.0)

    return u_vel, v_vel, w_vel, pressure


def solve_stokes_3d(elements, rho, n_nodes, Ke_ref, Me_ref,
                    bc_config, mu=1.0, alpha_max=2.5e4, q_brink=0.1,
                    Ce_x=None, Ce_y=None, Ce_z=None):
    """Solve 3D Stokes-Brinkman with optional pressure-correction projection.

    When Ce_x, Ce_y, Ce_z are provided, a pressure-correction step is
    applied after the decoupled velocity solve to approximately enforce
    the incompressibility constraint div(u) = 0.

    Args:
        elements: (n_elem, 8) H8 connectivity
        rho: (n_elem,) design densities (1=solid, 0=fluid)
        n_nodes: int
        Ke_ref: (8, 8) diffusion reference matrix
        Me_ref: (8, 8) mass reference matrix
        bc_config: dict with inlet_nodes, outlet_nodes, wall_nodes, inlet_velocity
        mu: dynamic viscosity
        alpha_max: maximum inverse permeability
        q_brink: Brinkman convexity parameter
        Ce_x, Ce_y, Ce_z: (8, 8) convection reference matrices (optional)

    Returns:
        velocity: (n_nodes, 3) velocity field [u, v, w]
        pressure_drop: scalar estimate of pressure drop
    """
    n_elem = elements.shape[0]

    # Per-element inverse permeability
    alpha_e = inverse_permeability(rho, alpha_max, q_brink)

    # Velocity stiffness: K_vel = mu * Ke_ref + alpha(rho) * Me_ref
    vel_ke_refs = (Ke_ref, Me_ref)
    vel_coeffs = (mu * jnp.ones(n_elem), alpha_e)

    inlet = bc_config['inlet_nodes']
    outlet = bc_config['outlet_nodes']
    walls = bc_config['wall_nodes']
    u_in = bc_config['inlet_velocity']

    # --- u-component (streamwise, x-direction) ---
    F_u = jnp.zeros(n_nodes)
    bc_u_dofs = jnp.concatenate([inlet, walls]).astype(jnp.int32)
    bc_u_vals = jnp.concatenate([
        u_in * jnp.ones(len(inlet)),
        jnp.zeros(len(walls)),
    ])

    u_vel = sparse_solve.solve_scalar(
        elements, vel_coeffs, F_u, n_nodes,
        bc_u_dofs, bc_u_vals, vel_ke_refs)

    # --- v-component (transverse, y-direction) ---
    F_v = jnp.zeros(n_nodes)
    bc_v_dofs = jnp.concatenate([inlet, outlet, walls]).astype(jnp.int32)
    bc_v_vals = jnp.zeros(len(bc_v_dofs))

    v_vel = sparse_solve.solve_scalar(
        elements, vel_coeffs, F_v, n_nodes,
        bc_v_dofs, bc_v_vals, vel_ke_refs)

    # --- w-component (vertical, z-direction) ---
    F_w = jnp.zeros(n_nodes)
    bc_w_dofs = jnp.concatenate([inlet, outlet, walls]).astype(jnp.int32)
    bc_w_vals = jnp.zeros(len(bc_w_dofs))

    w_vel = sparse_solve.solve_scalar(
        elements, vel_coeffs, F_w, n_nodes,
        bc_w_dofs, bc_w_vals, vel_ke_refs)

    # --- Pressure-correction projection (if convection matrices provided) ---
    if Ce_x is not None and Ce_y is not None and Ce_z is not None:
        u_vel, v_vel, w_vel, _ = _pressure_correction(
            u_vel, v_vel, w_vel, elements, n_nodes, n_elem,
            Ke_ref, Me_ref, Ce_x, Ce_y, Ce_z, bc_config)

    velocity = jnp.stack([u_vel, v_vel, w_vel], axis=-1)  # (n_nodes, 3)

    # Pressure drop estimate: mean Brinkman resistance along streamwise direction
    u_elem_avg = jnp.mean(u_vel[elements], axis=1)
    pressure_drop = jnp.sum(alpha_e * u_elem_avg**2) / n_elem

    return velocity, pressure_drop


def compute_divergence_metric(velocity, elements, Ce_x, Ce_y, Ce_z, n_nodes):
    """Compute relative divergence metric ||div(u)||_2 / ||u||_2.

    For post-hoc verification only (not called during optimization).
    """
    u_vel, v_vel, w_vel = velocity[:, 0], velocity[:, 1], velocity[:, 2]
    div_rhs = _compute_divergence(u_vel, v_vel, w_vel, elements,
                                  Ce_x, Ce_y, Ce_z, n_nodes)
    div_norm = jnp.sqrt(jnp.sum(div_rhs**2))
    vel_norm = jnp.sqrt(jnp.sum(velocity**2))
    return div_norm / (vel_norm + 1e-30)
