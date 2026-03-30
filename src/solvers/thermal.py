"""2D steady-state convection-diffusion thermal solver.

Vectorized implementation for JAX AD compatibility.
Solves: ρ_f·c_p·(u·∇T) = ∇·(k(ρ)∇T) + Q
"""
import jax
import jax.numpy as jnp
from . import fem


def thermal_conductivity(rho, k_fluid=0.6, k_solid=200.0, p=3.0):
    """SIMP interpolation for thermal conductivity."""
    return k_fluid + (k_solid - k_fluid) * rho**p


def solve_thermal(nodes, elements, rho, velocity, bc_config,
                  k_fluid=0.6, k_solid=200.0, p_simp=3.0,
                  rho_f=1000.0, cp=4182.0):
    """Solve steady convection-diffusion for temperature.

    Uses vectorized assembly for JAX compatibility.
    """
    n_nodes = nodes.shape[0]
    n_elem = elements.shape[0]

    hx = nodes[elements[0, 1], 0] - nodes[elements[0, 0], 0]
    hy = nodes[elements[0, 3], 1] - nodes[elements[0, 0], 1]

    # Reference element matrices
    Ke_ref, Me_ref = fem._compute_ref_element_scalar_stiffness(hx, hy)

    # Per-element conductivity
    k_e = thermal_conductivity(rho, k_fluid, k_solid, p_simp)

    # Diffusion: K_diff = Σ k_e · Ke_ref
    K_diff = fem.assemble_scalar_matrix(elements, Ke_ref, k_e, n_nodes)

    # Convection: simplified — use element-average velocity
    # C_conv ≈ ρ_f·cp·(1-ρ)·Σ (u_avg · ∇N)
    # For structured grid, approximate convection via upwind scheme
    # Simple approach: add velocity-weighted mass matrix
    fluid_fraction = 1.0 - rho  # convection only in fluid

    # Convection matrix approximation for regular grid:
    # Each element contributes ρ_f·cp·(1-ρ)·u_avg·(∂N/∂x)·N integrated
    # On regular grid with upwind: use asymmetric mass-like matrix
    # Simplified: artificial diffusion approach
    u_elem = jnp.mean(velocity[elements, 0], axis=1)  # (n_elem,) avg u per elem
    v_elem = jnp.mean(velocity[elements, 1], axis=1)
    u_mag = jnp.sqrt(u_elem**2 + v_elem**2)

    # Peclet-based artificial diffusion
    Pe = rho_f * cp * u_mag * jnp.sqrt(hx**2 + hy**2) / (2.0 * k_e + 1e-10)
    art_diff = rho_f * cp * u_mag * jnp.sqrt(hx**2 + hy**2) / 2.0 * jnp.where(
        Pe > 1.0, 1.0 - 1.0 / (Pe + 1e-10), 0.0
    ) * fluid_fraction

    K_art = fem.assemble_scalar_matrix(elements, Ke_ref, art_diff, n_nodes)

    # Convection via streamline integration on regular grid
    # Use a simple upwind scheme: C_ij ≈ ρ_f·cp·(1-ρ)·u·(N_j(downstream) - N_j(upstream)) / 2
    # This is approximated by an asymmetric contribution to the diffusion matrix
    # A more accurate approach: use reference convection matrices
    xe_ref = jnp.array([[0, 0], [hx, 0], [hx, hy], [0, hy]], dtype=jnp.float64)
    Ce_x = jnp.zeros((4, 4))  # convection in x-direction
    Ce_y = jnp.zeros((4, 4))  # convection in y-direction
    for gp in range(4):
        N, dN = fem.shape_functions_at_gp(gp)
        J = dN @ xe_ref
        detJ = jnp.linalg.det(J)
        Jinv = jnp.linalg.inv(J)
        dNdx = Jinv @ dN
        w = fem.GAUSS_WTS[gp] * detJ
        Ce_x = Ce_x + w * jnp.outer(N, dNdx[0])
        Ce_y = Ce_y + w * jnp.outer(N, dNdx[1])

    # Assemble convection: Σ ρ_f·cp·(1-ρ)·(u_e·Ce_x + v_e·Ce_y)
    conv_coeff_x = rho_f * cp * fluid_fraction * u_elem
    conv_coeff_y = rho_f * cp * fluid_fraction * v_elem
    K_conv_x = fem.assemble_scalar_matrix(elements, Ce_x, conv_coeff_x, n_nodes)
    K_conv_y = fem.assemble_scalar_matrix(elements, Ce_y, conv_coeff_y, n_nodes)

    K = K_diff + K_conv_x + K_conv_y + K_art

    # Load vector
    F = jnp.zeros(n_nodes)

    # Volumetric heat source
    if 'heat_source' in bc_config:
        Q_vol = bc_config['heat_source']
        f_ref = Me_ref @ jnp.ones(4)  # reference load vector
        for e in range(n_elem):
            F = F.at[elements[e]].add(Q_vol * f_ref)

    # Heat flux on boundary (Neumann)
    if 'heated_nodes' in bc_config and 'heat_flux' in bc_config:
        heated = jnp.array(bc_config['heated_nodes'])
        q_flux = bc_config['heat_flux']
        n_h = len(heated)
        if n_h > 1:
            # Compute edge lengths
            node_coords = nodes[heated]
            # Sort by x-coordinate for bottom edge
            sorted_idx = jnp.argsort(node_coords[:, 0])
            sorted_nodes = heated[sorted_idx]
            sorted_coords = nodes[sorted_nodes]
            # Tributary lengths
            for i in range(n_h):
                if i == 0:
                    dx = jnp.linalg.norm(sorted_coords[1] - sorted_coords[0]) / 2.0
                elif i == n_h - 1:
                    dx = jnp.linalg.norm(sorted_coords[-1] - sorted_coords[-2]) / 2.0
                else:
                    dx = (jnp.linalg.norm(sorted_coords[i+1] - sorted_coords[i]) +
                          jnp.linalg.norm(sorted_coords[i] - sorted_coords[i-1])) / 2.0
                F = F.at[sorted_nodes[i]].add(q_flux * dx)
        else:
            F = F.at[heated[0]].add(q_flux)

    # Dirichlet BC: inlet temperature
    bc_dofs = jnp.array([], dtype=jnp.int32)
    bc_vals = jnp.array([])

    if 'inlet_nodes' in bc_config:
        inlet = jnp.array(bc_config['inlet_nodes'], dtype=jnp.int32)
        T_in = bc_config['inlet_temp']
        bc_dofs = jnp.concatenate([bc_dofs, inlet])
        bc_vals = jnp.concatenate([bc_vals, T_in * jnp.ones(len(inlet))])

    K_mod, F_mod = fem.apply_dirichlet_penalty(K, F, bc_dofs.astype(jnp.int32), bc_vals)
    temperature = jnp.linalg.solve(K_mod, F_mod)

    return temperature
