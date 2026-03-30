"""Coupled multi-physics forward solver.

Chains: Fluid → Thermal → Structural
All operations are JAX-differentiable for adjoint-free gradient computation.
"""
import jax
import jax.numpy as jnp
from . import fluid, thermal, structural


def forward_2physics(rho, nodes, elements, fluid_bc, thermal_bc,
                     mu=1.0, alpha_max=2.5e4, q_brink=0.1,
                     k_fluid=0.6, k_solid=200.0, p_simp=3.0,
                     rho_f=1000.0, cp=4182.0):
    """2-physics forward solve: Fluid → Thermal (baseline).

    Returns:
        velocity, pressure, temperature, metrics dict
    """
    vel, pres = fluid.solve_stokes(
        nodes, elements, rho, fluid_bc, mu, alpha_max, q_brink
    )
    temp = thermal.solve_thermal(
        nodes, elements, rho, vel, thermal_bc,
        k_fluid, k_solid, p_simp, rho_f, cp
    )

    # Metrics
    T_max = jnp.max(temp)
    T_in = thermal_bc['inlet_temp']
    thermal_resistance = (T_max - T_in)

    inlet_nodes = fluid_bc['inlet_nodes']
    outlet_nodes = fluid_bc['outlet_nodes']
    pressure_drop = jnp.mean(pres[inlet_nodes]) - jnp.mean(pres[outlet_nodes])

    metrics = {
        'thermal_resistance': thermal_resistance,
        'pressure_drop': pressure_drop,
        'T_max': T_max,
        'T_mean': jnp.mean(temp),
    }
    return vel, pres, temp, metrics


def forward_3physics(rho, nodes, elements, fluid_bc, thermal_bc, struct_bc,
                     mu=1.0, alpha_max=2.5e4, q_brink=0.1,
                     k_fluid=0.6, k_solid=200.0, p_simp=3.0,
                     rho_f=1000.0, cp=4182.0,
                     E0=200e9, nu=0.3, alpha_th=12e-6, T_ref=300.0,
                     E_min=1e-3):
    """3-physics forward solve: Fluid → Thermal → Structural.

    The key coupling: T(x) from thermal solver → σ_thermal = αEΔT in structural.

    Returns:
        velocity, pressure, temperature, displacement, stresses, metrics dict
    """
    # Step 1: Fluid
    vel, pres = fluid.solve_stokes(
        nodes, elements, rho, fluid_bc, mu, alpha_max, q_brink
    )

    # Step 2: Thermal (uses velocity for convection)
    temp = thermal.solve_thermal(
        nodes, elements, rho, vel, thermal_bc,
        k_fluid, k_solid, p_simp, rho_f, cp
    )

    # Step 3: Structural (uses temperature for thermal stress)
    disp, stress, compliance, max_vm = structural.solve_structural(
        nodes, elements, rho, temp, struct_bc,
        E0, nu, alpha_th, T_ref, p_simp, E_min
    )

    # Metrics
    T_max = jnp.max(temp)
    T_in = thermal_bc['inlet_temp']
    thermal_resistance = (T_max - T_in)

    inlet_nodes = fluid_bc['inlet_nodes']
    outlet_nodes = fluid_bc['outlet_nodes']
    pressure_drop = jnp.mean(pres[inlet_nodes]) - jnp.mean(pres[outlet_nodes])

    metrics = {
        'thermal_resistance': thermal_resistance,
        'pressure_drop': pressure_drop,
        'T_max': T_max,
        'T_mean': jnp.mean(temp),
        'compliance': compliance,
        'max_von_mises': max_vm,
    }
    return vel, pres, temp, disp, stress, metrics


def _extract_keys(params, valid_keys):
    """Extract only valid keys from params dict."""
    return {k: v for k, v in params.items() if k in valid_keys}


_2PHYS_KEYS = {'mu', 'alpha_max', 'q_brink', 'k_fluid', 'k_solid',
               'p_simp', 'rho_f', 'cp'}
_3PHYS_KEYS = _2PHYS_KEYS | {'E0', 'nu', 'alpha_th', 'T_ref', 'E_min'}


def objective_2physics(rho, nodes, elements, fluid_bc, thermal_bc, params):
    """Objective function for 2-physics TO (thermal-fluidic only).

    Minimize thermal resistance with pressure drop penalty.
    """
    fwd_params = _extract_keys(params, _2PHYS_KEYS)
    _, _, _, metrics = forward_2physics(
        rho, nodes, elements, fluid_bc, thermal_bc, **fwd_params
    )
    w_dp = params.get('w_pressure', 0.01)
    obj = metrics['thermal_resistance'] + w_dp * metrics['pressure_drop']
    return obj


def objective_3physics(rho, nodes, elements, fluid_bc, thermal_bc, struct_bc,
                       params):
    """Objective function for 3-physics TO (thermal-fluidic-structural).

    Minimize thermal resistance with pressure drop + compliance + stress penalties.
    """
    fwd_params = _extract_keys(params, _3PHYS_KEYS)
    _, _, _, _, _, metrics = forward_3physics(
        rho, nodes, elements, fluid_bc, thermal_bc, struct_bc, **fwd_params
    )
    w_dp = params.get('w_pressure', 0.01)
    w_c = params.get('w_compliance', 1e-12)
    w_s = params.get('w_stress', 1e-8)

    obj = (metrics['thermal_resistance']
           + w_dp * metrics['pressure_drop']
           + w_c * metrics['compliance']
           + w_s * metrics['max_von_mises'])
    return obj
