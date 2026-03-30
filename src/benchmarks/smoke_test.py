"""Smoke test: Verify the multi-physics framework compiles and runs.

Tests a tiny 4x2 mesh to ensure all solvers and AD work correctly.
Run from project root: python -m src.benchmarks.smoke_test
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp
import time

jax.config.update("jax_enable_x64", True)

from src.solvers import fem
from src.solvers.fluid import solve_stokes
from src.solvers.thermal import solve_thermal
from src.solvers.structural import solve_structural
from src.solvers.coupled import objective_2physics, objective_3physics


def setup_problem(nelx=4, nely=2, lx=2.0, ly=1.0):
    """Set up a small test problem with all BCs."""
    nodes, elements = fem.create_mesh(nelx, nely, lx, ly)
    n_nodes = nodes.shape[0]
    ny = nely + 1

    inlet = jnp.arange(ny)  # left edge
    outlet = jnp.arange(nelx * ny, (nelx + 1) * ny)  # right edge
    bottom = jnp.where(nodes[:, 1] < 1e-10)[0]
    top = jnp.where(nodes[:, 1] > ly - 1e-10)[0]
    left = jnp.where(nodes[:, 0] < 1e-10)[0]

    wall_all = jnp.concatenate([bottom, top])
    wall_mask = ~jnp.isin(wall_all, jnp.concatenate([inlet, outlet]))
    walls = wall_all[wall_mask]

    fluid_bc = {
        'inlet_nodes': inlet, 'outlet_nodes': outlet,
        'wall_nodes': walls, 'inlet_velocity': 1.0,
    }
    thermal_bc = {
        'inlet_nodes': inlet, 'inlet_temp': 300.0,
        'heated_nodes': bottom, 'heat_flux': 5000.0,  # W/m²
    }
    struct_bc = {
        'fixed_nodes': left.tolist(),
        'mechanical_loads': [],
    }
    return nodes, elements, fluid_bc, thermal_bc, struct_bc


def main():
    print("=" * 60)
    print("diffHeatTO Framework Smoke Test")
    print("=" * 60)

    nelx, nely = 4, 2
    nodes, elements, fluid_bc, thermal_bc, struct_bc = setup_problem(nelx, nely)
    n_nodes = nodes.shape[0]
    n_elem = nelx * nely

    # 1. Mesh
    print(f"\n[1] Mesh: nodes={nodes.shape}, elements={elements.shape}")
    assert nodes.shape == (15, 2) and elements.shape == (8, 4)
    print("    PASS")

    # 2. Fluid
    rho = jnp.zeros(n_elem)  # all fluid
    t0 = time.time()
    vel, pres = solve_stokes(nodes, elements, rho, fluid_bc)
    t1 = time.time()
    print(f"\n[2] Fluid: max|u|={jnp.max(jnp.abs(vel)):.4f}, P_range=[{jnp.min(pres):.2f},{jnp.max(pres):.2f}], time={t1-t0:.2f}s")
    assert vel.shape == (n_nodes, 2) and jnp.all(jnp.isfinite(vel))
    print("    PASS")

    # 3. Thermal
    rho_mix = 0.3 * jnp.ones(n_elem)
    t0 = time.time()
    temp = solve_thermal(nodes, elements, rho_mix, vel, thermal_bc)
    t1 = time.time()
    print(f"\n[3] Thermal: T_range=[{jnp.min(temp):.1f},{jnp.max(temp):.1f}] K, time={t1-t0:.2f}s")
    assert temp.shape == (n_nodes,) and jnp.all(jnp.isfinite(temp))
    # Temperature should be above inlet (300 K) due to heat flux
    print(f"    T_max - T_in = {jnp.max(temp) - 300.0:.1f} K")
    print("    PASS")

    # 4. Structural
    t0 = time.time()
    disp, stress, compliance, max_vm = solve_structural(
        nodes, elements, rho_mix, temp, struct_bc
    )
    t1 = time.time()
    print(f"\n[4] Structural: max|d|={jnp.max(jnp.abs(disp)):.2e}, C={compliance:.2e}, σ_vm={max_vm:.2e}, time={t1-t0:.2f}s")
    assert disp.shape == (n_nodes, 2) and jnp.all(jnp.isfinite(disp))
    print("    PASS")

    # 5. AD gradient (2-physics)
    params = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'w_pressure': 0.01,
    }
    rho_test = 0.3 * jnp.ones(n_elem)
    t0 = time.time()
    obj_2p = objective_2physics(rho_test, nodes, elements, fluid_bc, thermal_bc, params)
    t1 = time.time()
    print(f"\n[5] 2-physics obj={obj_2p:.4f}, time={t1-t0:.2f}s")

    grad_2p = jax.grad(objective_2physics)(rho_test, nodes, elements, fluid_bc, thermal_bc, params)
    t2 = time.time()
    print(f"    gradient: norm={jnp.linalg.norm(grad_2p):.4f}, finite={jnp.all(jnp.isfinite(grad_2p))}, time={t2-t1:.2f}s")
    assert grad_2p.shape == rho_test.shape and jnp.all(jnp.isfinite(grad_2p))
    print("    PASS")

    # 6. AD gradient (3-physics)
    params_3p = {**params,
                 'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
                 'w_compliance': 1e-15, 'w_stress': 1e-12}
    t0 = time.time()
    obj_3p = objective_3physics(rho_test, nodes, elements, fluid_bc, thermal_bc, struct_bc, params_3p)
    t1 = time.time()
    print(f"\n[6] 3-physics obj={obj_3p:.4f}, time={t1-t0:.2f}s")

    grad_3p = jax.grad(objective_3physics)(rho_test, nodes, elements, fluid_bc, thermal_bc, struct_bc, params_3p)
    t2 = time.time()
    print(f"    gradient: norm={jnp.linalg.norm(grad_3p):.4f}, finite={jnp.all(jnp.isfinite(grad_3p))}, time={t2-t1:.2f}s")
    assert grad_3p.shape == rho_test.shape and jnp.all(jnp.isfinite(grad_3p))
    print("    PASS")

    print("\n" + "=" * 60)
    print("ALL 6 TESTS PASSED!")
    print("=" * 60)


if __name__ == '__main__':
    main()
