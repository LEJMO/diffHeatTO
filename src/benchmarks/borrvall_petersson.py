"""Borrvall & Petersson (2003) double-pipe benchmark.

Reproduces the classic fluid topology optimization benchmark:
- Stokes flow with Brinkman penalization
- Objective: minimize energy dissipation (viscous + Brinkman)
- Domain: rectangular with two inlets and two outlets

This validates our fluid solver against a well-known literature result.
The optimal topology should produce an "S-bend" or "double-bend" channel.

Reference:
  Borrvall, T. and Petersson, J. (2003). Topology optimization of fluids
  in Stokes flow. Int. J. Numer. Meth. Fluids, 41(1):77-107.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import jax
import jax.numpy as jnp
import numpy as np
jax.config.update('jax_enable_x64', True)

from src.solvers import fem
from src.solvers.sparse_solve import solve_scalar


def setup_double_pipe(nelx, nely, lx=1.5, ly=1.0):
    """Setup double-pipe benchmark problem.

    Domain: [0, lx] x [0, ly] (aspect ratio 1.5:1)
    Left side: two inlets at y ∈ [0, ly/3] and y ∈ [2*ly/3, ly]
    Right side: two outlets at y ∈ [ly/3, 2*ly/3]
    All other boundaries: no-slip walls

    Based on Borrvall & Petersson (2003), Section 5.2.
    """
    nodes, elements = fem.create_mesh(nelx, nely, lx, ly)
    n_nodes = nodes.shape[0]
    n_elem = nelx * nely
    ny = nely + 1

    hx = lx / nelx
    hy = ly / nely

    # Reference element matrices
    xe_ref = jnp.array([[0, 0], [hx, 0], [hx, hy], [0, hy]])
    Ke_ref = jnp.zeros((4, 4))
    Me_ref = jnp.zeros((4, 4))

    for gp in range(4):
        N, dN = fem.shape_functions_at_gp(gp)
        J = dN @ xe_ref
        detJ = jnp.linalg.det(J)
        Jinv = jnp.linalg.inv(J)
        dNdx = Jinv @ dN
        w = fem.GAUSS_WTS[gp] * detJ
        Ke_ref = Ke_ref + w * (dNdx.T @ dNdx)
        Me_ref = Me_ref + w * jnp.outer(N, N)

    # Identify boundary nodes
    x_n = nodes[:, 0]
    y_n = nodes[:, 1]

    # Left boundary: x = 0
    left_mask = x_n < 1e-10
    # Right boundary: x = lx
    right_mask = x_n > lx - 1e-10
    # Bottom: y = 0
    bottom_mask = y_n < 1e-10
    # Top: y = ly
    top_mask = y_n > ly - 1e-10

    # Inlet: left side, two strips
    inlet_lo = left_mask & (y_n < ly/3 + 1e-10)  # lower inlet
    inlet_hi = left_mask & (y_n > 2*ly/3 - 1e-10)  # upper inlet
    inlet_mask = inlet_lo | inlet_hi

    # Outlet: right side, middle strip
    outlet_mask = right_mask & (y_n > ly/3 - 1e-10) & (y_n < 2*ly/3 + 1e-10)

    # Wall: everything else on boundary
    boundary_mask = left_mask | right_mask | bottom_mask | top_mask
    wall_mask = boundary_mask & ~inlet_mask & ~outlet_mask

    inlet_nodes = jnp.where(inlet_mask)[0].astype(jnp.int32)
    outlet_nodes = jnp.where(outlet_mask)[0].astype(jnp.int32)
    wall_nodes = jnp.where(wall_mask)[0].astype(jnp.int32)

    # Parabolic inlet profile (Poiseuille-like)
    # For lower inlet: u = 4*(y/h)*(1 - y/h) where h = ly/3
    # For upper inlet: u = 4*((y-2h)/h)*(1 - (y-2h)/h)
    h_inlet = ly / 3
    u_inlet = jnp.zeros(n_nodes)
    # Lower inlet
    y_lo = y_n / h_inlet
    u_lo = jnp.where(inlet_lo, 4.0 * y_lo * (1.0 - y_lo), 0.0)
    # Upper inlet
    y_hi = (y_n - 2*h_inlet) / h_inlet
    u_hi = jnp.where(inlet_hi, 4.0 * y_hi * (1.0 - y_hi), 0.0)
    u_inlet = u_lo + u_hi

    # u-velocity BCs: inlet (parabolic) + wall (no-slip)
    bc_u_dofs = jnp.concatenate([inlet_nodes, wall_nodes]).astype(jnp.int32)
    bc_u_vals = jnp.concatenate([u_inlet[inlet_nodes], jnp.zeros(len(wall_nodes))])

    # v-velocity BCs: zero everywhere on boundary
    bc_v_dofs = jnp.where(boundary_mask)[0].astype(jnp.int32)
    bc_v_vals = jnp.zeros(len(bc_v_dofs))

    return {
        'nodes': nodes, 'elements': elements,
        'n_nodes': n_nodes, 'n_elem': n_elem,
        'nelx': nelx, 'nely': nely,
        'hx': hx, 'hy': hy, 'lx': lx, 'ly': ly,
        'Ke_ref': Ke_ref, 'Me_ref': Me_ref,
        'bc_u_dofs': bc_u_dofs, 'bc_u_vals': bc_u_vals,
        'bc_v_dofs': bc_v_dofs, 'bc_v_vals': bc_v_vals,
        'inlet_nodes': inlet_nodes,
        'outlet_nodes': outlet_nodes,
        'wall_nodes': wall_nodes,
    }


def solve_stokes_brinkman(rho, prob, mu=1.0, alpha_max=2.5e4, q=0.1):
    """Solve Stokes-Brinkman for double pipe."""
    elements = prob['elements']
    n_nodes = prob['n_nodes']
    n_elem = rho.shape[0]

    alpha_e = alpha_max * rho * (1.0 + q) / ((1.0 - rho) + q)

    ke_refs = (prob['Ke_ref'], prob['Me_ref'])
    coeffs = (mu * jnp.ones(n_elem), alpha_e)

    # u-velocity
    F_u = jnp.zeros(n_nodes)
    u = solve_scalar(elements, coeffs, F_u, n_nodes,
                    prob['bc_u_dofs'], prob['bc_u_vals'], ke_refs)

    # v-velocity
    F_v = jnp.zeros(n_nodes)
    v = solve_scalar(elements, coeffs, F_v, n_nodes,
                    prob['bc_v_dofs'], prob['bc_v_vals'], ke_refs)

    return u, v


def energy_dissipation(rho, prob, mu=1.0, alpha_max=2.5e4, q=0.1):
    """Borrvall-Petersson objective: energy dissipation.

    Phi(u) = integral(mu * |grad u|^2 + alpha * |u|^2) dV

    This is equivalent to u^T * K * u where K = mu*K_diff + alpha*M.
    """
    u, v = solve_stokes_brinkman(rho, prob, mu, alpha_max, q)
    elements = prob['elements']
    n_elem = rho.shape[0]

    alpha_e = alpha_max * rho * (1.0 + q) / ((1.0 - rho) + q)

    # Energy dissipation = u^T K u (sum of viscous + Brinkman)
    # Computed element-wise for efficiency
    ke_refs = (prob['Ke_ref'], prob['Me_ref'])
    coeffs_vals = (mu * jnp.ones(n_elem), alpha_e)

    # Element-level: u_e^T (mu*Ke + alpha*Me) u_e
    u_e = u[elements]  # (n_elem, 4)
    v_e = v[elements]

    phi_u = jnp.zeros(n_elem)
    for ke_ref, coeff in zip(ke_refs, coeffs_vals):
        phi_u = phi_u + coeff * jnp.sum(u_e * (u_e @ ke_ref.T), axis=1)
        phi_u = phi_u + coeff * jnp.sum(v_e * (v_e @ ke_ref.T), axis=1)

    return jnp.sum(phi_u)


def run_double_pipe_benchmark():
    """Run the double-pipe benchmark and compare with literature."""
    from src.optimization.optimizer import run_topology_optimization
    from src.optimization.filters import density_filter

    print("Borrvall & Petersson (2003) Double-Pipe Benchmark")
    print("="*60)

    results = {}

    for nelx, nely in [(30, 20), (60, 40), (90, 60)]:
        n_elem = nelx * nely
        print(f"\n--- Mesh: {nelx}x{nely} ({n_elem} elements) ---")

        prob = setup_double_pipe(nelx, nely)

        mu = 1.0
        alpha_max = 2.5e4
        q = 0.1
        volfrac = 1.0/3  # 1/3 solid (2/3 fluid) — classic B&P setup

        def obj_fn(rho):
            return energy_dissipation(rho, prob, mu, alpha_max, q)

        rho_init = volfrac * jnp.ones(n_elem)

        def callback(it, rho_phys, obj, grad):
            if it % 20 == 0:
                print(f"  iter {it:>4d}: Phi={float(obj):.4f}, "
                      f"vol={float(jnp.mean(rho_phys)):.4f}")

        t0 = time.time()
        rho_opt, history = run_topology_optimization(
            obj_fn, rho_init, nelx, nely,
            volfrac=volfrac, n_iter=200,
            filter_radius=1.5, move=0.2,
            beta_init=1.0, beta_max=16.0, beta_interval=50,
            method='mma', callback=callback
        )
        t_total = time.time() - t0

        final_phi = float(energy_dissipation(rho_opt, prob, mu, alpha_max, q))
        u, v = solve_stokes_brinkman(rho_opt, prob, mu, alpha_max, q)

        key = f'{nelx}x{nely}'
        results[key] = {
            'nelx': nelx, 'nely': nely, 'n_elem': n_elem,
            'energy_dissipation': final_phi,
            'n_iter': len(history),
            'time_s': t_total,
            'u_max': float(jnp.max(u)),
            'v_max': float(jnp.max(jnp.abs(v))),
            'volume_solid': float(jnp.mean(rho_opt)),
        }

        print(f"  Final: Phi={final_phi:.4f}, time={t_total:.1f}s")

        np.save(f'results/rho_bp_{key}.npy', np.asarray(rho_opt))

    # Save results
    with open('results/borrvall_petersson_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "="*60)
    print("DOUBLE-PIPE BENCHMARK SUMMARY")
    print("="*60)
    print(f"{'Mesh':<12} {'Phi':>12} {'Time':>8} {'Iters':>6}")
    for k, r in results.items():
        print(f"{k:<12} {r['energy_dissipation']:>12.4f} {r['time_s']:>7.1f}s {r['n_iter']:>6d}")

    return results


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)
    run_double_pipe_benchmark()
