"""Validate the Stokes flow assumption in diffHeatTO.

Computes inertial-to-viscous force ratios from converged 2-physics solutions
to confirm that neglecting inertial terms (Stokes assumption) is justified.
"""
import sys
sys.path.insert(0, 'D:/JM/ResearchManager/diffHeatTO')

import jax
jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp
import numpy as np
import json
from pathlib import Path

from src.solvers.heat_sink_solver import setup_heat_sink_problem, forward_solve


def validate_stokes():
    # Mesh configurations and corresponding density files
    cases = [
        (40, 20, 'results/rho_2physics_40x20.npy'),
        (80, 40, 'results/rho_2physics_80x40.npy'),
        (200, 100, 'results/rho_ws_200x100_2p.npy'),
    ]

    phys_params = {
        'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'rho_f': 1000.0, 'cp': 4182.0,
        'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6,
        'T_ref': 300.0, 'E_min': 1e-3,
        'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
    }

    mu = phys_params['mu']
    rho_f = phys_params['rho_f']
    lx, ly = 1.0, 1.0

    all_results = []

    for nelx, nely, rho_file in cases:
        rho_path = Path('D:/JM/ResearchManager/diffHeatTO') / rho_file
        if not rho_path.exists():
            print(f"WARNING: {rho_file} not found, skipping {nelx}x{nely}")
            continue

        print(f"\n{'='*60}")
        print(f"Processing mesh {nelx}x{nely} ...")
        print(f"  Density file: {rho_file}")

        rho = jnp.array(np.load(str(rho_path)))
        print(f"  rho shape: {rho.shape}, min={float(jnp.min(rho)):.4f}, max={float(jnp.max(rho)):.4f}")

        # Setup and solve
        prob = setup_heat_sink_problem(nelx, nely, lx, ly)
        metrics = forward_solve(rho, prob, phys_params)

        u = np.array(metrics['velocity_u'])
        v = np.array(metrics['velocity_v'])
        elements = np.array(prob['elements'])
        n_elem = nelx * nely
        hx = lx / nelx
        hy = ly / nely
        elem_area = hx * hy

        # Shape function derivatives at element center (xi=0, eta=0)
        dNdx = (2.0 / hx) * np.array([-0.25, 0.25, 0.25, -0.25])
        dNdy = (2.0 / hy) * np.array([-0.25, -0.25, 0.25, 0.25])

        # Element-center velocities and gradients
        u_e = u[elements]  # (n_elem, 4)
        v_e = v[elements]  # (n_elem, 4)
        u_avg = np.mean(u_e, axis=1)
        v_avg = np.mean(v_e, axis=1)

        du_dx = u_e @ dNdx
        du_dy = u_e @ dNdy
        dv_dx = v_e @ dNdx
        dv_dy = v_e @ dNdy

        # Inertial term: rho_f * (u . grad) u
        inertia_x = rho_f * (u_avg * du_dx + v_avg * du_dy)
        inertia_y = rho_f * (u_avg * dv_dx + v_avg * dv_dy)
        inertia_mag = np.sqrt(inertia_x**2 + inertia_y**2)

        # Viscous term: mu * Ke_ref @ u_nodal (weak-form based)
        Ke_ref = np.array(prob['Ke_ref'])

        visc_x_elem = mu * np.einsum('ij,nj->ni', Ke_ref, np.array(u_e))
        visc_y_elem = mu * np.einsum('ij,nj->ni', Ke_ref, np.array(v_e))

        # Average magnitude per element (force / (area/4) gives force density)
        visc_x_avg = np.mean(np.abs(visc_x_elem), axis=1) / (elem_area / 4)
        visc_y_avg = np.mean(np.abs(visc_y_elem), axis=1) / (elem_area / 4)
        viscous_mag = np.sqrt(visc_x_avg**2 + visc_y_avg**2)

        # Fluid elements only (rho < 0.5)
        rho_np = np.array(rho)
        fluid_mask = rho_np < 0.5

        ratio = inertia_mag / (viscous_mag + 1e-30)

        # Fluid-only statistics
        if np.sum(fluid_mask) == 0:
            print("  WARNING: No fluid elements found!")
            continue

        ratio_fluid = ratio[fluid_mask]
        inertia_fluid = inertia_mag[fluid_mask]
        viscous_fluid = viscous_mag[fluid_mask]

        max_ratio = float(np.max(ratio_fluid))
        mean_ratio = float(np.mean(ratio_fluid))
        p95_ratio = float(np.percentile(ratio_fluid, 95))
        pct_gt_5 = float(np.mean(ratio_fluid > 0.05) * 100)
        pct_gt_10 = float(np.mean(ratio_fluid > 0.10) * 100)

        # Channel-scale Reynolds number
        speed = np.sqrt(u_avg**2 + v_avg**2)
        u_max_fluid = float(np.max(speed[fluid_mask]))
        n_fluid = int(np.sum(fluid_mask))
        channel_area = n_fluid * elem_area
        channel_width = channel_area / lx  # approximate average channel width
        Re_channel = rho_f * u_max_fluid * channel_width / mu

        result = {
            'mesh': f'{nelx}x{nely}',
            'n_elem': n_elem,
            'n_fluid': n_fluid,
            'max_ratio': max_ratio,
            'mean_ratio': mean_ratio,
            'p95_ratio': p95_ratio,
            'pct_gt_5pct': pct_gt_5,
            'pct_gt_10pct': pct_gt_10,
            'Re_channel': float(Re_channel),
            'u_max_fluid': u_max_fluid,
            'channel_width': float(channel_width),
            'max_inertia': float(np.max(inertia_fluid)),
            'max_viscous': float(np.max(viscous_fluid)),
            'mean_inertia': float(np.mean(inertia_fluid)),
            'mean_viscous': float(np.mean(viscous_fluid)),
        }
        all_results.append(result)

        print(f"  Fluid elements: {n_fluid}/{n_elem}")
        print(f"  Max inertial:   {result['max_inertia']:.6e}")
        print(f"  Max viscous:    {result['max_viscous']:.6e}")
        print(f"  Mean inertial:  {result['mean_inertia']:.6e}")
        print(f"  Mean viscous:   {result['mean_viscous']:.6e}")

    # Print summary table
    print(f"\n{'='*100}")
    print("STOKES VALIDATION SUMMARY")
    print(f"{'='*100}")
    header = f"{'Mesh':<10}| {'N_elem':>7} | {'Max Ratio':>10} | {'Mean Ratio':>11} | {'P95 Ratio':>10} | {'>5%':>6} | {'>10%':>6} | {'Re_channel':>11}"
    print(header)
    print('-' * len(header))
    for r in all_results:
        print(f"{r['mesh']:<10}| {r['n_elem']:>7} | {r['max_ratio']:>10.6f} | {r['mean_ratio']:>11.6f} | {r['p95_ratio']:>10.6f} | {r['pct_gt_5pct']:>5.1f}% | {r['pct_gt_10pct']:>5.1f}% | {r['Re_channel']:>11.4f}")

    print(f"\n{'='*60}")
    print("INTERPRETATION:")
    if all_results:
        overall_max = max(r['max_ratio'] for r in all_results)
        overall_mean = np.mean([r['mean_ratio'] for r in all_results])
        print(f"  Overall max inertia/viscous ratio: {overall_max:.6f}")
        print(f"  Overall mean ratio:                {overall_mean:.6f}")
        if overall_max < 0.01:
            print("  -> Stokes assumption is STRONGLY justified (max ratio < 1%)")
        elif overall_max < 0.05:
            print("  -> Stokes assumption is well justified (max ratio < 5%)")
        elif overall_max < 0.10:
            print("  -> Stokes assumption is reasonably justified (max ratio < 10%)")
        else:
            print("  -> Stokes assumption may need scrutiny (max ratio >= 10%)")

    # Save results
    out_path = Path('D:/JM/ResearchManager/diffHeatTO/results/stokes_validation.json')
    with open(str(out_path), 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    validate_stokes()
