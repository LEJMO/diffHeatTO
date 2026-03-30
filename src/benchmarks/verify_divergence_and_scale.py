"""Divergence verification and scale expansion benchmarks.

1. Divergence verification: measure ||div(u)||/||u|| before/after projection
   on existing 3D designs (proves continuity enforcement works)
2. Large-mesh 3D warm-start: 25x25x12 (7,500 elem) and 30x30x15 (13,500 elem)
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import jax
import jax.numpy as jnp
import numpy as np
jax.config.update('jax_enable_x64', True)

from src.solvers.heat_sink_3d import setup_heat_sink_3d, forward_solve_3physics_3d
from src.solvers import fluid_3d, sparse_solve
from src.benchmarks.run_3d_optimization import run_warmstart_3d


def verify_divergence(nelx, nely, nelz, rho_array):
    """Compare divergence with and without pressure-correction projection."""
    prob = setup_heat_sink_3d(nelx, nely, nelz)
    elements = prob['elements']
    n_nodes = prob['n_nodes']
    n_elem = prob['n_elem']

    rho = jnp.array(rho_array)

    mu = 1e-3
    alpha_max = 2.5e4
    q_brink = 0.1

    # --- WITHOUT projection (Ce_x=None) ---
    vel_no_proj, dp_no = fluid_3d.solve_stokes_3d(
        elements, rho, n_nodes,
        prob['Ke_ref'], prob['Me_ref'],
        prob['fluid_bc'], mu, alpha_max, q_brink,
        Ce_x=None, Ce_y=None, Ce_z=None)
    div_no = float(fluid_3d.compute_divergence_metric(
        vel_no_proj, elements,
        prob['Ce_x'], prob['Ce_y'], prob['Ce_z'], n_nodes))

    # --- WITH projection ---
    vel_proj, dp_proj = fluid_3d.solve_stokes_3d(
        elements, rho, n_nodes,
        prob['Ke_ref'], prob['Me_ref'],
        prob['fluid_bc'], mu, alpha_max, q_brink,
        Ce_x=prob['Ce_x'], Ce_y=prob['Ce_y'], Ce_z=prob['Ce_z'])
    div_proj = float(fluid_3d.compute_divergence_metric(
        vel_proj, elements,
        prob['Ce_x'], prob['Ce_y'], prob['Ce_z'], n_nodes))

    reduction = (1.0 - div_proj / max(div_no, 1e-30)) * 100

    return {
        'mesh': f'{nelx}x{nely}x{nelz}',
        'n_elem': n_elem,
        'div_no_projection': div_no,
        'div_with_projection': div_proj,
        'reduction_pct': reduction,
        'dp_no_projection': float(dp_no),
        'dp_with_projection': float(dp_proj),
    }


def verify_gradient_with_projection(nelx, nely, nelz):
    """Verify AD gradient accuracy with pressure-correction enabled."""
    prob = setup_heat_sink_3d(nelx, nely, nelz)
    n_elem = prob['n_elem']

    phys_params = {
        'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
        'T_in': 300.0, 'q_heat': 5000.0,
        'E0': 200e9, 'E_min': 1e-3, 'nu': 0.3,
        'alpha_th': 12e-6, 'T_ref': 300.0,
        'mu': 1e-3, 'alpha_max': 2.5e4, 'q_brink': 0.1,
        'rho_f': 1000.0, 'cp': 4182.0,
    }

    rho = 0.4 * jnp.ones(n_elem)

    # T_mean objective (smooth)
    def obj_tmean(rho):
        m = forward_solve_3physics_3d(rho, prob, phys_params)
        return m['T_mean']

    grad_ad = jax.grad(obj_tmean)(rho)

    # Finite difference
    eps = 1e-5
    grad_fd = np.zeros(n_elem)
    rho_np = np.array(rho)
    # Sample 20 random elements
    np.random.seed(42)
    test_elems = np.random.choice(n_elem, min(20, n_elem), replace=False)
    for i in test_elems:
        rho_p = rho_np.copy(); rho_p[i] += eps
        rho_m = rho_np.copy(); rho_m[i] -= eps
        grad_fd[i] = (float(obj_tmean(jnp.array(rho_p)))
                       - float(obj_tmean(jnp.array(rho_m)))) / (2 * eps)

    g_ad = np.array(grad_ad)[test_elems]
    g_fd = grad_fd[test_elems]
    cos_sim = float(np.dot(g_ad, g_fd) / (np.linalg.norm(g_ad) * np.linalg.norm(g_fd) + 1e-30))

    return {
        'mesh': f'{nelx}x{nely}x{nelz}',
        'n_test_elements': len(test_elems),
        'cos_similarity': cos_sim,
        'max_rel_error': float(np.max(np.abs(g_ad - g_fd) / (np.abs(g_fd) + 1e-10))),
    }


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)

    all_results = {}

    # ===== PART 1: Divergence Verification =====
    print("=" * 70)
    print("PART 1: Divergence Verification (before vs after projection)")
    print("=" * 70)

    div_results = []

    # Test on existing 3D designs
    meshes_existing = [
        (10, 10, 5, 'rho_3d_2physics_10x10x5.npy'),
        (10, 10, 5, 'rho_3d_3physics_ws_10x10x5.npy'),
        (15, 15, 8, 'rho_3d_2physics_15x15x8.npy'),
        (15, 15, 8, 'rho_3d_3physics_ws_15x15x8.npy'),
        (20, 20, 10, 'rho_3d_2physics_20x20x10.npy'),
        (20, 20, 10, 'rho_3d_3physics_ws_20x20x10.npy'),
    ]

    # Also test on uniform density
    for nelx, nely, nelz in [(10, 10, 5), (15, 15, 8), (20, 20, 10)]:
        n_elem = nelx * nely * nelz
        rho_uniform = 0.4 * np.ones(n_elem)
        print(f"\n  Uniform rho=0.4, {nelx}x{nely}x{nelz}...")
        r = verify_divergence(nelx, nely, nelz, rho_uniform)
        r['design'] = 'uniform_0.4'
        div_results.append(r)
        print(f"    div (no proj): {r['div_no_projection']:.6f}")
        print(f"    div (w/ proj): {r['div_with_projection']:.6f}")
        print(f"    reduction:     {r['reduction_pct']:.1f}%")

    for nelx, nely, nelz, fname in meshes_existing:
        fpath = os.path.join('results', fname)
        if not os.path.exists(fpath):
            print(f"\n  [SKIP] {fname} not found")
            continue
        rho = np.load(fpath)
        print(f"\n  {fname}...")
        r = verify_divergence(nelx, nely, nelz, rho)
        r['design'] = fname
        div_results.append(r)
        print(f"    div (no proj): {r['div_no_projection']:.6f}")
        print(f"    div (w/ proj): {r['div_with_projection']:.6f}")
        print(f"    reduction:     {r['reduction_pct']:.1f}%")

    all_results['divergence_verification'] = div_results

    # ===== PART 2: Gradient Verification with Projection =====
    print("\n" + "=" * 70)
    print("PART 2: Gradient Verification (AD vs FD) with projection enabled")
    print("=" * 70)

    grad_result = verify_gradient_with_projection(10, 10, 5)
    print(f"\n  Mesh: {grad_result['mesh']}")
    print(f"  cos_similarity: {grad_result['cos_similarity']:.6f}")
    print(f"  max_rel_error:  {grad_result['max_rel_error']:.2e}")
    all_results['gradient_verification_with_projection'] = grad_result

    # ===== PART 3: Large-Mesh 3D Warm-Start =====
    print("\n" + "=" * 70)
    print("PART 3: Large-Mesh 3D Warm-Start Benchmarks")
    print("=" * 70)

    large_meshes = [
        (25, 25, 12, 80, 40),   # 7,500 elements
        (30, 30, 15, 80, 40),   # 13,500 elements
    ]

    for nelx, nely, nelz, n2p, n3p in large_meshes:
        n_elem = nelx * nely * nelz
        print(f"\n  Warm-start: {nelx}x{nely}x{nelz} = {n_elem:,} elements")
        print(f"  Phase 1: 2-physics ({n2p} iters), Phase 2: 3-physics ({n3p} iters)")

        t0 = time.time()
        r2p, rho_2p, r3p, rho_3p = run_warmstart_3d(
            nelx, nely, nelz, n_iter_2p=n2p, n_iter_3p=n3p)
        elapsed = time.time() - t0

        mesh_key = f'{nelx}x{nely}x{nelz}'
        all_results[f'3d_2physics_{mesh_key}'] = {
            k: v for k, v in r2p.items() if k != 'history'}
        all_results[f'3d_3physics_ws_{mesh_key}'] = {
            k: v for k, v in r3p.items() if k != 'history'}

        np.save(f'results/rho_3d_2physics_{mesh_key}.npy', rho_2p)
        np.save(f'results/rho_3d_3physics_ws_{mesh_key}.npy', rho_3p)

        # Delta comparison
        for key in ['thermal_resistance', 'compliance', 'max_von_mises', 'pressure_drop']:
            v2, v3 = r2p[key], r3p[key]
            delta = (v3 - v2) / max(abs(v2), 1e-10) * 100
            print(f"    {key}: {v2:.4e} -> {v3:.4e} ({delta:+.1f}%)")
        print(f"    Total time: {elapsed:.0f}s ({elapsed/60:.1f} min)")

        # Divergence on final designs
        print(f"    Divergence verification on optimized designs:")
        for name, rho_arr in [('2physics', rho_2p), ('3physics_ws', rho_3p)]:
            dv = verify_divergence(nelx, nely, nelz, rho_arr)
            print(f"      {name}: div={dv['div_with_projection']:.6f} "
                  f"(w/o proj: {dv['div_no_projection']:.6f}, "
                  f"reduction: {dv['reduction_pct']:.1f}%)")

    # ===== Save Results =====
    with open('results/divergence_and_scale_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    print("\n" + "=" * 70)
    print("ALL DONE. Results saved to results/divergence_and_scale_results.json")
    print("=" * 70)
