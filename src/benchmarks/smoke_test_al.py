"""Quick smoke test for augmented Lagrangian optimizer."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_solver import setup_heat_sink_problem, forward_solve
from src.optimization.al_optimizer import run_al_stress_optimization
from src.optimization.filters import density_filter, heaviside_projection

print(f"JAX backend: {jax.default_backend()}")

nelx, nely = 10, 5
prob = setup_heat_sink_problem(nelx, nely, lx=2.0, ly=1.0)
phys = {
    'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
    'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
    'rho_f': 1000.0, 'cp': 4182.0,
    'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
    'u_in': 1.0, 'T_in': 300.0, 'q_heat': 5000.0,
    'w_pressure': 0.01, 'w_compliance': 0, 'w_stress': 0,
    'q_stress': 0.5, 'p_stress_norm': 8.0,
}

rho_init = 0.4 * jnp.ones(nelx * nely)
rho_phys_test = heaviside_projection(
    density_filter(rho_init, nelx, nely, 1.5), 1.0)
m = forward_solve(rho_phys_test, prob, phys)
print(f"von_mises shape: {m['von_mises'].shape}")
print(f"max_von_mises: {float(jnp.max(m['von_mises']))/1e6:.1f} MPa")

R_th_0 = float(m['thermal_resistance'])
dp_0 = max(float(m['pressure_drop']), 1.0)

def base_obj_from_metrics(metrics):
    return metrics['thermal_resistance'] / R_th_0 + 0.01 * metrics['pressure_drop'] / dp_0

print("\nRunning AL smoke test (2 outer x 3 inner)...")
rho_opt, hist = run_al_stress_optimization(
    base_objective_from_metrics_fn=base_obj_from_metrics,
    forward_solve_fn=forward_solve,
    rho_init=rho_init,
    nelx=nelx, nely=nely,
    prob=prob, phys_params=phys,
    sigma_lim=276e6,
    volfrac=0.4,
    n_outer=2, n_inner=3,
    filter_radius=1.5,
    move=0.2,
)
print(f"\nAL smoke test PASSED! {len(hist)} outer iterations")
print(f"Final max stress: {hist[-1]['max_stress_MPa']:.1f} MPa")
print(f"Final R_th: {hist[-1]['thermal_resistance']:.1f}")
