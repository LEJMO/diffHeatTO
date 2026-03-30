"""Quick test: 3p with strong structural weight at high heat flux."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

from src.solvers.heat_sink_solver import setup_heat_sink_problem, forward_solve
from src.optimization.mma_optimizer import run_mma_optimization
from src.optimization.filters import density_filter, heaviside_projection
import time

nelx, nely = 30, 15
n_iter = 150
volfrac = 0.4
q_heat = 20000.0
sigma_yield = 276e6

he = 2.0 / nelx
filter_radius_elem = 0.1 / he

prob = setup_heat_sink_problem(nelx, nely, lx=2.0, ly=1.0)
phys = {
    'mu': 1.0, 'alpha_max': 2.5e4, 'q_brink': 0.1,
    'k_fluid': 0.6, 'k_solid': 200.0, 'p_simp': 3.0,
    'rho_f': 1000.0, 'cp': 4182.0,
    'E0': 200e9, 'nu': 0.3, 'alpha_th': 12e-6, 'T_ref': 300.0, 'E_min': 1e-3,
    'u_in': 1.0, 'T_in': 300.0, 'q_heat': q_heat,
    'w_pressure': 0.01, 'w_compliance': 0, 'w_stress': 0,
    'q_stress': 0.5, 'p_stress_norm': 8.0,
}

rho_init = volfrac * jnp.ones(nelx * nely)
rho_phys_init = heaviside_projection(
    density_filter(rho_init, nelx, nely, filter_radius_elem), 1.0)
m0 = forward_solve(rho_phys_init, prob, phys)
R_th_0 = float(m0['thermal_resistance'])
dp_0 = max(float(m0['pressure_drop']), 1.0)
C_0 = float(m0['compliance'])
pn_0 = float(m0['pnorm_von_mises'])

print(f"Normalization: R_th_0={R_th_0:.1f}, C_0={C_0:.1f}, pn_0={pn_0:.1e}")

def vol_upper(rho_phys):
    return jnp.mean(rho_phys) / volfrac - 1.0

def vol_lower(rho_phys):
    return 0.95 - jnp.mean(rho_phys) / volfrac

constraints = [(vol_upper, 'vu'), (vol_lower, 'vl')]

# Test multiple structural weights
for w_struct in [0.30, 0.50, 1.00]:
    w_c = w_struct / 2
    w_s = w_struct / 2

    def make_obj(wc, ws):
        def obj(rho_phys):
            metrics = forward_solve(rho_phys, prob, phys)
            return (metrics['thermal_resistance'] / R_th_0
                    + 0.01 * metrics['pressure_drop'] / dp_0
                    + wc * metrics['compliance'] / C_0
                    + ws * metrics['pnorm_von_mises'] / pn_0)
        return obj

    obj_fn = make_obj(w_c, w_s)

    def cb(it, rho_phys, obj_val, record):
        if it % 50 == 0 or it == n_iter - 1:
            vf = record['volume_fraction']
            print(f"  iter {it:3d}: obj={obj_val:.4f}, vf={vf:.4f}")

    print(f"\n{'='*60}")
    print(f"w_struct={w_struct:.2f} (w_c={w_c:.2f}, w_s={w_s:.2f})")
    print(f"{'='*60}")

    t0 = time.time()
    rho_opt, hist = run_mma_optimization(
        obj_fn, constraints, rho_init,
        nelx, nely, n_iter=n_iter, filter_radius=filter_radius_elem, move=0.2,
        beta_init=1.0, beta_max=32.0, beta_interval=25, callback=cb)
    elapsed = time.time() - t0

    m = forward_solve(rho_opt, prob, phys)
    vm = float(m['max_von_mises'])
    rth = float(m['thermal_resistance'])
    vf = float(jnp.mean(rho_opt))
    safe = "SAFE" if vm <= sigma_yield else "UNSAFE"

    print(f"\nResult: R_th={rth:.1f}, max_vm={vm/1e6:.1f} MPa, vf={vf:.4f}")
    print(f"  Safety: {safe} (yield={sigma_yield/1e6:.0f} MPa)")
    print(f"  Time: {elapsed:.0f}s")
