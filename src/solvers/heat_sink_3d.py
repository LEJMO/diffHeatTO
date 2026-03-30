"""3D heat sink solver for topology optimization.

Full 3-physics chain: Fluid (Stokes-Brinkman) -> Thermal (convection-diffusion) -> Structural
- Domain: rectangular block (heat sink)
- Fluid inlet (x=0), outlet (x=lx), no-slip walls
- Bottom face (z=0): heat flux from electronics
- Top face (z=lz): fixed temperature (ambient)
- SIMP interpolation for material properties
- Sparse solver + custom_vjp for JAX AD
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import fem3d
from . import sparse_solve
from . import fluid_3d
from . import fem3d_q2q1
from . import stokes_coupled


def setup_heat_sink_3d(nelx, nely, nelz, lx=0.01, ly=0.01, lz=0.005):
    """Setup 3D heat sink problem with fluid BCs.

    Args:
        nelx, nely, nelz: elements in x, y, z
        lx, ly, lz: domain size in meters (default: 10mm x 10mm x 5mm)

    Returns:
        dict with all precomputed arrays
    """
    hx, hy, hz = lx/nelx, ly/nely, lz/nelz
    nodes, elements = fem3d.create_mesh_3d(nelx, nely, nelz, lx, ly, lz)
    n_nodes = nodes.shape[0]
    n_elem = elements.shape[0]

    # Use numpy for BC setup (not traced by JAX)
    x_np = np.asarray(nodes[:, 0])
    y_np = np.asarray(nodes[:, 1])
    z_np = np.asarray(nodes[:, 2])

    # Reference matrices
    Ke_ref, Me_ref, Ce_x, Ce_y, Ce_z = fem3d.compute_ref_matrices_3d(hx, hy, hz)

    # ========= FLUID BCs (pure numpy) =========
    tol = 1e-10
    inlet_nodes = np.where(x_np < tol)[0].astype(np.int32)
    outlet_nodes = np.where(x_np > lx - tol)[0].astype(np.int32)

    is_inlet = x_np < tol
    is_outlet = x_np > lx - tol
    is_wall = ((y_np < tol) | (y_np > ly - tol) |
               (z_np < tol) | (z_np > lz - tol)) & ~is_inlet & ~is_outlet
    wall_nodes = np.where(is_wall)[0].astype(np.int32)

    fluid_bc = {
        'inlet_nodes': jnp.array(inlet_nodes),
        'outlet_nodes': jnp.array(outlet_nodes),
        'wall_nodes': jnp.array(wall_nodes),
        'inlet_velocity': 0.01,  # 10 mm/s
    }

    # ========= THERMAL BCs =========
    # Bottom face heat flux (z=0)
    face_area = hx * hy
    q_per_node = face_area / 4.0

    elem_z_min = np.min(np.asarray(nodes[elements[:, :4], 2]), axis=1)
    bottom_elems = np.where(elem_z_min < tol)[0]

    F_heat_unit = jnp.zeros(n_nodes)
    for e_idx in bottom_elems:
        bottom_face_nodes = elements[e_idx, :4]
        F_heat_unit = F_heat_unit.at[bottom_face_nodes].add(q_per_node)

    # Top face BC (z=lz): fixed temperature
    top_nodes = np.where(z_np > lz - tol)[0].astype(np.int32)

    # Combined thermal BC: top face + inlet (unique, precomputed)
    thermal_bc_all = np.unique(np.concatenate([top_nodes, inlet_nodes]))
    thermal_bc_all = jnp.array(thermal_bc_all, dtype=jnp.int32)
    top_nodes = jnp.array(top_nodes, dtype=jnp.int32)

    # Element centers for visualization
    elem_centers = jnp.mean(nodes[elements], axis=1)

    # ========= STRUCTURAL =========
    Ke_elast, B_center = fem3d.compute_elast_ref_3d(hx, hy, hz, nu=0.3)

    dofs_e = jnp.zeros((n_elem, 24), dtype=jnp.int32)
    for i in range(8):
        dofs_e = dofs_e.at[:, 3*i].set(3 * elements[:, i])
        dofs_e = dofs_e.at[:, 3*i+1].set(3 * elements[:, i] + 1)
        dofs_e = dofs_e.at[:, 3*i+2].set(3 * elements[:, i] + 2)

    # Fix bottom face for structural
    bottom_nodes = jnp.array(np.where(z_np < tol)[0])
    bc_s_dofs = jnp.concatenate([
        3*bottom_nodes, 3*bottom_nodes+1, 3*bottom_nodes+2
    ]).astype(jnp.int32)
    bc_s_vals = jnp.zeros(len(bc_s_dofs))

    return {
        'nodes': nodes, 'elements': elements,
        'n_nodes': n_nodes, 'n_elem': n_elem,
        'nelx': nelx, 'nely': nely, 'nelz': nelz,
        'hx': hx, 'hy': hy, 'hz': hz,
        'lx': lx, 'ly': ly, 'lz': lz,
        'Ke_ref': Ke_ref, 'Me_ref': Me_ref,
        'Ce_x': Ce_x, 'Ce_y': Ce_y, 'Ce_z': Ce_z,
        'Ke_elast': Ke_elast, 'B_center': B_center,
        'dofs_e': dofs_e,
        'F_heat_unit': F_heat_unit,
        'thermal_bc_all': thermal_bc_all,
        'top_nodes': top_nodes,
        'bottom_nodes': bottom_nodes,
        'bc_s_dofs': bc_s_dofs, 'bc_s_vals': bc_s_vals,
        'elem_centers': elem_centers,
        'fluid_bc': fluid_bc,
    }


def forward_solve_3d(rho, prob, phys_params):
    """3D thermal + structural forward solve (no fluid, backward compatible).

    Args:
        rho: (n_elem,) design densities
        prob: problem dict from setup_heat_sink_3d
        phys_params: dict with material/loading parameters

    Returns:
        metrics dict
    """
    k_fluid = phys_params.get('k_fluid', 0.6)
    k_solid = phys_params.get('k_solid', 200.0)
    p_simp = phys_params.get('p_simp', 3.0)
    T_in = phys_params.get('T_in', 300.0)
    q_heat = phys_params.get('q_heat', 5000.0)
    E0 = phys_params.get('E0', 200e9)
    E_min = phys_params.get('E_min', 1e-3)
    alpha_th = phys_params.get('alpha_th', 12e-6)
    T_ref = phys_params.get('T_ref', 300.0)

    elements = prob['elements']
    n_nodes = prob['n_nodes']
    n_elem = rho.shape[0]

    # ========= THERMAL (conduction only) =========
    k_e = k_fluid + (k_solid - k_fluid) * rho**p_simp
    F_T = q_heat * prob['F_heat_unit']

    bc_t_nodes = prob['thermal_bc_all']
    bc_t_vals = T_in * jnp.ones(len(bc_t_nodes))

    temperature = sparse_solve.solve_scalar(
        elements, (k_e,), F_T, n_nodes,
        bc_t_nodes, bc_t_vals, (prob['Ke_ref'],))

    # ========= STRUCTURAL =========
    return _structural_solve(rho, prob, phys_params, temperature, n_nodes, n_elem,
                             T_in, pressure_drop=0.0)


def forward_solve_3physics_3d(rho, prob, phys_params):
    """Full 3-physics forward solve: Fluid -> Thermal -> Structural.

    Args:
        rho: (n_elem,) design densities
        prob: problem dict from setup_heat_sink_3d
        phys_params: dict with material/loading parameters

    Returns:
        metrics dict (includes pressure_drop and velocity)
    """
    k_fluid_val = phys_params.get('k_fluid', 0.6)
    k_solid = phys_params.get('k_solid', 200.0)
    p_simp = phys_params.get('p_simp', 3.0)
    T_in = phys_params.get('T_in', 300.0)
    q_heat = phys_params.get('q_heat', 5000.0)
    mu = phys_params.get('mu', 1e-3)
    alpha_max = phys_params.get('alpha_max', 2.5e4)
    q_brink = phys_params.get('q_brink', 0.1)
    rho_f = phys_params.get('rho_f', 1000.0)
    cp = phys_params.get('cp', 4182.0)

    elements = prob['elements']
    n_nodes = prob['n_nodes']
    n_elem = rho.shape[0]

    # ========= STEP 1: FLUID (Stokes-Brinkman + pressure correction) =========
    velocity, pressure_drop = fluid_3d.solve_stokes_3d(
        elements, rho, n_nodes,
        prob['Ke_ref'], prob['Me_ref'],
        prob['fluid_bc'], mu, alpha_max, q_brink,
        Ce_x=prob['Ce_x'], Ce_y=prob['Ce_y'], Ce_z=prob['Ce_z'])

    # ========= STEP 2: THERMAL (convection-diffusion) =========
    k_e = k_fluid_val + (k_solid - k_fluid_val) * rho**p_simp

    # Element-average velocity for convection
    u_elem = jnp.mean(velocity[elements, 0], axis=1)
    v_elem = jnp.mean(velocity[elements, 1], axis=1)
    w_elem = jnp.mean(velocity[elements, 2], axis=1)
    u_mag = jnp.sqrt(u_elem**2 + v_elem**2 + w_elem**2)

    # Fluid fraction (convection only in fluid region)
    fluid_fraction = 1.0 - rho

    # Convection coefficients
    conv_coeff_x = rho_f * cp * fluid_fraction * u_elem
    conv_coeff_y = rho_f * cp * fluid_fraction * v_elem
    conv_coeff_z = rho_f * cp * fluid_fraction * w_elem

    # Peclet-based artificial diffusion for stabilization
    h_avg = (prob['hx']**2 + prob['hy']**2 + prob['hz']**2)**0.5
    Pe = rho_f * cp * u_mag * h_avg / (2.0 * k_e + 1e-10)
    art_diff = (rho_f * cp * u_mag * h_avg / 2.0
                * jnp.where(Pe > 1.0, 1.0 - 1.0 / (Pe + 1e-10), 0.0)
                * fluid_fraction)

    # Assembly: K_thermal = k_e*Ke + art_diff*Ke + conv_x*Ce_x + conv_y*Ce_y + conv_z*Ce_z
    therm_ke_refs = (prob['Ke_ref'], prob['Ke_ref'],
                     prob['Ce_x'], prob['Ce_y'], prob['Ce_z'])
    therm_coeffs = (k_e, art_diff, conv_coeff_x, conv_coeff_y, conv_coeff_z)

    F_T = q_heat * prob['F_heat_unit']

    bc_t_nodes = prob['thermal_bc_all']
    bc_t_vals = T_in * jnp.ones(len(bc_t_nodes))

    temperature = sparse_solve.solve_scalar(
        elements, therm_coeffs, F_T, n_nodes,
        bc_t_nodes, bc_t_vals, therm_ke_refs)

    # ========= STEP 3: STRUCTURAL =========
    return _structural_solve(rho, prob, phys_params, temperature, n_nodes, n_elem,
                             T_in, pressure_drop)


def _structural_solve(rho, prob, phys_params, temperature, n_nodes, n_elem,
                      T_in, pressure_drop):
    """Common structural solve used by both 2-physics and 3-physics paths."""
    E0 = phys_params.get('E0', 200e9)
    E_min = phys_params.get('E_min', 1e-3)
    alpha_th = phys_params.get('alpha_th', 12e-6)
    T_ref = phys_params.get('T_ref', 300.0)
    p_simp = phys_params.get('p_simp', 3.0)

    elements = prob['elements']

    E_e = E_min + (E0 - E_min) * rho**p_simp
    n_dof = 3 * n_nodes

    # Thermal load
    dT_elem = jnp.mean(temperature[elements], axis=1) - T_ref

    D_unit = fem3d.isotropic_D_3d(1.0, 0.3)
    eps_th_vec = jnp.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    f_th_ref = prob['B_center'].T @ (D_unit @ eps_th_vec)
    vol_e = prob['hx'] * prob['hy'] * prob['hz']
    f_th_ref = f_th_ref * vol_e

    f_th_coeff = E_e * alpha_th * dT_elem
    f_th_elem = f_th_coeff[:, None] * f_th_ref[None, :]

    F_S = jnp.zeros(n_dof)
    F_S = F_S.at[prob['dofs_e'].ravel()].add(f_th_elem.ravel())

    disp_flat = sparse_solve.solve_elast(
        prob['dofs_e'], prob['Ke_elast'], E_e,
        F_S, n_dof, prob['bc_s_dofs'], prob['bc_s_vals'])

    # Stress
    disp_elem = disp_flat[prob['dofs_e']]
    eps_elem = jnp.einsum('ij,nj->ni', prob['B_center'], disp_elem)
    eps_th = alpha_th * dT_elem[:, None] * jnp.array([[1, 1, 1, 0, 0, 0]])
    net_strain = eps_elem - eps_th

    q_stress = phys_params.get('q_stress', 0.5)
    E_stress = E_min + (E0 - E_min) * rho**q_stress
    stress_elem = E_stress[:, None] * jnp.einsum('ij,nj->ni', D_unit, net_strain)

    sx, sy, sz = stress_elem[:, 0], stress_elem[:, 1], stress_elem[:, 2]
    txy, tyz, txz = stress_elem[:, 3], stress_elem[:, 4], stress_elem[:, 5]
    von_mises = jnp.sqrt(
        0.5 * ((sx-sy)**2 + (sy-sz)**2 + (sz-sx)**2) +
        3.0 * (txy**2 + tyz**2 + txz**2) + 1e-12)

    p_norm_exp = phys_params.get('p_stress_norm', 8.0)
    vm_max = jnp.max(von_mises) + 1e-10
    vm_norm = von_mises / vm_max
    pnorm = vm_max * (jnp.mean(vm_norm**p_norm_exp))**(1.0/p_norm_exp)

    compliance = disp_flat @ F_S

    return {
        'thermal_resistance': jnp.max(temperature) - T_in,
        'T_max': jnp.max(temperature),
        'T_mean': jnp.mean(temperature),
        'compliance': compliance,
        'max_von_mises': jnp.max(von_mises),
        'pnorm_von_mises': pnorm,
        'pressure_drop': pressure_drop,
        'temperature': temperature,
        'displacement': disp_flat,
    }


# ============================================================
# Objective functions
# ============================================================

def objective_thermal_3d(rho, prob, phys_params):
    """Thermal-only objective (conduction, no fluid)."""
    metrics = forward_solve_3d(rho, prob, phys_params)
    return metrics['thermal_resistance']


def objective_thermomechanical_3d(rho, prob, phys_params):
    """Thermal + structural objective (no fluid)."""
    metrics = forward_solve_3d(rho, prob, phys_params)
    w_c = phys_params.get('w_compliance', 0.0)
    w_s = phys_params.get('w_stress', 0.0)
    return (metrics['thermal_resistance']
            + w_c * metrics['compliance']
            + w_s * metrics['pnorm_von_mises'])


def objective_2physics_3d(rho, prob, phys_params):
    """2-physics: Fluid + Thermal (no structural)."""
    metrics = forward_solve_3physics_3d(rho, prob, phys_params)
    w_dp = phys_params.get('w_pressure', 0.01)
    return metrics['thermal_resistance'] + w_dp * metrics['pressure_drop']


def objective_3physics_3d(rho, prob, phys_params):
    """Full 3-physics: Fluid + Thermal + Structural (warm-start target)."""
    metrics = forward_solve_3physics_3d(rho, prob, phys_params)
    w_dp = phys_params.get('w_pressure', 0.01)
    w_c = phys_params.get('w_compliance', 0.0)
    w_s = phys_params.get('w_stress', 0.0)
    return (metrics['thermal_resistance']
            + w_dp * metrics['pressure_drop']
            + w_c * metrics['compliance']
            + w_s * metrics['pnorm_von_mises'])


# ============================================================
# Taylor-Hood Q2-Q1 setup and forward solve
# ============================================================

def setup_heat_sink_3d_q2q1(nelx, nely, nelz, lx=0.01, ly=0.01, lz=0.005):
    """Setup 3D heat sink with Taylor-Hood Q2-Q1 fluid solver.

    The Q2-Q1 mesh is for fluid. Thermal and structural use the H8 mesh.
    The H8 mesh corner nodes are a subset of Q2 nodes (q1_to_q2 mapping).

    Returns dict with all precomputed arrays for both meshes.
    """
    # H8 mesh for thermal/structural (same as original)
    prob = setup_heat_sink_3d(nelx, nely, nelz, lx, ly, lz)

    hx, hy, hz = prob['hx'], prob['hy'], prob['hz']

    # Q2-Q1 mesh for fluid
    q2q1_mesh = fem3d_q2q1.create_q2q1_mesh(nelx, nely, nelz, lx, ly, lz)
    q2q1_ref = fem3d_q2q1.compute_ref_matrices_q2q1(hx, hy, hz)

    # Fluid BCs on Q2 mesh
    bc_q2 = fem3d_q2q1.identify_boundary_nodes_q2(
        q2q1_mesh['vel_nodes'], lx, ly, lz)

    # Build Q1 pressure node coordinates for pressure BC identification
    nx_q1, ny_q1, nz_q1 = nelx + 1, nely + 1, nelz + 1
    x_q1 = np.linspace(0, lx, nx_q1)
    y_q1 = np.linspace(0, ly, ny_q1)
    z_q1 = np.linspace(0, lz, nz_q1)
    X, Y, Z = np.meshgrid(x_q1, y_q1, z_q1, indexing='ij')
    pres_nodes = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    bc_q1 = fem3d_q2q1.identify_boundary_nodes_q1(pres_nodes, lx, ly, lz)

    fluid_bc_q2q1 = {
        'inlet_nodes': bc_q2['inlet'],
        'outlet_nodes': bc_q2['outlet'],
        'walls': bc_q2['walls'],
        'pres_outlet_nodes': bc_q1['outlet'],
        'inlet_velocity': prob['fluid_bc']['inlet_velocity'],
    }

    # Store Q2-Q1 data in problem dict
    prob['q2q1_mesh'] = q2q1_mesh
    prob['q2q1_ref'] = q2q1_ref
    prob['fluid_bc_q2q1'] = fluid_bc_q2q1
    prob['vel_elements'] = jnp.array(q2q1_mesh['vel_elements'])
    prob['pres_elements'] = jnp.array(q2q1_mesh['pres_elements'])
    prob['n_vel_nodes'] = q2q1_mesh['n_vel_nodes']
    prob['n_pres_nodes'] = q2q1_mesh['n_pres_nodes']
    prob['Ke_vel'] = jnp.array(q2q1_ref['Ke_vel'])
    prob['Me_vel'] = jnp.array(q2q1_ref['Me_vel'])
    prob['Be_x'] = jnp.array(q2q1_ref['Be_x'])
    prob['Be_y'] = jnp.array(q2q1_ref['Be_y'])
    prob['Be_z'] = jnp.array(q2q1_ref['Be_z'])
    prob['Me_pres'] = jnp.array(q2q1_ref['Me_pres'])

    return prob


def _interpolate_q2_to_element_centers(u_vel, v_vel, w_vel, vel_elements):
    """Interpolate Q2 velocity to element centers for thermal convection.

    At element center (ξ=η=ζ=0), the Q2 shape functions have values:
    - Corner nodes (ξ,η,ζ ∈ {-1,1}): L0(0)=L2(0)= -1/2 → N = (-1/2)^3 = -1/8
      Wait, L0(0)=0*(0-1)/2=0, L2(0)=0*(0+1)/2=0, L1(0)=1-0=1
    - So only the center node (1,1,1) has N=L1(0)^3=1, all others are 0 or non-center.

    Actually for Q2 Lagrange:
    L0(0) = 0(0-1)/2 = 0
    L1(0) = 1 - 0^2 = 1
    L2(0) = 0(0+1)/2 = 0

    So N_{abc}(0,0,0) = L_a(0)*L_b(0)*L_c(0) = 1 iff a=b=c=1, else 0.
    The center node has index 1*9+1*3+1 = 13.

    Element-center velocity is simply the center node value.
    """
    center_idx = 13  # Local Q2 index for center node (1,1,1)
    u_center = u_vel[vel_elements[:, center_idx]]
    v_center = v_vel[vel_elements[:, center_idx]]
    w_center = w_vel[vel_elements[:, center_idx]]
    return u_center, v_center, w_center


def forward_solve_3physics_3d_q2q1(rho, prob, phys_params):
    """Full 3-physics with Taylor-Hood Q2-Q1 fluid solver.

    Uses coupled saddle-point Stokes-Brinkman (Q2-Q1 Taylor-Hood)
    instead of the decoupled solver. Thermal and structural remain H8.
    """
    k_fluid_val = phys_params.get('k_fluid', 0.6)
    k_solid = phys_params.get('k_solid', 200.0)
    p_simp = phys_params.get('p_simp', 3.0)
    T_in = phys_params.get('T_in', 300.0)
    q_heat = phys_params.get('q_heat', 5000.0)
    mu = phys_params.get('mu', 1e-3)
    alpha_max = phys_params.get('alpha_max', 2.5e4)
    q_brink = phys_params.get('q_brink', 0.1)
    rho_f = phys_params.get('rho_f', 1000.0)
    cp = phys_params.get('cp', 4182.0)

    elements = prob['elements']
    n_nodes = prob['n_nodes']
    n_elem = rho.shape[0]

    # ========= STEP 1: FLUID (Taylor-Hood Q2-Q1 Stokes-Brinkman) =========
    u_vel, v_vel, w_vel, pressure, pressure_drop = stokes_coupled.solve_stokes_coupled(
        prob['vel_elements'], prob['pres_elements'],
        rho, prob['n_vel_nodes'], prob['n_pres_nodes'],
        prob['Ke_vel'], prob['Me_vel'],
        prob['Be_x'], prob['Be_y'], prob['Be_z'], prob['Me_pres'],
        prob['fluid_bc_q2q1'], mu, alpha_max, q_brink)

    # Interpolate Q2 velocity to element centers for thermal convection
    u_elem, v_elem, w_elem = _interpolate_q2_to_element_centers(
        u_vel, v_vel, w_vel, prob['vel_elements'])
    u_mag = jnp.sqrt(u_elem ** 2 + v_elem ** 2 + w_elem ** 2)

    # ========= STEP 2: THERMAL (convection-diffusion on H8 mesh) =========
    k_e = k_fluid_val + (k_solid - k_fluid_val) * rho ** p_simp
    fluid_fraction = 1.0 - rho

    conv_coeff_x = rho_f * cp * fluid_fraction * u_elem
    conv_coeff_y = rho_f * cp * fluid_fraction * v_elem
    conv_coeff_z = rho_f * cp * fluid_fraction * w_elem

    h_avg = (prob['hx'] ** 2 + prob['hy'] ** 2 + prob['hz'] ** 2) ** 0.5
    Pe = rho_f * cp * u_mag * h_avg / (2.0 * k_e + 1e-10)
    art_diff = (rho_f * cp * u_mag * h_avg / 2.0
                * jnp.where(Pe > 1.0, 1.0 - 1.0 / (Pe + 1e-10), 0.0)
                * fluid_fraction)

    therm_ke_refs = (prob['Ke_ref'], prob['Ke_ref'],
                     prob['Ce_x'], prob['Ce_y'], prob['Ce_z'])
    therm_coeffs = (k_e, art_diff, conv_coeff_x, conv_coeff_y, conv_coeff_z)

    F_T = q_heat * prob['F_heat_unit']
    bc_t_nodes = prob['thermal_bc_all']
    bc_t_vals = T_in * jnp.ones(len(bc_t_nodes))

    temperature = sparse_solve.solve_scalar(
        elements, therm_coeffs, F_T, n_nodes,
        bc_t_nodes, bc_t_vals, therm_ke_refs)

    # ========= STEP 3: STRUCTURAL =========
    return _structural_solve(rho, prob, phys_params, temperature, n_nodes, n_elem,
                             T_in, pressure_drop)


def objective_2physics_3d_q2q1(rho, prob, phys_params):
    """2-physics with Taylor-Hood: Fluid + Thermal."""
    metrics = forward_solve_3physics_3d_q2q1(rho, prob, phys_params)
    w_dp = phys_params.get('w_pressure', 0.01)
    return metrics['thermal_resistance'] + w_dp * metrics['pressure_drop']


def objective_3physics_3d_q2q1(rho, prob, phys_params):
    """Full 3-physics with Taylor-Hood: Fluid + Thermal + Structural."""
    metrics = forward_solve_3physics_3d_q2q1(rho, prob, phys_params)
    w_dp = phys_params.get('w_pressure', 0.01)
    w_c = phys_params.get('w_compliance', 0.0)
    w_s = phys_params.get('w_stress', 0.0)
    return (metrics['thermal_resistance']
            + w_dp * metrics['pressure_drop']
            + w_c * metrics['compliance']
            + w_s * metrics['pnorm_von_mises'])
