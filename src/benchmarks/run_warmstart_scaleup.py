"""Scale-up warm-start benchmark: add 160x80 and 200x100 meshes.

Uses the same run_warmstart() function but with larger meshes
and slightly more iterations for convergence at higher resolution.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.stdout.reconfigure(line_buffering=True)

from src.benchmarks.run_warmstart_benchmark import run_warmstart

if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)

    all_results = {}
    # Larger meshes: 160x80 (12,800 elem) and 200x100 (20,000 elem)
    for nelx, nely in [(160, 80), (200, 100)]:
        result = run_warmstart(nelx, nely, n_iter_2p=200, n_iter_3p=100)
        all_results[f'{nelx}x{nely}'] = result

    with open('results/warmstart_scaleup.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=float)

    # Summary
    print("\n\n" + "="*90, flush=True)
    print("SCALE-UP WARM-START RESULTS", flush=True)
    print("="*90, flush=True)
    print(f"{'Mesh':<12} {'Case':<12} {'R_th':>8} {'ΔR_th':>8} "
          f"{'Compl':>12} {'ΔC':>8} {'σ_pn':>12} {'Δσ':>8}", flush=True)
    print("-"*90, flush=True)

    for mesh, data in all_results.items():
        r2 = data['2p']
        print(f"{mesh:<12} {'2P base':<12} {r2['thermal_resistance']:>8.2f} {'---':>8} "
              f"{r2['compliance']:>12.2e} {'---':>8} "
              f"{r2['pnorm_von_mises']:>12.2e} {'---':>8}", flush=True)
        for key, r3 in data['3p_warmstart'].items():
            print(f"{'':12} {f'3P {key}':<12} {r3['thermal_resistance']:>8.2f} "
                  f"{r3['change_thermal_resistance']:>+7.1f}% "
                  f"{r3['compliance']:>12.2e} {r3['change_compliance']:>+7.1f}% "
                  f"{r3['pnorm_von_mises']:>12.2e} {r3['change_pnorm_stress']:>+7.1f}%",
                  flush=True)
