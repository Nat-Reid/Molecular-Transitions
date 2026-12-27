import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from openmm import unit

from modules.alanine_dipeptide import adp, Z_FILE, OUTPUT_DIR
from modules.path_initialization import add_nan_breaks
from modules.path_minimizers import optimal_time_OM_action
from modules.relax_paths import flatten_path, relaxed_angle_path_to_positions, ADP_FULL_COORDINATE_POTENTIAL

# (phi, psi) text paths written by relax_coarse_MSM.py
COARSE_RELAXED_PATH_DIR = Path(OUTPUT_DIR, "coarse_relaxed_paths")

MASSES = [adp.system.getParticleMass(i).value_in_unit(unit.dalton)
          for i in range(adp.system.getNumParticles())]

lin = np.linspace(-np.pi, np.pi, 50)

if __name__ == "__main__":
    Z = np.loadtxt(Z_FILE)

    results = []
    for f in sorted(COARSE_RELAXED_PATH_DIR.glob("*.txt")):
        angles = np.loadtxt(f)
        # Each image energy minimized with phi, psi restrained (relax_phi_psi)
        path = relaxed_angle_path_to_positions(angles)
        action, dt = optimal_time_OM_action(flatten_path(path), ADP_FULL_COORDINATE_POTENTIAL, MASSES)
        label = f.stem.split("_dir")[-1]
        results.append((action, label, angles, dt.sum()))
        print(f"{label:<20} OM action {action:>10.4g}   time {dt.sum():.4g} ps")

    results.sort(key=lambda r: r[0])
    n = len(results)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows), squeeze=False)
    X, Y = np.meshgrid(lin, lin)
    for ax, (action, label, angles, T) in zip(axes.flat, results):
        ax.contourf(X, Y, Z, levels=30)
        broken = add_nan_breaks(angles)  # don't draw lines across the periodic boundary
        ax.plot(broken[:, 0], broken[:, 1], color="w", lw=1.5)
        ax.scatter(angles[:, 0], angles[:, 1], s=15, color="w", zorder=3)
        ax.set_aspect("equal")
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(-np.pi, np.pi)
        ax.set_title(f"dir {label}\nS_OM = {action:.4g}, T = {T:.3g} ps", fontsize=9)
        ax.set_xlabel("phi")
        ax.set_ylabel("psi")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, "coarse_relaxed_paths_om_action.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
    plt.show()
