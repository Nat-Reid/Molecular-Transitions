import os
from pathlib import Path

import numpy as np
import mdtraj
import matplotlib.pyplot as plt

from modules.alanine_dipeptide import adp
from modules.path_initialization import add_nan_breaks
from modules.relax_paths import flatten_path, path_to_angles, ADP_FULL_COORDINATE_POTENTIAL

RELAXED_PATH_DIR = Path("outputs", "relaxed_paths")

lin = np.linspace(-np.pi, np.pi, 50)

if __name__ == "__main__":
    Z = np.loadtxt("Z.txt")
    top = mdtraj.Topology.from_openmm(adp.topology)

    results = []
    for f in sorted(RELAXED_PATH_DIR.glob("*.dcd")):
        path = mdtraj.load_dcd(str(f), top=top).xyz.astype(float)
        energies = ADP_FULL_COORDINATE_POTENTIAL(flatten_path(path))
        barrier = energies.max() - energies[0]   # kJ/mol, from the starting minimum
        label = f.stem.split("_dir")[-1]
        results.append((barrier, label, path_to_angles(path)))
        print(f"{label:<20} barrier {barrier:>8.2f} kJ/mol")

    results.sort(key=lambda r: r[0])
    n = len(results)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows), squeeze=False)
    X, Y = np.meshgrid(lin, lin)
    for ax, (barrier, label, angles) in zip(axes.flat, results):
        ax.contourf(X, Y, Z, levels=30)
        broken = add_nan_breaks(angles)  # don't draw lines across the periodic boundary
        ax.plot(broken[:, 0], broken[:, 1], color="w", lw=1.5)
        ax.scatter(angles[:, 0], angles[:, 1], s=15, color="w", zorder=3)
        ax.set_aspect("equal")
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(-np.pi, np.pi)
        ax.set_title(f"dir {label}\nbarrier = {barrier:.1f} kJ/mol", fontsize=9)
        ax.set_xlabel("phi")
        ax.set_ylabel("psi")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.tight_layout()
    out = os.path.join("outputs", "relaxed_paths_barrier.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
    plt.show()
