import os
from functools import partial

import numpy as np
import matplotlib.animation as anim
import matplotlib.pyplot as plt

from modules.path_initialization import find_local_minima_scipy, torus_shortest_path, add_nan_breaks
from modules.path_minimizers import neb_henkelman, string_step

from modules.alanine_dipeptide import ADPpotential
from modules.potentials import Potential
from modules.relax import relax_phi_psi
from modules.phi_psi_potential import phi_psi_gradient_at

FRAMES = 1000
FPS = 20
lin = np.linspace(-np.pi,np.pi,50)


# ---------------------------------------------------------------------------
# Coarse (phi, psi) potential
#
# Relaxed energy and torques dU/dphi, dU/dpsi precomputed on the lin x lin
# grid, then linearly interpolated. The gradient is the interpolated torque,
# not the derivative of the interpolated energy, so this is a non-physical
# potential (its gradient is not exactly that of its energy).
# ---------------------------------------------------------------------------

COARSE_GRID_FILE = os.path.join("outputs", "coarse_phi_psi_grid.txt")


def load_or_compute_coarse_grid():
    """(V, dV_dphi, dV_dpsi), each (len(lin), len(lin)) indexed [psi, phi]
    like np.meshgrid(lin, lin). Cached in COARSE_GRID_FILE as columns
    phi psi V dV/dphi dV/dpsi; delete the file after changing lin."""
    if not os.path.exists(COARSE_GRID_FILE):
        X, Y = np.meshgrid(lin, lin)
        rows = []
        for phi, psi in zip(X.ravel(), Y.ravel()):
            xyz = relax_phi_psi(phi, psi)
            rows.append((phi, psi, ADPpotential(xyz), *phi_psi_gradient_at(xyz)))
        os.makedirs(os.path.dirname(COARSE_GRID_FILE), exist_ok=True)
        np.savetxt(COARSE_GRID_FILE, rows,
                   header="phi psi V dV/dphi dV/dpsi  (rad, kJ/mol, kJ/mol/rad)")
    data = np.loadtxt(COARSE_GRID_FILE)
    return tuple(data[:, k].reshape(len(lin), len(lin)) for k in (2, 3, 4))


def _periodic_bilinear(grid, x_):
    """Bilinear interpolation of a [psi, phi] grid over lin x lin at
    x_ = (phi, psi, ...), with angles wrapped to [-pi, pi)."""
    h = lin[1] - lin[0]
    u = np.mod(x_ + np.pi, 2 * np.pi) / h               # fractional grid indices
    i = np.minimum(np.floor(u).astype(int), len(lin) - 2)
    t = u - i
    (ip, iq), (tp, tq) = i, t
    return ((1 - tp) * (1 - tq) * grid[iq, ip] + tp * (1 - tq) * grid[iq, ip + 1]
            + (1 - tp) * tq * grid[iq + 1, ip] + tp * tq * grid[iq + 1, ip + 1])


def coarse_potential(V, dV_dphi, dV_dpsi):
    return Potential(
        2,
        lambda x_: _periodic_bilinear(V, x_),
        lambda x_: np.stack([_periodic_bilinear(dV_dphi, x_), _periodic_bilinear(dV_dpsi, x_)]),
        check=False,  # gradient is interpolated torques, not d/dx of the interpolated V
        name="alanine dipeptide (interpolated phi, psi grid)",
    )


def wrapped_angles(path):
    """(2, N) unwrapped (phi, psi) path -> (N, 2) angles in [-pi, pi)."""
    return np.mod(path.T + np.pi, 2 * np.pi) - np.pi


def animate_neb(
        paths,
        potential,
        *,
        frames=FRAMES,
        interval=1000//FPS,
        minimizer = partial(string_step, max_displacement=0.05),
        filename = None
    ):
    fig, ax = plt.subplots()

    X, Y = np.meshgrid(lin,lin)
    plt.contourf(X, Y, Z, levels=30)


    ax.set_aspect("equal")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)

    # One set of artists per path, each in its own color
    colors = plt.cm.tab10(np.arange(len(paths)) % 10)
    lines, balls = [], []
    for c in colors:
        line, = ax.plot([], [], color=c, lw=1.5)
        lines.append(line)
        balls.append(ax.scatter([], [], s=35, color=c, zorder=3))

    # Animation state: independent copies so the caller's arrays aren't touched
    current_paths = [p.copy() for p in paths]

    def draw():
        for i, p in enumerate(current_paths):
            angles = wrapped_angles(p)
            broken = add_nan_breaks(angles)  # don't draw lines across the periodic boundary
            lines[i].set_data(broken[:, 0], broken[:, 1])
            balls[i].set_offsets(angles)
        return (*lines, *balls)

    def init():
        return draw()

    def animate(frame):
        for i in range(len(current_paths)):
            current_paths[i] = minimizer(current_paths[i], potential)
        return draw()

    animation = anim.FuncAnimation(
        fig,
        animate,
        init_func=init,
        frames=frames,
        interval=interval,
        blit=True,
        repeat=False
    )

    if filename:
        writer = anim.FFMpegWriter(fps=1000//interval)
        animation.save(filename, writer=writer)

    plt.show()
    return animation

if __name__ == "__main__":
    Z, dZ_dphi, dZ_dpsi = load_or_compute_coarse_grid()
    minima_indices = find_local_minima_scipy(Z)
    # Z is indexed [psi, phi] (meshgrid convention), hence the flip
    minima = np.array((lin[minima_indices[1]],lin[minima_indices[0]])).T
    # (2, N) paths, unwrapped so neighbouring images are close across the
    # periodic boundary; the potential wraps angles itself
    paths = []
    for i in range(len(minima)):
        for j in range(i+1, len(minima)):
            paths.append(np.unwrap(torus_shortest_path(*minima[i], *minima[j]), axis=0).T)

    animate_neb(paths, coarse_potential(Z, dZ_dphi, dZ_dpsi))
