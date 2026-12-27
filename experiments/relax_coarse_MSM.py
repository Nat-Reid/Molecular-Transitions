import os
from functools import partial

import numpy as np
import matplotlib.animation as anim
import matplotlib.pyplot as plt

from modules.path_initialization import find_local_minima_scipy, torus_shortest_path, add_nan_breaks
from modules.path_minimizers import neb_henkelman, string_step


from modules.alanine_dipeptide import ADPpotential, Z_FILE, OUTPUT_DIR
from modules.potentials import Potential
from modules.relax import relax_phi_psi
from modules.phi_psi_potential import phi_psi_gradient_at

FRAMES = 10000
FPS = 3
# Z.txt is sampled on np.linspace(-pi, pi, 50), which repeats -pi as +pi;
# dropping that last point leaves a 49-point periodic grid equal to this lin.
N = 49
lin = np.linspace(-np.pi,np.pi,N, endpoint=False)


# ---------------------------------------------------------------------------
# Coarse (phi, psi) potential
#
# Energy from Z.txt on the lin x lin grid, with dV/dphi, dV/dpsi from periodic
# central differences, both linearly interpolated. The gradient is the
# interpolated finite difference, not the derivative of the interpolated
# energy, so it is not exactly that of the energy.
# ---------------------------------------------------------------------------

COARSE_GRID_FILE = Z_FILE

# Relaxed paths are written here as text, one (phi, psi) row per image, in radians
COARSE_RELAXED_PATH_DIR = os.path.join(OUTPUT_DIR, "coarse_relaxed_paths")


def load_or_compute_coarse_grid():
    """(V, dV_dphi, dV_dpsi), each (N, N) indexed [psi, phi] like
    np.meshgrid(lin, lin). V is read from COARSE_GRID_FILE, a 50 x 50 grid
    on np.linspace(-pi, pi, 50); the duplicated +pi row and column are dropped."""
    V = np.loadtxt(COARSE_GRID_FILE)[:-1, :-1]
    h = 2 * np.pi / N
    dV_dphi = (np.roll(V, -1, axis=1) - np.roll(V, 1, axis=1)) / (2 * h)
    dV_dpsi = (np.roll(V, -1, axis=0) - np.roll(V, 1, axis=0)) / (2 * h)
    return V, dV_dphi, dV_dpsi


def _periodic_bilinear(grid, x_):
    h = 2 * np.pi / N
    u = np.mod(x_ + np.pi, 2 * np.pi) / h
    f = np.floor(u)
    t = u - f
    ip, iq = f.astype(int) % N
    ip1, iq1 = (ip + 1) % N, (iq + 1) % N
    tp, tq = t
    return ((1 - tp) * (1 - tq) * grid[iq, ip] + tp * (1 - tq) * grid[iq, ip1]
            + (1 - tp) * tq * grid[iq1, ip] + tp * tq * grid[iq1, ip1])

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
    return animation, current_paths

from numpy.random import default_rng
rng = default_rng(1)
if __name__ == "__main__":
    Z, dZ_dphi, dZ_dpsi = load_or_compute_coarse_grid()
    minima_indices = find_local_minima_scipy(Z)
    minima = np.array((lin[minima_indices[1]],lin[minima_indices[0]])).T

    pathnames = []
    paths = []
    N_PATHS = 10

    i, j = 0, 1
    delta = (minima[j] - minima[i] + np.pi) % (2 * np.pi) - np.pi
    for it in range(N_PATHS):
        theta = -np.pi + it*2*np.pi/N_PATHS
        u = np.array([np.cos(theta), np.sin(theta)])
        copies = delta + 2 * np.pi * np.array([[a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
        for D in sorted(copies, key=lambda D: -(D @ u) / np.linalg.norm(D)):
            with np.errstate(divide="ignore"):
                bounds = np.sort([(D - np.pi) / u, (D + np.pi) / u], axis=0)
            min_length = max(0.0, bounds[0].max())
            max_length = 0.95 * min(np.pi / np.max(np.abs(u)), bounds[1].min())
            if min_length < max_length:
                break
        dir = rng.uniform(min_length, max_length) * u
        m1, m2 = minima[i], minima[j]
        pathnames.append((m1, m2, dir))
        angles = np.concatenate((
            torus_shortest_path(*m1, *(m1 + dir), n=25),
            torus_shortest_path(*(m1 + dir), *m2, n=25)[1:],
        ))
        # string_step reparametrizes by Euclidean arc length, so remove the 2*pi wrap jumps
        paths.append(np.unwrap(angles, axis=0).T)

    _, relaxed_paths = animate_neb(paths, coarse_potential(Z, dZ_dphi, dZ_dpsi), minimizer=string_step)

    os.makedirs(COARSE_RELAXED_PATH_DIR, exist_ok=True)
    for (start, end, dir), path in zip(pathnames, relaxed_paths):
        np.savetxt(os.path.join(
            COARSE_RELAXED_PATH_DIR,
            f"phi{start[0]:+.4f}_psi{start[1]:+.4f}_to_phi{end[0]:+.4f}_psi{end[1]:+.4f}"
            f"_dir{dir[0]:+.4f}_{dir[1]:+.4f}.txt",
        ), wrapped_angles(path), header="phi psi (radians)")
