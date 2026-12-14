import os
from functools import partial

import numpy as np
import mdtraj
import matplotlib.animation as anim
import matplotlib.pyplot as plt
from openmm.app import DCDFile

from modules.path_initialization import find_local_minima_scipy, torus_shortest_path, add_nan_breaks, xyz0, adp
from modules.path_minimizers import neb_henkelman, string_step
from openmm import unit

from modules.alanine_dipeptide import rotate_positions_phi_psi, get_angles, ADPpotential, ADPforces
from modules.alanine_dipeptide import context as adp_context
from modules.potentials import Potential
from modules.preconditioners import GaussNewtonPreconditioner
from modules.relax import relax_phi_psi

FRAMES = 1000
FPS = 20
lin = np.linspace(-np.pi,np.pi,50)

N_ATOMS = xyz0.shape[0]

# Cap on the norm of one image's NEB step (all 66 coordinates), in nm. Safety
# net against stiffness blow-ups; well-behaved steps are smaller than this.
MAX_IMAGE_DISPLACEMENT = 0.02


# ---------------------------------------------------------------------------
# Full-coordinate paths
#
# A path of snapshots has shape (N, N_ATOMS, 3) (positions in nm).
# The path minimizers expect (d, N) with d = 3 * N_ATOMS, so paths are
# flattened before minimizing; the ADP potential unflattens internally.
# ---------------------------------------------------------------------------

def angle_path_to_positions(angle_path):
    """(N, 2) array of (phi, psi) in radians -> (N, N_ATOMS, 3) positions."""
    return np.stack([rotate_positions_phi_psi(phi, psi, xyz0, adp.topology)
                     for phi, psi in angle_path])


# TODO: Each image is relaxed independently from the same reference structure,
# so neighbouring images can land in different methyl rotamers (or other
# discrete side-chain states), leaving jumps in the initial path. Identify such
# jumps (e.g. large changes in non-backbone dihedrals between neighbours) and
# fill them in by interpolating with an energy-minimization flow, rather than
# letting NEB smooth them out from a discontinuous start.
def relaxed_angle_path_to_positions(angle_path):
    """(N, 2) array of (phi, psi) in radians -> (N, N_ATOMS, 3) positions, each
    image relaxed with phi/psi held fixed (removes steric clashes from the
    rigid rotations, which otherwise blow up NEB near phi = 0)."""
    return np.stack([np.asarray(relax_phi_psi(phi, psi).value_in_unit(unit.nanometer))
                     for phi, psi in angle_path])


INITIAL_PATH_DIR = os.path.join("outputs", "initial_paths")


def load_or_relax_initial_path(start, end):
    """Relaxed initial path between two (phi, psi) points, as (N, N_ATOMS, 3) in nm.

    Cached as a DCD in INITIAL_PATH_DIR, named by the endpoint angles. The cache
    does not know about other settings (number of images, relaxation
    parameters): delete the files after changing those. Always returns the
    path as read back from the DCD (float32 precision), so the first run and
    cached runs start from identical coordinates.
    """
    filename = os.path.join(
        INITIAL_PATH_DIR,
        f"phi{start[0]:+.4f}_psi{start[1]:+.4f}_to_phi{end[0]:+.4f}_psi{end[1]:+.4f}.dcd",
    )
    if not os.path.exists(filename):
        path = relaxed_angle_path_to_positions(torus_shortest_path(*start, *end))
        os.makedirs(INITIAL_PATH_DIR, exist_ok=True)
        # Write to a temporary file first so an interrupted run leaves no partial cache
        with open(filename + ".tmp", "wb") as f:
            dcd = DCDFile(f, adp.topology, dt=1 * unit.femtosecond)
            for snapshot in path:
                dcd.writeModel(snapshot * unit.nanometer)
        os.replace(filename + ".tmp", filename)
    traj = mdtraj.load_dcd(filename, top=mdtraj.Topology.from_openmm(adp.topology))
    return traj.xyz.astype(float)  # mdtraj positions are in nm


def flatten_path(path):
    """(N, N_ATOMS, 3) -> (3 * N_ATOMS, N), the shape path minimizers use."""
    return path.reshape(len(path), -1).T


def unflatten_path(x_):
    """(3 * N_ATOMS, ...) -> (..., N_ATOMS, 3). Inverse of flatten_path."""
    return np.moveaxis(x_, 0, -1).reshape(*x_.shape[1:], N_ATOMS, 3)


def path_to_angles(path):
    """(N, N_ATOMS, 3) positions -> (N, 2) array of (phi, psi) in radians."""
    return np.array([get_angles(adp.topology, s) for s in path])


def full_coordinate_minimizer(minimizer):
    """Adapt a path minimizer, which works on (d, N) paths, to (N, N_ATOMS, 3) paths."""
    def step(path, potential):
        return unflatten_path(minimizer(flatten_path(path), potential))
    return step


def _adp_fn(x_):
    """(3 * N_ATOMS, ...) -> (...) energies in kJ/mol."""
    snapshots = unflatten_path(np.asarray(x_, dtype=float))
    batch = snapshots.shape[:-2]
    energies = [ADPpotential(s) for s in snapshots.reshape(-1, N_ATOMS, 3)]
    return np.array(energies).reshape(batch)


def _adp_grad(x_):
    """(3 * N_ATOMS, ...) -> (3 * N_ATOMS, ...) energy gradient (= -forces) in kJ/mol/nm."""
    snapshots = unflatten_path(np.asarray(x_, dtype=float))
    batch = snapshots.shape[:-2]
    forces = np.array([np.asarray(ADPforces(s)) for s in snapshots.reshape(-1, N_ATOMS, 3)])
    return -np.moveaxis(forces.reshape(*batch, 3 * N_ATOMS), -1, 0)


# check=False: Potential.check_gradient samples standard-normal points, which
# are not physical geometries (overlapping atoms) and would need ~26k OpenMM calls.
ADP_FULL_COORDINATE_POTENTIAL = Potential(
    3 * N_ATOMS, _adp_fn, _adp_grad, check=False, name="alanine dipeptide (full coordinates)",
    preconditioner=GaussNewtonPreconditioner(adp_context.getSystem()),
)

def animate_neb(
        paths=[None],
        *,
        frames=FRAMES,
        interval=1000//FPS,
        minimizer = full_coordinate_minimizer(
            partial(string_step, max_displacement=MAX_IMAGE_DISPLACEMENT, delta=0.002)
        ),
        potential = ADP_FULL_COORDINATE_POTENTIAL,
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
    lines, balls, lines_zoom, balls_zoom = [], [], [], []
    for c in colors:
        line, = ax.plot([], [], color=c, lw=1.5)
        lines.append(line)
        balls.append(ax.scatter([], [], s=35, color=c, zorder=3))

    # Animation state: independent copies so the caller's arrays aren't touched
    current_paths = [p.copy() for p in paths]

    def draw():
        for i, p in enumerate(current_paths):
            angles = path_to_angles(p)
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
    Z = np.loadtxt('Z_1.txt')
    minima_indices = find_local_minima_scipy(Z)
    # Don't know why I need to flip order but I do
    minima = np.array((lin[minima_indices[1]],lin[minima_indices[0]])).T
    paths = []
    for i in range(len(minima)):
        for j in range(i+1, len(minima)):
            paths.append(load_or_relax_initial_path(minima[i], minima[j]))

    animate_neb(paths)

    
