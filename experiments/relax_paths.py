import os
import sys
from functools import partial

import numpy as np
import mdtraj
import matplotlib.animation as anim
import matplotlib.pyplot as plt
from openmm.app import DCDFile

from modules.path_initialization import find_local_minima_scipy, torus_shortest_path, add_nan_breaks, xyz0, adp
from modules.path_initialization import initialize_path_from_rotation_direction, interpolate_torsion_jumps
from modules.path_minimizers import neb_henkelman, string_step, _get_tangents_henkelman
from openmm import unit

from modules.alanine_dipeptide import rotate_positions_phi_psi, get_angles, ADPpotential, ADPforces, Z_FILE, OUTPUT_DIR
from modules.alanine_dipeptide import context as adp_context
from modules.potentials import Potential
from modules.preconditioners import GaussNewtonPreconditioner
from modules.relax import relax_phi_psi, minimize_from_phi_psi

FRAMES = 10000
FPS = 300
lin = np.linspace(-np.pi,np.pi,50)

N_ATOMS = xyz0.shape[0]

# Cap on the norm of one image's NEB step (all 66 coordinates), in nm. Safety
# net against stiffness blow-ups; well-behaved steps are smaller than this.
MAX_IMAGE_DISPLACEMENT = 0.02

# NEB timestep. With the bonds + angles + impropers preconditioner, the
# stiffest preconditioned mode of the potential is ~23 (see
# preconditioners.DEFAULT_SHIFT), so dt = 0.03 is stable (0.03 * 23 < 2) with
# ~3x margin for stiffer geometries along the path. The springs (default
# SPRING_CONSTANT = 2000) have preconditioned stiffness up to
# 4 * 2000 / shift ~ 27, also stable (0.03 * 27 < 2). Weak springs don't work:
# with k = 13, images bunched within ~250 steps and the path tore apart.
NEB_DELTA = 0.03

# A path counts as converged once the largest gradient perpendicular to it, over
# its interior images, is below this (kJ/mol/nm). Checked every
# CONVERGENCE_CHECK_EVERY frames, since each check costs one gradient evaluation.
CONVERGENCE_TOL = 10.0
CONVERGENCE_CHECK_EVERY = 50

# At each convergence check, discrete dihedral jumps between neighbouring images
# (e.g. a methyl rotamer snapping as the backbone turns) larger than
# JUMP_THRESHOLD are filled in with new images (interpolate_torsion_jumps), up
# to MAX_IMAGES per path. Initial paths have no jumps over 30 degrees.
JUMP_THRESHOLD = np.radians(30)
MAX_IMAGES = 150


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


INITIAL_PATH_DIR = os.path.join(OUTPUT_DIR, "initial_paths")

def write_path_dcd(path, filename):
    """Write an (N, N_ATOMS, 3) path in nm to a DCD, one image per frame."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    # Write to a temporary file first so an interrupted run leaves no partial file
    with open(filename + ".tmp", "wb") as f:
        dcd = DCDFile(f, adp.topology, dt=1 * unit.femtosecond)
        for snapshot in path:
            dcd.writeModel(snapshot * unit.nanometer)
    os.replace(filename + ".tmp", filename)

def load_or_relax_initial_path(start, end, direction):
    """Relaxed initial path between two (phi, psi) points, as (N, N_ATOMS, 3) in nm.

    The path leaves `start` along the (phi, psi) offset `direction`, then goes
    by the shortest torus path to `end` (see
    path_initialization.initialize_path_from_rotation_direction).

    Cached as a DCD in INITIAL_PATH_DIR, named by the endpoint angles and the
    direction. The cache does not know about other settings (number of images,
    relaxation parameters): delete the files after changing those. Always
    returns the path as read back from the DCD (float32 precision), so the
    first run and cached runs start from identical coordinates.
    """
    filename = os.path.join(
        INITIAL_PATH_DIR,
        f"phi{start[0]:+.4f}_psi{start[1]:+.4f}_to_phi{end[0]:+.4f}_psi{end[1]:+.4f}"
        f"_dir{direction[0]:+.4f}_{direction[1]:+.4f}.dcd",
    )
    if not os.path.exists(filename):
        os.makedirs(INITIAL_PATH_DIR, exist_ok=True)
        # Write to a temporary file first so an interrupted run leaves no partial file
        initialize_path_from_rotation_direction(direction, start, end, filename=filename + ".tmp")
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


def max_perpendicular_gradient(path, potential):
    """Largest norm, over interior images, of the potential's gradient with its
    component along the path removed, for an (N, N_ATOMS, 3) path. Zero on a
    minimum energy path.

    Tangents are Henkelman's, the ones neb_henkelman uses, so this goes to ~0
    where NEB converges. Central-difference tangents differed from them by
    ~20-25 degrees at some images, which held this measure at ~34 kJ/mol/nm
    while NEB's own perpendicular gradient fell to ~5."""
    x_ = flatten_path(path)
    grads = potential.grad(x_[:, 1:-1])
    tangents = _get_tangents_henkelman(x_, potential(x_))
    grad_perp = grads - np.sum(grads * tangents, axis=0, keepdims=True) * tangents
    return np.linalg.norm(grad_perp, axis=0).max()


def full_coordinate_minimizer(minimizer):
    """Adapt a path minimizer, which works on (d, N) paths, to (N, N_ATOMS, 3) paths."""
    def step(path, potential):
        return unflatten_path(minimizer(flatten_path(path), potential))
    return step


class AdaptiveStep:
    """Per-image adaptive step size for a path minimizer on (N, N_ATOMS, 3) paths.

    Takes the minimizer's proposed step and scales each image's part of it by
    its own factor in (0, 1]. If an image's step points against its previous
    step (oscillation, the first sign of an unstable step size), its factor is
    multiplied by `shrink`; otherwise by `grow`, up to 1 (the minimizer's own
    step). Scaling an image's step by a positive factor leaves the fixed
    points, and hence the converged path, unchanged.

    Holds state (previous steps and factors), so use one instance per path.
    """

    def __init__(self, minimizer, *, shrink=0.5, grow=1.1, min_scale=1e-3):
        self.minimizer = minimizer
        self.shrink, self.grow, self.min_scale = shrink, grow, min_scale
        self.scale = None
        self.prev_step = None

    def __call__(self, path, potential):
        step = self.minimizer(path, potential) - path
        flat = step.reshape(len(step), -1)
        if self.prev_step is None:
            self.scale = np.ones(len(step))
        else:
            reversed_ = np.sum(flat * self.prev_step, axis=1) < 0
            self.scale = np.clip(np.where(reversed_, self.scale * self.shrink, self.scale * self.grow),
                                 self.min_scale, 1.0)
        self.prev_step = flat
        return path + self.scale[:, None, None] * step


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
            partial(neb_henkelman, max_displacement=MAX_IMAGE_DISPLACEMENT,
                    delta=NEB_DELTA, free_endpoints=True)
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
    converged = [False] * len(paths)
    steppers = [AdaptiveStep(minimizer) for _ in paths]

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
            if not converged[i]:
                current_paths[i] = steppers[i](current_paths[i], potential)
        if frame % CONVERGENCE_CHECK_EVERY == 0:
            for i in range(len(current_paths)):
                if not converged[i] and len(current_paths[i]) < MAX_IMAGES:
                    refined = interpolate_torsion_jumps(current_paths[i], adp.topology, threshold=JUMP_THRESHOLD)
                    if len(current_paths[i]) < len(refined) <= MAX_IMAGES:
                        print(f"frame {frame}: path {i}: inserted {len(refined) - len(current_paths[i])} images "
                              f"at torsion jumps ({len(refined)} total)")
                        current_paths[i] = refined
                        steppers[i] = AdaptiveStep(minimizer)   # its per-image state no longer fits
                if not converged[i]:
                    g = max_perpendicular_gradient(current_paths[i], potential)
                    print(f"frame {frame}: path {i} max |grad_perp| = {g:.1f} kJ/mol/nm, "
                          f"{len(current_paths[i])} images, smallest step scale "
                          f"{1.0 if steppers[i].scale is None else steppers[i].scale.min():.3g}")
                    converged[i] = g < CONVERGENCE_TOL
            if all(converged):
                print(f"all paths converged by frame {frame}")
                animation.event_source.stop()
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

if __name__ == "__main__":
    Z = np.loadtxt(Z_FILE)
    minima_indices = find_local_minima_scipy(Z)
    # Don't know why I need to flip order but I do
    minima = np.array((lin[minima_indices[1]],lin[minima_indices[0]])).T
    # The grid minima only pick the basins: replace each by the (phi, psi) of
    # the potential energy minimum reached from it with nothing restrained.
    # Paths still start from relax_phi_psi at these angles, like every image.
    minima = np.array([get_angles(adp.topology, np.asarray(minimize_from_phi_psi(*m).value_in_unit(unit.nanometer)))
                       for m in minima])
    print("minima (phi, psi):", np.round(minima, 4).tolist())

    RELAXED_PATH_DIR = os.path.join(OUTPUT_DIR, "relaxed_paths")

    N_PATHS = 10
    rng = np.random.default_rng(1)

    pathnames = []
    paths = []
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
        pathnames.append((minima[i], minima[j], dir))
        paths.append(load_or_relax_initial_path(minima[i], minima[j], dir))

    # Plot the initial paths on the free-energy contour before relaxing them
    if '--plot-initial' in sys.argv:
        fig, ax = plt.subplots()
        X, Y = np.meshgrid(lin, lin)
        ax.contourf(X, Y, Z, levels=30)
        for c, p in zip(plt.cm.tab10(np.arange(len(paths)) % 10), paths):
            angles = path_to_angles(p)
            broken = add_nan_breaks(angles)  # don't draw lines across the periodic boundary
            ax.plot(broken[:, 0], broken[:, 1], color=c, lw=1.5)
            ax.scatter(angles[:, 0], angles[:, 1], s=35, color=c, zorder=3)
        ax.set_aspect("equal")
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_title("Initial paths")
        plt.show()

    # import ipdb; ipdb.set_trace()

    _, relaxed_paths = animate_neb(paths)

    for (start, end, dir), path in zip(pathnames, relaxed_paths):
        write_path_dcd(path, os.path.join(
            RELAXED_PATH_DIR,
            f"phi{start[0]:+.4f}_psi{start[1]:+.4f}_to_phi{end[0]:+.4f}_psi{end[1]:+.4f}"
            f"_dir{dir[0]:+.4f}_{dir[1]:+.4f}.dcd",
        ))
