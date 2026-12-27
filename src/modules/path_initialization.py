import sys

from modules.alanine_dipeptide import get_angles, rotate_positions_phi_psi, rotate, ADPTestSystem

import numpy as np
from scipy.ndimage import minimum_filter
from openmm.app import DCDFile
from openmm import unit, LocalEnergyMinimizer, VerletIntegrator, Context, LangevinMiddleIntegrator
from modules.relax import DCDMinimizationReporter, relax_phi_psi
from modules.constants import FRICTION_COEFFICIENT

adp = ADPTestSystem()
xyz0 = np.asarray(adp.positions.value_in_unit(unit.nanometer))

integrator =  LangevinMiddleIntegrator(500*unit.kelvin, FRICTION_COEFFICIENT, 0.002*unit.picoseconds)
context = Context(adp.system, integrator)

def animate_relaxation_unfixed(phi,psi, filename=None, pad_length=100):
    initial_guess = rotate_positions_phi_psi(phi,psi,xyz0, adp.topology)

    context.setPositions(initial_guess * unit.nanometer)

    print(get_angles(adp.topology, context.getState(positions=True).getPositions().value_in_unit(unit.nanometer)))

    if filename:
        with open(filename, 'wb') as f:
            dcd = DCDFile(f, adp.topology, dt=0.001*unit.picosecond)
            reporter = DCDMinimizationReporter(dcd, interval=10)
            LocalEnergyMinimizer.minimize(context, 1, 1000, reporter)
            for _ in range(pad_length):
                dcd.writeModel(context.getState(positions=True).getPositions())

def torus_shortest_path(phi1,psi1,phi2,psi2, *, n=50):
    p1 = np.array([phi1, psi1], dtype=float)
    delta = (np.array([phi2, psi2], dtype=float) - p1 + np.pi) % (2 * np.pi) - np.pi
    pts = p1 + np.linspace(0.0, 1.0, n)[:, None] * delta
    return (pts + np.pi) % (2 * np.pi) - np.pi

def _torus_shortest_path_with_breaks(phi1, psi1, phi2, psi2, n=50):
    p1 = np.array([phi1, psi1], dtype=float)
    delta = (np.array([phi2, psi2], dtype=float) - p1 + np.pi) % (2 * np.pi) - np.pi
    unwrapped = p1 + np.linspace(0.0, 1.0, n)[:, None] * delta
    pts = (unwrapped + np.pi) % (2 * np.pi) - np.pi

    wraps = np.floor((unwrapped + np.pi) / (2 * np.pi))
    jump = np.any(np.diff(wraps, axis=0) != 0, axis=1)

    out = np.insert(pts, np.flatnonzero(jump) + 1, np.nan, axis=0)
    return out

def find_local_minima_scipy(arr, include_borders=False):
  # 3x3 footprint excluding the center pixel
  footprint = np.ones((3, 3), dtype=bool)
  footprint[1, 1] = False

  # Find the minimum value among the 8 neighbors for every cell
  neighbor_min = minimum_filter(arr, footprint=footprint, mode='reflect')

  # A cell is a strict local minimum if it is strictly less than all 8 neighbors
  is_min = arr < neighbor_min

  if not include_borders:
    is_min[0, :] = is_min[-1, :] = is_min[:, 0] = is_min[:, -1] = False

  # Returns a tuple of (row_indices, col_indices)
  return np.where(is_min)

def add_nan_breaks(path):
    path = np.asarray(path, dtype=float)
    jump = np.any(np.abs(np.diff(path, axis=0)) > np.pi, axis=1)
    return np.insert(path, np.flatnonzero(jump) + 1, np.nan, axis=0)

def relaxed_linear_path(phi1,psi1,phi2,psi2, filename=None):
    angles = torus_shortest_path(phi1,psi1,phi2,psi2)
    real_angles = []
    if filename:
        with open(filename, 'wb') as f:
            dcd = DCDFile(f, adp.topology, dt=0.001*unit.picosecond)
            for angle in angles:
                relaxed_positions = relax_phi_psi(angle[0],angle[1])
                dcd.writeModel(relaxed_positions)
                real_angles.append(get_angles(adp.topology,relaxed_positions.value_in_unit(unit.nanometer)))
    return real_angles

def _bond_graph(topology):
    """{atom index: set of bonded atom indices}."""
    bonded = {a.index: set() for a in topology.atoms()}
    for a, b in topology.bonds():
        bonded[a.index].add(b.index)
        bonded[b.index].add(a.index)
    return bonded


def _rotor_side(bonded, j, k):
    """Atoms on k's side of bond j-k (k included), or None if j-k is in a ring."""
    side, frontier = {k}, [k]
    while frontier:
        a = frontier.pop()
        for b in bonded[a]:
            if a == k and b == j:
                continue
            if b == j:
                return None
            if b not in side:
                side.add(b)
                frontier.append(b)
    return np.array(sorted(side))


def torsions(topology):
    """(T, 4) array of atom indices of every proper dihedral i-j-k-l (a chain
    of three bonds) in the topology, each listed once."""
    bonded = _bond_graph(topology)
    out = set()
    for j in bonded:
        for k in bonded[j]:
            if j < k:
                out |= {(i, j, k, l) for i in bonded[j] - {k} for l in bonded[k] - {j} if i != l}
    return np.array(sorted(out))


def dihedral_angles(path, quads):
    """(N, N_ATOMS, 3) positions, (T, 4) atom indices -> (N, T) dihedrals in radians."""
    p = [path[:, quads[:, n]] for n in range(4)]
    b1, b2, b3 = p[1] - p[0], p[2] - p[1], p[3] - p[2]
    m, n = np.cross(b1, b2), np.cross(b2, b3)
    b2_hat = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    return np.arctan2(np.sum(np.cross(m, n) * b2_hat, axis=-1), np.sum(m * n, axis=-1))


def torsion_jumps(path, topology, threshold=np.radians(60)):
    """Discrete jumps between neighbouring images of an (N, N_ATOMS, 3) path:
    a list of (image i, atom indices, change in radians) for every dihedral
    that changes by more than `threshold` between images i and i + 1. A methyl
    rotamer jump (a 120-degree swap of its hydrogens) shows up here even
    though the structures are equivalent, since it moves the hydrogens far in
    Cartesian space."""
    quads = torsions(topology)
    angles = dihedral_angles(np.asarray(path, dtype=float), quads)
    change = (np.diff(angles, axis=0) + np.pi) % (2 * np.pi) - np.pi
    return [(i, tuple(quads[t]), change[i, t]) for i, t in zip(*np.nonzero(np.abs(change) > threshold))]


def interpolate_torsion_jumps(path, topology, *, threshold=np.radians(30), max_angle_step=np.radians(15)):
    """Fill in discrete dihedral jumps in an (N, N_ATOMS, 3) path with new images.

    For each pair of neighbouring images where some dihedral changes by more
    than `threshold` (as torsion_jumps finds), inserts enough images between
    them that no jumping dihedral changes by more than `max_angle_step` from
    one image to the next. In the new images every atom is interpolated
    linearly, except that each jumping rotor (the smaller of the two groups
    the rotating bond separates, e.g. a methyl's hydrogens) is instead rotated
    rigidly about the bond by the interpolated angle and moved with the bond's
    atom, so bond lengths stay exact (linear interpolation would shorten the
    C-H bonds of a methyl turning 50 degrees by ~10% midway). Bonds in rings
    are left to linear interpolation.

    Returns the new path, longer than `path` if anything was inserted.
    """
    path = np.asarray(path, dtype=float)
    quads = torsions(topology)
    change = (np.diff(dihedral_angles(path, quads), axis=0) + np.pi) % (2 * np.pi) - np.pi
    bonded = _bond_graph(topology)

    out = [path[0]]
    for n in range(len(path) - 1):
        A, B = path[n], path[n + 1]
        jumping = np.nonzero(np.abs(change[n]) > threshold)[0]
        rotors = {}
        for t in jumping:
            a, j, k, l = quads[t]
            if frozenset((j, k)) in rotors:
                continue
            side, other = _rotor_side(bonded, j, k), _rotor_side(bonded, k, j)
            if side is None:
                continue
            if len(other) < len(side):           # rotate the smaller group, about the same bond
                side, (j, k) = other, (k, j)
            # Rotation sign: whichever of +-change carries A's dihedral to B's
            target = dihedral_angles(B[None], quads[[t]])[0, 0]
            d = abs(change[n, t])
            def rotated(angle):
                x = A.copy()
                x[side] = rotate((A[j], A[k]), A[side], angle)
                return x
            sign = min((+1, -1), key=lambda s: abs((dihedral_angles(rotated(s * d)[None], quads[[t]])[0, 0]
                                                    - target + np.pi) % (2 * np.pi) - np.pi))
            rotors[frozenset((j, k))] = (j, k, side, sign * d)

        if rotors:
            n_new = int(np.ceil(max(abs(r[3]) for r in rotors.values()) / max_angle_step)) - 1
            for s in range(1, n_new + 1):
                f = s / (n_new + 1)
                x = (1 - f) * A + f * B
                for j, k, side, d in rotors.values():
                    x[side] = rotate((A[j], A[k]), A[side], f * d) + (x[k] - A[k])
                out.append(x)
        out.append(B)
    return np.array(out)


def initialize_path_from_rotation_direction(d1, m1, m2, filename=None):
    """Path of relaxed structures leaving minimum m1 = (phi, psi) along the
    offset d1, then going by the shortest torus path to m2: 49 images, each
    relaxed independently from the reference structure with its phi, psi
    restrained (relax_phi_psi). Writes the structures to `filename` (DCD) if
    given; returns their actual (phi, psi).

    Relaxing each image from the previous one instead (warm start) was tried
    and is worse: it drags the NME methyl along until it snaps ~40-50 degrees
    at one image, a 3-4x longer segment. Independent images, all from the same
    reference, had no dihedral jumps over 30 degrees (see torsion_jumps)."""
    # leave minimum 1 going in direction d1, leave minimum 2 going in direction d2, interpolate
    # d1, d2 should maybe be replaced by target intermediate points instead of directions to travel in?
    parts = (
        torus_shortest_path(*m1, *(m1 + d1), n=25),
        torus_shortest_path(*(m1 + d1), *m2, n=25)[1:],
    )
    angles = np.concatenate(parts)
    real_angles = []
    if filename:
        with open(filename, 'wb') as f:
            dcd = DCDFile(f, adp.topology, dt=0.001*unit.picosecond)
            for angle in angles:
                relaxed_positions = relax_phi_psi(angle[0],angle[1])
                dcd.writeModel(relaxed_positions)
                real_angles.append(get_angles(adp.topology,relaxed_positions.value_in_unit(unit.nanometer)))
    else:
        for angle in angles:
            relaxed_positions = relax_phi_psi(angle[0],angle[1])
            real_angles.append(get_angles(adp.topology,relaxed_positions.value_in_unit(unit.nanometer)))
    return real_angles

if __name__ == "__main__":
    animate_relaxation_unfixed(np.pi/2, np.pi, sys.argv[1])