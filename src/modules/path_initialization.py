import sys

from modules.alanine_dipeptide import get_angles, rotate_positions_phi_psi
from openmmtools.testsystems import AlanineDipeptideVacuum

import numpy as np
from scipy.ndimage import minimum_filter
from openmm.app import DCDFile
from openmm import unit, LocalEnergyMinimizer, VerletIntegrator, Context, LangevinMiddleIntegrator
from modules.relax import DCDMinimizationReporter, relax_phi_psi
from modules.constants import FRICTION_COEFFICIENT

adp = AlanineDipeptideVacuum()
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

# def relaxed_linear_path(angles, filename=None):
#     real_angles = []
#     if filename:
#         with open(filename, 'wb') as f:
#             dcd = DCDFile(f, adp.topology, dt=0.001*unit.picosecond)
#             for angle in angles:
#                 relaxed_positions = relax_phi_psi(angle[0],angle[1])
#                 dcd.writeModel(relaxed_positions)
#                 real_angles.append(get_angles(adp.topology,relaxed_positions.value_in_unit(unit.nanometer)))
#     return real_angles

m1 = np.array([ 1.21816858, -1.34639685]) #C7_ax I think
m2 = np.array([-1.34639685,  1.34639685]) #C7_eq I think

def initialize_path_from_rotation_direction(d1, filename):
    # leave minimum 1 going in direction d1, leave minimum 2 going in direction d2, interpolate
    # d1, d2 should maybe be replaced by target intermediate points instead of directions to travel in?
    parts = (
        torus_shortest_path(*m1, *(m1 + d1)),
        torus_shortest_path(*(m1 + d1), *m2),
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
    return real_angles

if __name__ == "__main__":
    animate_relaxation_unfixed(np.pi/2, np.pi, sys.argv[1])
    # Z = np.loadtxt('Z_1.txt')
    # minima_indices = find_local_minima_scipy(Z)
    # lin = np.linspace(-np.pi,np.pi,50)
    # # Don't know why I need to flip order but I do
    # minima = np.array((lin[minima_indices[1]],lin[minima_indices[0]]))
    # paths = []
    # for _ in range(6):
    #     pass