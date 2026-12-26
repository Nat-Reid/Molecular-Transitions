import os
import sys

from pathlib import Path

import mdtraj
from openmm import unit

from modules.alanine_dipeptide import adp
from modules.path_minimizers import discrete_OM_action, optimal_time_OM_action
from modules.relax_MSM import flatten_path, ADP_FULL_COORDINATE_POTENTIAL

RELAXED_PATH_DIR = os.path.join("outputs", "relaxed_paths")
INITIAL_PATH_DIR = os.path.join("outputs", "initial_paths")

# Total transition time, in ps, split evenly over the path's P segments
TOTAL_TIME = 10.0

MASSES = [adp.system.getParticleMass(i).value_in_unit(unit.dalton)
          for i in range(adp.system.getNumParticles())]


def load_path(filename):
    """DCD -> (3 * N_ATOMS, N) flattened path in nm."""
    traj = mdtraj.load_dcd(filename, top=mdtraj.Topology.from_openmm(adp.topology))
    return flatten_path(traj.xyz.astype(float))


def om_action(filename):
    path = load_path(filename)
    # dt = TOTAL_TIME / (path.shape[1] - 1)
    return optimal_time_OM_action(path, ADP_FULL_COORDINATE_POTENTIAL, MASSES)

directory = Path("outputs/relaxed_paths")

# Returns a list of Path objects
files = [f for f in directory.iterdir() if f.is_file()]

# Use .resolve() if you want guaranteed full/absolute paths
full_paths = [f.resolve() for f in directory.iterdir() if f.is_file()]

NAMES = [str(path) for path in full_paths]

if __name__ == "__main__":
    names = NAMES
    print(f"{'path':<50} {'initial':>14} {'relaxed':>14}")
    with open('outputs/om_actions.txt','w+') as file:
        for name in names:
            initial, _ = om_action(os.path.join(INITIAL_PATH_DIR, name))
            relaxed, _ = om_action(os.path.join(RELAXED_PATH_DIR, name))
            print(f"{name.removesuffix('.dcd'):<50} {initial:>14.4g} {relaxed:>14.4g}")
            file.write(f"{name.removesuffix('.dcd'):<50} {initial:>14.4g} {relaxed:>14.4g}\n")
