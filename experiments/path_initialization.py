import sys

from modules.alanine_dipeptide import rotate, get_rotation_axes, get_angles, get_atom_index
from openmmtools.testsystems import AlanineDipeptideVacuum

import numpy as np
from openmm.app import DCDFile
from openmm import unit, LocalEnergyMinimizer, VerletIntegrator, Context, LangevinMiddleIntegrator
from modules.relax import DCDMinimizationReporter

adp = AlanineDipeptideVacuum()
xyz0 = np.asarray(adp.positions.value_in_unit(unit.nanometer))


CA_ind = get_atom_index(adp.topology.atoms(),'ALA','CA')
N_ind = get_atom_index(adp.topology.atoms(),'ALA','N')
C_ind = get_atom_index(adp.topology.atoms(),'ALA','C')

integrator = LangevinMiddleIntegrator(500*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
context = Context(adp.system, integrator)

def animate_relaxation_unfixed(phi,psi, filename=None, pad_length=100):
    phi_axis, psi_axis = get_rotation_axes(adp.topology, xyz0)
    initial_guess = xyz0.copy()
    initial_guess[:CA_ind] = rotate(phi_axis, xyz0[:CA_ind], phi)  # atoms after CA are on the CA side of N-CA
    initial_guess[C_ind:] = rotate(psi_axis, xyz0[C_ind:], psi)

    context.setPositions(initial_guess * unit.nanometer)

    print(get_angles(adp.topology, context.getState(positions=True).getPositions().value_in_unit(unit.nanometer)))

    if filename:
        with open(filename, 'wb') as f:
            dcd = DCDFile(f, adp.topology, dt=0.001*unit.picosecond)
            reporter = DCDMinimizationReporter(dcd, interval=10)
            LocalEnergyMinimizer.minimize(context, 1, 1000, reporter)
            for _ in range(pad_length):
                dcd.writeModel(context.getState(positions=True).getPositions())

if __name__ == "__main__":
    animate_relaxation_unfixed(np.pi/2, np.pi, sys.argv[1])