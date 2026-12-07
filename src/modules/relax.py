# All Claude
import sys
import copy
import numpy as np
from openmm.app import DCDFile, PDBFile
from openmm import CustomExternalForce, unit, Context, LangevinMiddleIntegrator, LocalEnergyMinimizer, MinimizationReporter

from modules.alanine_dipeptide import context, topology, xyz0, get_atom_index, rotate, get_rotation_axes, get_angles

class DCDMinimizationReporter(MinimizationReporter):
    def __init__(self, dcd, interval=1):
        super().__init__()
        self.dcd = dcd
        self.interval = interval
        self.count = 0

    def report(self, iteration, x, grad, *args):
        if iteration % self.interval == 0:
            pos = np.asarray(x).reshape(-1, 3)
            # import ipdb; ipdb.set_trace()
            # print(get_angles(topology, pos))
            pos = pos  * unit.nanometer   # flattened -> (N, 3)
            self.dcd.writeModel(pos)
            self.count += 1
        return False

def relax_state(xyz, fixed_indices, filename=None):
    system_copy = copy.deepcopy(context.getSystem())

    restraint = CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    restraint.addGlobalParameter("k", k)
    for name in ("x0", "y0", "z0"):
        restraint.addPerParticleParameter(name)
    pos_nm = xyz.value_in_unit(unit.nanometer) if unit.is_quantity(xyz) else xyz
    for i in fixed_indices:
        restraint.addParticle(i, list(pos_nm[i]))
    system_copy.addForce(restraint)

    integrator = LangevinMiddleIntegrator(310*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
    new_context = Context(system_copy, integrator)
    new_context.setPositions(xyz)

    if filename:
        with open(filename, 'wb') as f:
            dcd = DCDFile(f, topology, dt=0.001*unit.picosecond)
            reporter = DCDMinimizationReporter(dcd, interval=10)
            LocalEnergyMinimizer.minimize(new_context, tolerance=10, maxIterations=1000, reporter=reporter)
    else:
        LocalEnergyMinimizer.minimize(new_context, tolerance=10, maxIterations=1000)
    return new_context.getState(getPositions=True).getPositions()

k = 1000000


def relax_phi_psi(phi,psi, filename=None):
    C_ACE = get_atom_index(topology.atoms(),'ACE','C')
    N_ALA = get_atom_index(topology.atoms(),'ALA','N')
    CA_ALA = get_atom_index(topology.atoms(),'ALA','CA')
    C_ALA = get_atom_index(topology.atoms(),'ALA','C')
    N_NME = get_atom_index(topology.atoms(),'NME','N')

    phi_axis, psi_axis = get_rotation_axes(topology, xyz0)

    
    xyz = xyz0.copy()
    xyz[:CA_ALA] = rotate(phi_axis, xyz0[:CA_ALA], phi)  # atoms after CA are on the CA side of N-CA
    xyz[C_ALA:] = rotate(psi_axis, xyz0[C_ALA:], psi)  # before C are on the CA side of N-CA


    relax_state(xyz, [C_ACE,N_ALA,CA_ALA,C_ALA,N_NME], filename)

relax_phi_psi(0 ,np.pi/2, sys.argv[1])