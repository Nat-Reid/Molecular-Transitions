#Still Claude coded

import sys
import copy
import numpy as np
from openmm.app import DCDFile
from openmm import (CustomExternalForce, unit, Context, LangevinMiddleIntegrator,
                    LocalEnergyMinimizer, MinimizationReporter)

from modules.alanine_dipeptide import (context, topology, xyz0, get_atom_index,
                                       rotate, get_rotation_axes)


class DCDMinimizationReporter(MinimizationReporter):
    def __init__(self, dcd, interval=1, fixed_positions=None):
        super().__init__()
        self.dcd = dcd
        self.interval = interval
        self.count = 0
        # self.fixed_positions = fixed_positions

    def report(self, iteration, x, grad, *args):
        if self.count % self.interval == 0:
            pos = np.asarray(x).reshape(-1, 3) * unit.nanometer
            # if self.fixed_positions:
            #     pass
            self.dcd.writeModel(pos)
        self.count += 1
        return False

class Relaxer:
    def __init__(self, base_context, topology, k=1e6, temperature=310*unit.kelvin):
        self.topology = topology
        self.k = k
        self.n = base_context.getSystem().getNumParticles()

        system = copy.deepcopy(base_context.getSystem())
        self.restraint = CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        for name in ("k", "x0", "y0", "z0"):
            self.restraint.addPerParticleParameter(name)
        for i in range(self.n):
            self.restraint.addParticle(i, [0.0, 0.0, 0.0, 0.0])  # inactive
        system.addForce(self.restraint)

        #TODO: switch for cheaper one?
        integrator = LangevinMiddleIntegrator(temperature, 1/unit.picosecond, 0.002*unit.picoseconds)
        self.context = Context(system, integrator)

    def relax(self, xyz, fixed_indices, filename=None,
              tolerance=10, max_iterations=1000, interval=10):
        pos = _to_nm(xyz)
        fixed = set(fixed_indices)

        for i in range(self.n):
            if i in fixed:
                self.restraint.setParticleParameters(i, i, [self.k, *pos[i]])
            else:
                self.restraint.setParticleParameters(i, i, [0.0, 0.0, 0.0, 0.0])
        self.restraint.updateParametersInContext(self.context)

        self.context.setPositions(pos * unit.nanometer)

        if filename:
            with open(filename, 'wb') as f:
                dcd = DCDFile(f, self.topology, dt=0.001*unit.picosecond)
                reporter = DCDMinimizationReporter(dcd, interval=interval)
                LocalEnergyMinimizer.minimize(self.context, tolerance, max_iterations, reporter)
        else:
            LocalEnergyMinimizer.minimize(self.context, tolerance, max_iterations)

        return self.context.getState(getPositions=True).getPositions()


def _to_nm(xyz):
    if unit.is_quantity(xyz):
        xyz = xyz.value_in_unit(unit.nanometer)
    return np.asarray(xyz, dtype=float)


relaxer = Relaxer(context, topology)   # built once, reused for every call


def relax_phi_psi(phi, psi, filename=None):
    C_ACE  = get_atom_index(topology.atoms(), 'ACE', 'C')
    N_ALA  = get_atom_index(topology.atoms(), 'ALA', 'N')
    CA_ALA = get_atom_index(topology.atoms(), 'ALA', 'CA')
    C_ALA  = get_atom_index(topology.atoms(), 'ALA', 'C')
    N_NME  = get_atom_index(topology.atoms(), 'NME', 'N')

    phi_axis, psi_axis = get_rotation_axes(topology, xyz0)

    xyz = xyz0.copy()
    xyz[:CA_ALA] = rotate(phi_axis, xyz0[:CA_ALA], phi)
    xyz[C_ALA:]  = rotate(psi_axis, xyz0[C_ALA:], psi)

    return relaxer.relax(xyz, [C_ACE, N_ALA, CA_ALA, C_ALA, N_NME], filename)


if __name__ == "__main__":
    relax_phi_psi(np.pi, np.pi, sys.argv[1] if len(sys.argv) > 1 else None)