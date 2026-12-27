#Still Claude coded

import sys
import copy
import numpy as np
from openmm.app import DCDFile
from openmm import (CustomExternalForce, CustomTorsionForce, unit, Context, LangevinMiddleIntegrator,
                    LocalEnergyMinimizer, MinimizationReporter)

from modules.alanine_dipeptide import (context, topology, xyz0, get_atom_index,
                                       rotate_positions_phi_psi)
from modules.constants import FRICTION_COEFFICIENT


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
    """Energy minimizer with harmonic restraints on a fixed set of dihedrals.

    dihedrals : list of 4-tuples of atom indices, chosen at construction (the
        number of restrained torsions can't change once the Context exists).
    k : restraint stiffness, kJ/mol/rad^2.

    Restraining only the dihedrals, rather than pinning the Cartesian
    positions of their atoms, leaves bond lengths and angles free to relax.

    Minimization runs in two stages. Starting structures can have severe
    clashes (rigid rotations near phi = psi = 0 put the ACE carbonyl on the
    NME amide), and with only the dihedrals restrained the minimizer's first
    steps then twist peptide bonds or tear bonds apart. So stage 1 also pins
    every heavy atom (and the dihedrals' atoms) in place (k_pin, kJ/mol/nm^2)
    to clear clashes by moving hydrogens only; stage 2 releases the pins.
    Pinning only the dihedrals' atoms is not enough: the unpinned methyls
    still let peptide bonds (omega) twist.
    """
    def __init__(self, base_context, topology, dihedrals, k=1e5, k_pin=1e6,
                 temperature=310*unit.kelvin):
        self.topology = topology
        self.k = k
        self.k_pin = k_pin

        system = copy.deepcopy(base_context.getSystem())

        self.pinned = sorted({a.index for a in topology.atoms() if a.element.symbol != "H"}
                             | {i for atoms in dihedrals for i in atoms})
        self.pins = CustomExternalForce("0.5*k_pin*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        self.pins.addGlobalParameter("k_pin", 0.0)
        for name in ("x0", "y0", "z0"):
            self.pins.addPerParticleParameter(name)
        for i in self.pinned:
            self.pins.addParticle(i, [0.0, 0.0, 0.0])
        system.addForce(self.pins)

        # Periodic distance from theta0, so the restraint is continuous across +-pi
        self.restraint = CustomTorsionForce(
            "0.5*k*dtheta^2; dtheta = min(d, 2*pi - d); d = abs(theta - theta0); pi = 3.141592653589793"
        )
        self.restraint.addPerTorsionParameter("k")
        self.restraint.addPerTorsionParameter("theta0")
        for atoms in dihedrals:
            self.restraint.addTorsion(*atoms, [0.0, 0.0])  # inactive
        system.addForce(self.restraint)

        #TODO: switch for cheaper one?
        integrator = LangevinMiddleIntegrator(temperature, FRICTION_COEFFICIENT, 0.002*unit.picoseconds)
        self.context = Context(system, integrator, base_context.getPlatform())

    def relax(self, xyz, angles, *, filename=None,
              tolerance=10, max_iterations=1000, interval=10):
        """Minimize from xyz with each dihedral restrained to its angle in
        `angles` (radians, same order as the constructor's dihedrals)."""
        pos = _to_nm(xyz)

        for i, theta0 in enumerate(angles):
            atoms = self.restraint.getTorsionParameters(i)[:4]
            self.restraint.setTorsionParameters(i, *atoms, [self.k, theta0])
        self.restraint.updateParametersInContext(self.context)

        for j, i in enumerate(self.pinned):
            self.pins.setParticleParameters(j, i, pos[i])
        self.pins.updateParametersInContext(self.context)

        self.context.setPositions(pos * unit.nanometer)

        def minimize(reporter=None):
            self.context.setParameter("k_pin", self.k_pin)   # stage 1: clear clashes
            LocalEnergyMinimizer.minimize(self.context, tolerance, max_iterations, reporter)
            self.context.setParameter("k_pin", 0.0)          # stage 2: dihedrals only
            LocalEnergyMinimizer.minimize(self.context, tolerance, max_iterations, reporter)

        if filename:
            with open(filename, 'wb') as f:
                dcd = DCDFile(f, self.topology, dt=0.001*unit.picosecond)
                minimize(DCDMinimizationReporter(dcd, interval=interval))
        else:
            minimize()

        return self.context.getState(getPositions=True).getPositions()


def _to_nm(xyz):
    if unit.is_quantity(xyz):
        xyz = xyz.value_in_unit(unit.nanometer)
    return np.asarray(xyz, dtype=float)


C_ACE  = get_atom_index(topology.atoms(), 'ACE', 'C')
N_ALA  = get_atom_index(topology.atoms(), 'ALA', 'N')
CA_ALA = get_atom_index(topology.atoms(), 'ALA', 'CA')
C_ALA  = get_atom_index(topology.atoms(), 'ALA', 'C')
N_NME  = get_atom_index(topology.atoms(), 'NME', 'N')

PHI_PSI_DIHEDRALS = [(C_ACE, N_ALA, CA_ALA, C_ALA), (N_ALA, CA_ALA, C_ALA, N_NME)]

relaxer = Relaxer(context, topology, PHI_PSI_DIHEDRALS)   # built once, reused for every call


def relax_phi_psi(phi, psi, *, filename=None):
    xyz = rotate_positions_phi_psi(phi,psi,xyz0, topology)

    return relaxer.relax(xyz, [phi, psi], filename=filename)


def minimize_from_phi_psi(phi, psi, *, tolerance=0.1, max_iterations=0):
    """A local energy minimum of the full system, with nothing restrained, reached
    from relax_phi_psi(phi, psi). tolerance is OpenMM's, in kJ/mol/nm (the RMS
    force at which minimization stops); max_iterations 0 means until converged.
    Returns positions as a Quantity. The minimum's phi, psi can be far from the
    requested ones: those only choose the starting basin."""
    context.setPositions(relax_phi_psi(phi, psi))
    LocalEnergyMinimizer.minimize(context, tolerance, max_iterations)
    return context.getState(getPositions=True).getPositions(asNumpy=True)


if __name__ == "__main__":
    relax_phi_psi(np.pi, np.pi, filename=sys.argv[1] if len(sys.argv) > 1 else None)