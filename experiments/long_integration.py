from openmmtools.testsystems import AlanineDipeptideVacuum, AlanineDipeptideImplicit
from openmm import unit, LangevinMiddleIntegrator
from openmm.app import Simulation, DCDReporter, StateDataReporter, HBonds
import sys

from modules.alanine_dipeptide import get_angles
from modules.relax import relax_phi_psi
from modules.path_initialization import m1

start_positions = relax_phi_psi(*m1)

T = 400

adp = AlanineDipeptideImplicit(constraints=HBonds)
integrator = LangevinMiddleIntegrator(T*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)

simulation = Simulation(adp.topology, adp.system, integrator)
simulation.context.setPositions(start_positions)

class DihedralReporter(object):
    def __init__(self, file, reportInterval):
        self._out = open(file, 'w')
        self._reportInterval = reportInterval

    def describeNextReport(self, simulation):
        steps = self._reportInterval - simulation.currentStep % self._reportInterval
        return {'steps': steps, 'periodic': None, 'include': ['positions']}

    def report(self, simulation, state):
        angles = get_angles(adp.topology, state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        self._out.write(' '.join(str(a) for a in angles) + '\n')

    def __del__(self):
        self._out.close()
        

print("minimizing energy...")
simulation.minimizeEnergy(maxIterations=1000)
simulation.context.setVelocitiesToTemperature(T*unit.kelvin)

name = sys.argv[1]
print(name)

simulation.reporters.append(DCDReporter(f'outputs/{name}.dcd', 100))
simulation.reporters.append(DihedralReporter(f'outputs/dihedrals.txt', 20))
simulation.reporters.append(StateDataReporter(sys.stdout, 1000, step=True,
        potentialEnergy=True, temperature=True))

simulation.step(int(sys.argv[2]))


if __name__ == "__main__" and "--plot" in sys.argv:
    import matplotlib.pyplot as plt
    import numpy as np
    from modules.path_initialization import add_nan_breaks

    angles = np.loadtxt('outputs/dihedrals.txt')
    Z = np.loadtxt('Z.txt')
    lin = np.linspace(-np.pi,np.pi,50)
    X,Y = np.meshgrid(lin,lin)
    plt.contourf(X,Y,Z,levels=40)
    a = add_nan_breaks(angles)
    plt.plot(a[:,0],a[:,1])
    plt.show()
