from openmm import unit, LangevinMiddleIntegrator
from openmm.app import Simulation, DCDFile, StateDataReporter, HBonds
import numpy as np
import sys

from modules.alanine_dipeptide import get_angles, ADPTestSystem, Z_FILE, OUTPUT_DIR, SOLVENT
from modules.relax import relax_phi_psi

# State definitions in (phi, psi), radians: discs around the local minima of the
# solvent's free-energy surface (Z_FILE, kJ/mol).
if SOLVENT == "implicit":
    C7_ax = np.array([ 0.83, -2.12])
    C7_eq = np.array([-1.09,  2.50])
    # RADIUS keeps each disc within ~2 kT of its minimum at 400 K.
    EQ_CENTERS = np.array([[-2.50, 2.76], [-1.09, 2.50], [-1.09, -0.83], [-2.50, -1.22]])
    AX_CENTERS = np.array([[0.83, -2.12], [0.71, 1.09]])   # C7_ax and alpha_L
    RADIUS = 0.4
else:  # vacuum: one minimum per basin
    C7_ax = np.array([ 1.09, -1.09])
    C7_eq = np.array([-1.34639685,  1.34639685])
    # RADIUS keeps each disc within ~12-15 kJ/mol (~4-5 kT at 350 K) of its minimum.
    EQ_CENTERS = np.array([C7_eq])
    AX_CENTERS = np.array([C7_ax])
    RADIUS = 1

def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi

def classify(phi, psi):
    for name, centers in (('eq', EQ_CENTERS), ('ax', AX_CENTERS)):
        if np.any(np.linalg.norm(wrap(np.array([phi, psi]) - centers), axis=1) < RADIUS):
            return name
    return None

start_positions = relax_phi_psi(*C7_ax)

T = 450

adp = ADPTestSystem(constraints=HBonds)
integrator = LangevinMiddleIntegrator(T*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)

simulation = Simulation(adp.topology, adp.system, integrator)
simulation.context.setPositions(start_positions)

class TransitionPathReporter(object):
    """Saves only the trajectory segments that leave one set and reach the other.
    Each saved path starts at the last frame in the origin set and ends at the first frame in the target set."""
    def __init__(self, name, reportInterval):
        self._dcd_file = open(f'{OUTPUT_DIR}/{name}_transitions.dcd', 'wb')
        self._dcd = DCDFile(self._dcd_file, adp.topology, integrator.getStepSize() * reportInterval)
        self._txt = open(f'{OUTPUT_DIR}/{name}_transitions.txt', 'w')
        self._txt.write('# path_index direction step phi psi\n')
        self._reportInterval = reportInterval
        self._last_set = None
        self._buffer = []
        self._n_paths = 0

    def describeNextReport(self, simulation):
        steps = self._reportInterval - simulation.currentStep % self._reportInterval
        return {'steps': steps, 'periodic': None, 'include': ['positions']}

    def report(self, simulation, state):
        positions = state.getPositions(asNumpy=True)
        phi, psi = get_angles(adp.topology, positions.value_in_unit(unit.nanometer))
        frame = (simulation.currentStep, phi, psi, positions)
        s = classify(phi, psi)

        if s is None:
            if self._last_set is not None:
                self._buffer.append(frame)
            return

        if self._last_set is not None and s != self._last_set:
            self._write_path(self._buffer + [frame], f'{self._last_set}->{s}')
        self._last_set = s
        self._buffer = [frame]

    def _write_path(self, frames, direction):
        for step, phi, psi, positions in frames:
            self._dcd.writeModel(positions)
            self._txt.write(f'{self._n_paths} {direction} {step} {phi} {psi}\n')
        self._dcd_file.flush()
        self._txt.flush()
        print(f'transition path {self._n_paths}: {direction}, {len(frames)} frames, ending at step {frames[-1][0]}')
        self._n_paths += 1

    def __del__(self):
        self._dcd_file.close()
        self._txt.close()


print("minimizing energy...")
simulation.minimizeEnergy(maxIterations=1000)
simulation.context.setVelocitiesToTemperature(T*unit.kelvin)



def plot_long_path(name):
    import matplotlib.pyplot as plt
    from modules.path_initialization import add_nan_breaks
    from matplotlib.patches import Circle

    data = np.loadtxt(f'{OUTPUT_DIR}/{name}_transitions.txt', usecols=(0, 3, 4))
    Z = np.loadtxt(Z_FILE)
    lin = np.linspace(-np.pi,np.pi,50)
    X,Y = np.meshgrid(lin,lin)
    plt.contourf(X,Y,Z,levels=40)
    for centers, color in ((EQ_CENTERS, 'w'), (AX_CENTERS, 'r')):
        for c in centers:
            plt.gca().add_patch(Circle(c, RADIUS, fill=False, color=color))
    for i in np.unique(data[:, 0]):
        a = add_nan_breaks(data[data[:, 0] == i, 1:])
        plt.plot(a[:,0],a[:,1])
    plt.show()

if __name__ == "__main__" and "--plot" in sys.argv:
    name = sys.argv[1]
    print(name)

    n_steps = int(float(sys.argv[2]))  # accepts e.g. 5e8

    simulation.reporters.append(TransitionPathReporter(name, 20))
    simulation.reporters.append(StateDataReporter(sys.stdout, 1_000_000, step=True,
            potentialEnergy=True, temperature=True, progress=True, remainingTime=True, totalSteps=n_steps))

    simulation.step(n_steps)
    plot_long_path(name)
