import numpy as np
from openmm import unit, Context, LangevinMiddleIntegrator, Platform, State
from openmmtools.testsystems import AlanineDipeptideVacuum
from Bio.PDB.vectors import calc_dihedral, Vector

from modules.constants import FRICTION_COEFFICIENT


# No constraints: the default (HBonds) removes the X-H bond terms from the
# energy, which only makes sense if something enforces the bond lengths, as an
# integrator does. ADPpotential/ADPforces evaluate arbitrary positions, so every
# bond needs its real spring. Without constraints, Langevin dynamics with this
# system needs a timestep of ~0.5 fs (not 2 fs) to resolve X-H vibrations.
adp = AlanineDipeptideVacuum(constraints=None)
xyz0 = np.asarray(adp.positions.value_in_unit(unit.nanometer))
topology = adp.topology
integrator = LangevinMiddleIntegrator(310*unit.kelvin,  FRICTION_COEFFICIENT, 0.002*unit.picoseconds)
# Reference platform: for a 22-atom molecule, GPU (OpenCL, the default here)
# transfer overhead dominates. Energy + forces take ~11 us on Reference vs
# ~1.5 ms on OpenCL, in double precision.
context = Context(adp.system, integrator, Platform.getPlatformByName("Reference"))
context.setPositions(adp.positions)

force_unit = unit.kilojoule_per_mole / unit.nanometer


def rotate(axis, points, angle):
    p0, p1 = axis
    k = (p1 - p0) / np.linalg.norm(p1 - p0)
    p = points - p0
    return p0 + p*np.cos(angle) + np.cross(k, p)*np.sin(angle) + np.outer(p @ k, k)*(1 - np.cos(angle))

def get_atom_index(atoms,resname,name):
    return next(a.index for a in atoms
                if a.name == name and a.residue.name == resname)

def get_rotation_axes(topology, xyz):
    CA_ind = get_atom_index(topology.atoms(),'ALA','CA')
    N_ind = get_atom_index(topology.atoms(),'ALA','N')
    C_ind = get_atom_index(topology.atoms(),'ALA','C')

    return (xyz[CA_ind], xyz[N_ind]), (xyz[CA_ind], xyz[C_ind])

def get_angles(topology, xyz):
    C_ACE = get_atom_index(topology.atoms(),'ACE','C')
    N_ALA = get_atom_index(topology.atoms(),'ALA','N')
    CA_ALA = get_atom_index(topology.atoms(),'ALA','CA')
    C_ALA = get_atom_index(topology.atoms(),'ALA','C')
    N_NME = get_atom_index(topology.atoms(),'NME','N')
    
    phi_vec = [Vector(*xyz[index]) for index in [C_ACE, N_ALA, CA_ALA, C_ALA]]
    psi_vec = [Vector(*xyz[index]) for index in [N_ALA, CA_ALA, C_ALA, N_NME]]

    return calc_dihedral(*phi_vec), calc_dihedral(*psi_vec)

# now does absolute rotation with respect to dihedral angles instead of relative rotation
def rotate_positions_phi_psi(phi, psi, xyz0, topology):
    CA_ind = get_atom_index(topology.atoms(), 'ALA', 'CA')
    C_ind = get_atom_index(topology.atoms(), 'ALA', 'C')
    phi_axis, psi_axis = get_rotation_axes(topology, xyz0)

    phi0, psi0 = get_angles(topology, xyz0)   # initial angles

    xyz = xyz0.copy()
    xyz[:CA_ind] = rotate(phi_axis, xyz0[:CA_ind], phi - phi0)
    xyz[C_ind:]  = rotate(psi_axis, xyz0[C_ind:],  psi - psi0)
    return xyz


def ADPpotential(xyz):
    context.setPositions(xyz)

    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

def ADPforces(xyz):
    context.setPositions(xyz)
    return context.getState(getForces=True).getForces().value_in_unit(force_unit)

