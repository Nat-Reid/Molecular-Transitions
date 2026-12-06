import numpy as np
from openmm import unit, Context, LangevinMiddleIntegrator
from openmm.app import DCDFile, PDBFile
from openmmtools.testsystems import AlanineDipeptideImplicit
from Bio.PDB.vectors import calc_dihedral, Vector

adp = AlanineDipeptideImplicit()
positions = np.asarray(adp.positions.value_in_unit(unit.nanometer))
topology = adp.topology
integrator = LangevinMiddleIntegrator(310*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
context = Context(adp.system, integrator)
context.setPositions(adp.positions)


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

def phi_psi_gradient(xyz, forces):
    CA_ind = get_atom_index(topology.atoms(),'ALA','CA')
    N_ind = get_atom_index(topology.atoms(),'ALA','N')
    C_ind = get_atom_index(topology.atoms(),'ALA','C')

    """xyz, forces: (N,3) arrays in nm and kJ/mol/nm. Returns (dU/dphi, dU/dpsi) in kJ/mol/rad."""
    def dU_dtheta(p0, p1, idx):
        k = (p1 - p0) / np.linalg.norm(p1 - p0)
        r = xyz[idx] - p0
        torque = np.cross(r, forces[idx]).sum(axis=0)
        return -k @ torque

    dphi = dU_dtheta(xyz[CA_ind], xyz[N_ind], slice(0, CA_ind))
    dpsi = dU_dtheta(xyz[CA_ind], xyz[C_ind], slice(C_ind, None))
    return dphi, dpsi

def U(xyz):
    context.setPositions(xyz)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

