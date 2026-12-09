import numpy as np
from openmm import unit
from openmm.app import DCDFile, PDBFile
from openmmtools.testsystems import AlanineDipeptideImplicit
from Bio.PDB.vectors import calc_dihedral, Vector

from modules.alanine_dipeptide import rotate, get_rotation_axes, get_atom_index, get_angles, ADPpotential


adp = AlanineDipeptideImplicit()
xyz0 = np.asarray(adp.positions.value_in_unit(unit.nanometer))

phi_axis, psi_axis = get_rotation_axes(adp.topology, xyz0)

CA_ind = get_atom_index(adp.topology.atoms(),'ALA','CA')
N_ind = get_atom_index(adp.topology.atoms(),'ALA','N')
C_ind = get_atom_index(adp.topology.atoms(),'ALA','C')

# added: animation
with open("outputs/phi.dcd", "wb") as f:
    dcd = DCDFile(f, adp.topology, dt=1*unit.femtosecond)
    for angle in np.linspace(0, 2*np.pi, 72, endpoint=False):
        xyz = xyz0.copy()
        xyz[:CA_ind] = rotate(phi_axis, xyz0[:CA_ind], angle)  # atoms after CA are on the CA side of N-CA
        xyz[C_ind:] = rotate(psi_axis, xyz0[C_ind:], -angle)  # before C are on the CA side of N-CA

        print(f"molecular energy: {ADPpotential(xyz)}")

        dcd.writeModel(xyz * unit.nanometer)

with open("outputs/phi.pdb", "w") as f:
    PDBFile.writeFile(adp.topology, xyz0 * unit.nanometer, f)