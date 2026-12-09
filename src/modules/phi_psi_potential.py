import numpy as np

from modules.relax import relax_phi_psi
from modules.alanine_dipeptide import xyz0, get_rotation_axes, get_atom_index, adp, ADPforces, ADPpotential
from modules.potentials import Potential

phi_axis, psi_axis = get_rotation_axes(adp.topology, xyz0)

CA_ind = get_atom_index(adp.topology.atoms(),'ALA','CA')
N_ind = get_atom_index(adp.topology.atoms(),'ALA','N')
C_ind = get_atom_index(adp.topology.atoms(),'ALA','C')

#TODO: record new angles which get nudged a little during relaxation
def phi_psi_gradient(phi,psi):
    xyz = relax_phi_psi(phi,psi)

    forces = ADPforces(xyz)

    """xyz, forces: (N,3) arrays in nm and kJ/mol/nm. Returns (dU/dphi, dU/dpsi) in kJ/mol/rad."""
    def dU_dtheta(p0, p1, idx):
        k = (p1 - p0) / np.linalg.norm(p1 - p0)
        r = xyz[idx] - p0
        torque = np.cross(r, forces[idx]).sum(axis=0)
        return -k @ torque

    dphi = dU_dtheta(xyz[CA_ind], xyz[N_ind], slice(0, CA_ind))
    dpsi = dU_dtheta(xyz[CA_ind], xyz[C_ind], slice(C_ind, None))
    return dphi, dpsi

#TODO: record new angles which get nudged a little during relaxation
def phi_psi_potential(phi,psi):
    xyz = relax_phi_psi(phi,psi)
    # import ipdb; ipdb.set_trace()

    return ADPpotential(xyz)


def _fn(x):
    x = np.asarray(x, dtype=float)
    flat = x.reshape(2, -1)
    out = [phi_psi_potential(a, b) for a, b in flat.T]
    return np.array(out).reshape(x.shape[1:])

def _grad(x):
    x = np.asarray(x, dtype=float)
    flat = x.reshape(2, -1)
    out = [phi_psi_gradient(a, b) for a, b in flat.T]      # list of (dphi, dpsi)
    return np.array(out).T.reshape(x.shape)

ADPPhiPsi = Potential(dim=2, fn=_fn, grad=_grad, check=False,
                      name="alanine dipeptide in 2 collective variables")
