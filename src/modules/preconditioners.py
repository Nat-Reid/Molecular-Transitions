"""
Preconditioners for path minimizers, passed to Potential(preconditioner=...).

A preconditioner is a callable (x_, v_) -> P(x)^-1 v, with x_ and v_ of shape
(d, ...) like everything else in Potential.

Gauss-Newton preconditioner for molecules
-----------------------------------------
P(x) = B(x)^T K B(x) + shift * I, where the rows of B are the gradients of the
bond lengths and bond angles with respect to the Cartesian coordinates (the
Wilson B matrix) and K holds their force constants from the OpenMM system.
Since OpenMM's harmonic terms are 0.5 * k * (q - q0)^2, B^T K B is the
Gauss-Newton approximation of their Hessian: it captures the stiff bonded modes
and is positive semi-definite. The shift makes P positive definite and sets the
step scale for everything else (torsions, nonbonded, rigid motion). Bonds
removed by constraints are not in HarmonicBondForce, so they are (correctly)
not in P either, since the potential doesn't see them.

Simplified from Makri, Ortner & Kermode, J. Chem. Phys. 150, 094109 (2019),
doi:10.1063/1.5064465
"""
import numpy as np
from openmm import unit, HarmonicBondForce, HarmonicAngleForce

# Tuned for alanine dipeptide at a relaxed C7ax geometry (unconstrained system):
# the condition number of P^-1 H is flat (~500-600) for shifts 3e2-3e3. 3e2
# keeps the stiffest preconditioned mode at ~360, so dt = 0.002 is stable
# (dt * 360 < 2) while the softest modes move ~3x faster than with 1e3.
DEFAULT_SHIFT = 3e2  # kJ/mol/nm^2


def _harmonic_terms(system):
    """Index and force-constant arrays for the system's harmonic bonds and angles."""
    bonds, angles = [], []
    for force in system.getForces():
        if isinstance(force, HarmonicBondForce):
            for n in range(force.getNumBonds()):
                i, j, _, k = force.getBondParameters(n)
                bonds.append((i, j, k.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2)))
        elif isinstance(force, HarmonicAngleForce):
            for n in range(force.getNumAngles()):
                i, j, l, _, k = force.getAngleParameters(n)
                angles.append((i, j, l, k.value_in_unit(unit.kilojoule_per_mole / unit.radian**2)))
    bonds, angles = np.array(bonds), np.array(angles)
    return (bonds[:, :2].astype(int), bonds[:, 2],
            angles[:, :3].astype(int), angles[:, 3])


class GaussNewtonPreconditioner:
    """Gauss-Newton preconditioner built from an OpenMM system's bonds and angles.

    Called as (x_, v_) -> P(x)^-1 v, where x_ and v_ have shape
    (3 * n_atoms, ...): flattened atom-major positions (x0, y0, z0, x1, ...) in
    nm, with any trailing batch axes (e.g. the images of a path).
    """

    def __init__(self, system, *, shift=DEFAULT_SHIFT):
        self.n_atoms = system.getNumParticles()
        self.shift = shift
        self.bond_idx, bond_k, self.angle_idx, angle_k = _harmonic_terms(system)
        self.k = np.concatenate([bond_k, angle_k])

    def wilson_B(self, snapshots):
        """(M, n_atoms, 3) -> (M, n_bonds + n_angles, 3 * n_atoms): gradients of
        each bond length and bond angle with respect to the Cartesian coordinates."""
        M = len(snapshots)
        n_b, n_a = len(self.bond_idx), len(self.angle_idx)
        B = np.zeros((M, n_b + n_a, self.n_atoms, 3))

        # Bond i-j: d|xi - xj| = u . (dxi - dxj)
        i, j = self.bond_idx.T
        rows = np.arange(n_b)
        d = snapshots[:, i] - snapshots[:, j]
        u = d / np.linalg.norm(d, axis=-1, keepdims=True)
        B[:, rows, i] = u
        B[:, rows, j] = -u

        # Angle i-j-l at vertex j, between a = xi - xj and b = xl - xj
        i, j, l = self.angle_idx.T
        rows = n_b + np.arange(n_a)
        a = snapshots[:, i] - snapshots[:, j]
        b = snapshots[:, l] - snapshots[:, j]
        ra = np.linalg.norm(a, axis=-1, keepdims=True)
        rb = np.linalg.norm(b, axis=-1, keepdims=True)
        a_hat, b_hat = a / ra, b / rb
        cos = np.sum(a_hat * b_hat, axis=-1, keepdims=True)
        sin = np.maximum(np.sqrt(np.maximum(1 - cos**2, 0)), 1e-8)
        grad_i = (cos * a_hat - b_hat) / (ra * sin)
        grad_l = (cos * b_hat - a_hat) / (rb * sin)
        B[:, rows, i] = grad_i
        B[:, rows, l] = grad_l
        B[:, rows, j] = -(grad_i + grad_l)

        return B.reshape(M, n_b + n_a, 3 * self.n_atoms)

    def matrix(self, snapshots):
        """(M, n_atoms, 3) -> (M, 3 * n_atoms, 3 * n_atoms) positive-definite P."""
        B = self.wilson_B(snapshots)
        # B^T K B as a batched matmul (~20x faster than the equivalent einsum)
        return np.matmul(B.transpose(0, 2, 1) * self.k, B) + self.shift * np.eye(3 * self.n_atoms)

    def __call__(self, x_, v_):
        x_ = np.asarray(x_, dtype=float)
        v_ = np.asarray(v_, dtype=float)
        batch = x_.shape[1:]
        d = 3 * self.n_atoms
        snapshots = np.moveaxis(x_, 0, -1).reshape(-1, self.n_atoms, 3)
        v = np.moveaxis(v_, 0, -1).reshape(-1, d)
        # Batched LU solve: faster here than Cholesky, since numpy has no
        # batched triangular solve (measured 1.8 ms vs 2.7-4.6 ms for 48 images)
        w = np.linalg.solve(self.matrix(snapshots), v[..., None])[..., 0]
        return np.moveaxis(w.reshape(*batch, d), -1, 0)
