"""
Preconditioners for path minimizers, passed to Potential(preconditioner=...).

A preconditioner is a callable (x_, v_) -> P(x)^-1 v, with x_ and v_ of shape
(d, ...) like everything else in Potential.

Gauss-Newton preconditioner for molecules
-----------------------------------------
P(x) = B(x)^T K B(x) + shift * I, where the rows of B are the gradients of the
bond lengths, bond angles and improper torsions with respect to the Cartesian
coordinates (the Wilson B matrix) and K holds their force constants from the
OpenMM system. Since OpenMM's harmonic terms are 0.5 * k * (q - q0)^2, B^T K B
is the Gauss-Newton approximation of their Hessian: it captures the stiff
bonded modes and is positive semi-definite. The shift makes P positive definite
and sets the step scale for everything else (proper torsions, nonbonded, rigid
motion). Bonds removed by constraints are not in HarmonicBondForce, so they are
(correctly) not in P either, since the potential doesn't see them.

Improper torsions (the PeriodicTorsionForce terms whose atoms are not a bonded
chain) keep carbonyl and amide groups planar. Bonds and angles barely change
when such a group pyramidalizes, so without impropers in B those out-of-plane
modes are the stiffest preconditioned ones. An improper's energy is
k * (1 + cos(n * phi - phi0)), whose curvature at its minimum is k * n^2, used
as its force constant.

Proper torsions are left out on purpose: they are the soft modes path
minimization has to move along, and their curvature changes sign.

Simplified from Makri, Ortner & Kermode, J. Chem. Phys. 150, 094109 (2019),
doi:10.1063/1.5064465
"""
import numpy as np
from openmm import unit, HarmonicBondForce, HarmonicAngleForce, PeriodicTorsionForce

# Tuned for alanine dipeptide (implicit solvent, unconstrained) at a relaxed
# minimum with phi, psi = 1.09, -1.09: the condition number of P^-1 H is ~38 at
# 3e2 (70 at 1e2, 44 at 1e3, 66 at 3e3; ~620 without the impropers). With 3e2
# the stiffest preconditioned mode is ~23, so steps up to dt ~ 0.08 are stable
# (dt * 23 < 2), and the softest modes move ~3x faster than with 1e3.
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


def _improper_terms(system):
    """Index and force-constant (k * n^2, kJ/mol/rad^2) arrays for the system's
    improper torsions: PeriodicTorsionForce terms whose atoms i-j-k-l are not a
    chain of bonds (constrained bonds count as bonds)."""
    bonded = {frozenset((i, j)) for i, j in
              (system.getConstraintParameters(n)[:2] for n in range(system.getNumConstraints()))}
    for force in system.getForces():
        if isinstance(force, HarmonicBondForce):
            bonded |= {frozenset(force.getBondParameters(n)[:2]) for n in range(force.getNumBonds())}
    impropers = []
    for force in system.getForces():
        if isinstance(force, PeriodicTorsionForce):
            for n in range(force.getNumTorsions()):
                i, j, k, l, periodicity, _, kt = force.getTorsionParameters(n)
                if not all(frozenset(p) in bonded for p in ((i, j), (j, k), (k, l))):
                    impropers.append((i, j, k, l, kt.value_in_unit(unit.kilojoule_per_mole) * periodicity**2))
    impropers = np.array(impropers).reshape(-1, 5)
    return impropers[:, :4].astype(int), impropers[:, 4]


class GaussNewtonPreconditioner:
    """Gauss-Newton preconditioner built from an OpenMM system's bonds, angles
    and improper torsions.

    Called as (x_, v_) -> P(x)^-1 v, where x_ and v_ have shape
    (3 * n_atoms, ...): flattened atom-major positions (x0, y0, z0, x1, ...) in
    nm, with any trailing batch axes (e.g. the images of a path).
    """

    def __init__(self, system, *, shift=DEFAULT_SHIFT):
        self.n_atoms = system.getNumParticles()
        self.shift = shift
        self.bond_idx, bond_k, self.angle_idx, angle_k = _harmonic_terms(system)
        self.improper_idx, improper_k = _improper_terms(system)
        self.k = np.concatenate([bond_k, angle_k, improper_k])

    def wilson_B(self, snapshots):
        """(M, n_atoms, 3) -> (M, n_bonds + n_angles + n_impropers, 3 * n_atoms):
        gradients of each bond length, bond angle and improper torsion with
        respect to the Cartesian coordinates."""
        M = len(snapshots)
        n_b, n_a, n_i = len(self.bond_idx), len(self.angle_idx), len(self.improper_idx)
        B = np.zeros((M, n_b + n_a + n_i, self.n_atoms, 3))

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

        # Torsion i-j-k-l (Blondel & Karplus, J. Comput. Chem. 17, 1132 (1996)),
        # with b1 = xj - xi, b2 = xk - xj, b3 = xl - xk, m = b1 x b2, n = b2 x b3
        i, j, k, l = self.improper_idx.T
        rows = n_b + n_a + np.arange(n_i)
        b1 = snapshots[:, j] - snapshots[:, i]
        b2 = snapshots[:, k] - snapshots[:, j]
        b3 = snapshots[:, l] - snapshots[:, k]
        m, n = np.cross(b1, b2), np.cross(b2, b3)
        r2 = np.linalg.norm(b2, axis=-1, keepdims=True)
        grad_i = -r2 * m / np.maximum(np.sum(m * m, axis=-1, keepdims=True), 1e-12)
        grad_l = r2 * n / np.maximum(np.sum(n * n, axis=-1, keepdims=True), 1e-12)
        f1 = np.sum(b1 * b2, axis=-1, keepdims=True) / r2**2
        f3 = np.sum(b3 * b2, axis=-1, keepdims=True) / r2**2
        B[:, rows, i] = grad_i
        B[:, rows, j] = f3 * grad_l - (1 + f1) * grad_i
        B[:, rows, k] = f1 * grad_i - (1 + f3) * grad_l
        B[:, rows, l] = grad_l

        return B.reshape(M, n_b + n_a + n_i, 3 * self.n_atoms)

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
