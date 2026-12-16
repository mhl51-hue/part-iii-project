'''
Fermi Hubbard model
Taking the second quantised hamiltonian, transforming it into a qubit hamiltonian and then into a sparse matrix

Produces fermihubbard_subspace(U, L)
'''
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from qiskit_nature.second_q.hamiltonians import FermiHubbardModel
from qiskit_nature.second_q.hamiltonians.lattices import (
    LineLattice,
    BoundaryCondition,
)
from qiskit_nature.second_q.problems import LatticeModelProblem
from qiskit_nature.second_q.mappers import JordanWignerMapper
from dataclasses import dataclass

'''
Number of lattice sites L
L is be even so half filling has N_up = N_dn = L/2
'''
n_sites = 2

def second_quantised_H(U, L=n_sites):
    '''
    function on strength of onsite interactions U and number of sites L
    returns fermihubbard_op, second quantised hamiltonian
    '''
    # LineLattice initialises the space in which the fermi hubbard model exists, L site open chain
    line_lattice = LineLattice(num_nodes=L, boundary_condition=BoundaryCondition.OPEN)

    '''
    Creating the fermi hubbard model
    t: interaction parameter, t = -1
    v: onsite potential, v = 0
    U: stength of onsite interaction, U = (1, 2, 4, 8)
    '''

    fermi_hubbard_model = FermiHubbardModel(
        line_lattice.uniform_parameters(
            uniform_interaction=-1,
            uniform_onsite_potential=0,
        ),
        onsite_interaction=U,
    )

    # Extracting the 2nd quantised hamiltonian from the fermi hubbard model
    fermihubbard_problem = LatticeModelProblem(fermi_hubbard_model)
    fermihubbard_op, _ = fermihubbard_problem.second_q_ops() # Fermihubbar_op is the 2nd quantised H
    return fermihubbard_op

def fermihubbardmodel(U, L=n_sites):
    '''
    returns qubit_H, JW mapped qubit hamiltonian
    '''
    fermihubbard_op = second_quantised_H(U, L) # the 2nd quantised H

    # Fermihubbard_op --JW mapping--> qubit hamiltonian --> sparse matrix
    mapper = JordanWignerMapper()
    qubit_H = mapper.map(fermihubbard_op)
    H_full = sp.csr_matrix(qubit_H.to_matrix(sparse=True))

    return qubit_H, H_full

def spin_orbitals(L):
    '''
    spin orbitals are in an interleaved order
    returns (up, dn), qubit indices of the spin up and spin down orbitals
    '''
    return tuple(range(0, 2 * L, 2)), tuple(range(1, 2 * L, 2))

def half_filling_indices(H, L, tol=1e-9):
    '''
    indices of the full 2^(2L) sparse matrix H with N_up = N_dn = L/2
    checks H conserves N_up and N_dn with the interleaved ordering
    '''
    if L % 2:
        raise ValueError(f"L={L} is odd: half filling needs N_up = N_dn = L/2, use an even number of sites")

    idx = np.arange(H.shape[0])
    up, dn = spin_orbitals(L)
    n_up = sum((idx >> j) & 1 for j in up)
    n_dn = sum((idx >> j) & 1 for j in dn)

    # [H, N] = 0 with N diagonal  <=>  H_ij (n_j - n_i) = 0 for all i, j, only non zero H_ij need checking
    H = H.tocoo()
    nonzero = np.abs(H.data) > tol
    rows, cols = H.row[nonzero], H.col[nonzero]
    for n in (n_up, n_dn):
        if np.any(n[rows] != n[cols]):
            raise ValueError("H does not conserve N_up and N_dn: check spin orbital ordering")

    return list(np.flatnonzero((n_up == L // 2) & (n_dn == L // 2)))

def neel_index(L):
    '''
    index in the full 2^(2L) space of the Neel determinant
    '''
    up, dn = spin_orbitals(L)
    return sum(1 << (dn[i] if i % 2 == 0 else up[i]) for i in range(L))

def half_filling_regime(H, L, tol=1e-9):
    '''
    slicing the full 2^(2L) matrix down to the half filled subspace
    returns H, position of the Neel determinant in the subspace, keep (full space indices)
    '''
    keep = half_filling_indices(H, L, tol)
    H = np.real(H[keep][:, keep].toarray())

    neel = keep.index(neel_index(L))
    # Neel determinant has no double occupancy -> diagonal energy = 0
    if abs(H[neel, neel]) > tol:
        raise ValueError("Neel determinant has non zero diagonal energy")

    return H, neel, keep

def spectrum_bounds(H, dense_below=512):
    '''
    lowest and highest eigenvalue of a sparse hermitian matrix
    '''
    if H.shape[0] <= dense_below:
        e = np.linalg.eigvalsh(H.toarray())
        return e[0], e[-1]
    lo = eigsh(H, k=1, which="SA", return_eigenvectors=False)[0]
    hi = eigsh(H, k=1, which="LA", return_eigenvectors=False)[0]
    return lo, hi

# class for the fermi hubbard model
@dataclass
class FermiHubbard_class:
    U: float
    L: int # number of sites
    qubit_H: object # used for alpha value
    H_full: sp.csr_matrix # full 2^(2L) x 2^(2L) matrix, sparse
    H: np.ndarray # half filled subspace Hamiltonian
    E: np.ndarray
    V: np.ndarray
    neel: int # position of the Neel determinant in the subspace
    keep: list # full space indices of the half filled subspace

    @property
    def dim_full(self):
        # dimension of the full space, 2^(2L)
        return self.H_full.shape[0]

    @property
    def neel_full(self):
        # Neel determinant in the full space
        out = np.zeros(self.dim_full)
        out[self.keep[self.neel]] = 1.0
        return out

    @property
    def ground_full(self):
        # exact ground state in the full space
        out = np.zeros(self.dim_full)
        out[self.keep] = self.V[:, 0]
        return out

    @property
    def E0(self):
        # ground state energy
        return self.E[0]

    @property
    def E1(self):
        # first excited state
        return self.E[self.E > self.E0 + 1e-8][0]

    @property
    def gap(self):
        return self.E1 - self.E0

# Calling the model and the slicing function to create the fermihubbard subspace matrix
def fermihubbard_subspace(U, L=n_sites):
    qubit_H, H_full = fermihubbardmodel(U, L)
    H, neel, keep = half_filling_regime(H_full, L)
    E, V = np.linalg.eigh(H)
    return FermiHubbard_class(U=U, L=L, qubit_H=qubit_H, H_full=H_full, H=H, E=E, V=V, neel=neel, keep=keep)

# exact theoretical groundstate energy for 2 site
def analytic_E0(U):
    return U / 2 - np.sqrt(U ** 2 / 4 + 4 * (-1) **2)
