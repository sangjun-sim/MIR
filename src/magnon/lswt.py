import csv
import inspect
from pathlib import Path

import numpy as np

from src.postprocess.convention import MIR, convert
from src.mft.symmetry import setup
from src.mft.run import bands_and_spins, read_parameters, run
from src.mft.j import all_bonds


def read_couplings(path, file="j.csv", convention=MIR):
    """Return {(i, j, L): J[3, 3]} in meV for every bond, both directions, {atom: S_i}, the atomic positions and the lattice."""
    call = inspect.signature(run).bind(**read_parameters(path)["reference"])
    call.apply_defaults()
    p = call.arguments
    w, *_, S = bands_and_spins(**p)
    spins, _, _, orbits = setup(w.lattice, w.positions, w.species,
                                2 * S,
                                p["rcut"],
                                p["symprec"],
                                p["min_moment"],
                                symmetry=p["symm"])
    orbits = {o.bond: o for o in orbits}

    J = {}
    with open(Path(path).parent / file, newline="") as f:
        for row in csv.DictReader(f):
            i, j, *L = (int(row[x]) for x in ("i", "j", "Lx", "Ly", "Lz"))
            x = np.array([[float(row[f"J{a}{b}"]) for b in "xyz"] for a in "xyz"])
            x = convert(x, convention, MIR, 2 * np.linalg.norm(S[[i, j]], axis=1))
            J.update(all_bonds(orbits[i, j, tuple(L)], x))
    return J, {i: S[i] for i in spins}, w.positions, w.lattice


def magnon_energies(J, S, positions, kpts):
    """Return the energies [k, n], ascending, in the unit of J."""
    atoms, n = {i: a for a, i in enumerate(S)}, len(S)
    length = np.array([np.linalg.norm(x) for x in S.values()])
    v = np.array([*S.values()]) / length[:, None]
    # u = e1 + i e2 with e1, e2, v right-handed
    e1 = np.cross(np.eye(3)[np.abs(v).argmin(axis=1)], v)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    u = e1 + 1j * np.cross(v, e1)

    # a+_k a_k, a+_k a+_-k and a_-k a+_-k
    A, B, A_minus = np.zeros((3, len(kpts), n, n), complex)
    field = np.zeros(n)

    for (i, j, L), x in J.items():
        a, b = atoms[i], atoms[j]
        phase = np.exp(2j * np.pi * kpts @ (positions[j] + L - positions[i]))
        factor = np.sqrt(length[a] * length[b]) / 2 * phase
        A[:, a, b] += factor * (u[a] @ x @ u[b].conj())
        B[:, a, b] += factor * (u[a] @ x @ u[b])
        A_minus[:, a, b] += factor * (u[a].conj() @ x @ u[b])
        field[a] += length[b] * (v[a] @ x @ v[b])
    
    C = np.diag(field)
    h = np.block([[A - C, B], [B.conj().swapaxes(1, 2), A_minus - C]])

    unstable = np.linalg.eigvalsh(h)[:, 0] < -1e-6 * np.abs(h).max()
    g = np.repeat([1, -1], n)
    energies = np.sort(np.linalg.eigvals(g[:, None] * h).real, axis=1)[:, n:]
    if unstable.any():
        print(f"WARNING: the magnetic order is not a minimum of the energy at {unstable.sum()} of {len(kpts)} "
              f"k points (first {kpts[unstable.argmax()]}); no magnon energies there")
        energies[unstable] = np.nan

    return energies
