"""Validation of little-group coreps on the honeycomb Neel antiferromagnet (+ P31' negative control).

Run:  python3 test_honeycomb_neel.py
"""

import itertools

import numpy as np

from build_cell import ReferenceCell, build_reference_cell
from little_coreps import decompose, little_group_coreps, site_permutation_rep
from utils import _compose, _locate, _phase

np.set_printoptions(precision=4, suppress=True)


def honeycomb_neel():
    a1, a2 = np.array([1.0, 0, 0]), np.array([0.5, np.sqrt(3) / 2, 0])
    lattice = np.array([a1, a2, [0, 0, 10.0]])
    positions = [[1 / 3, 1 / 3, 0], [2 / 3, 2 / 3, 0]]
    species = [1, 1]
    magmoms = [[0, 0, 1.0], [0, 0, -1.0]]
    return build_reference_cell(lattice, positions, species, magmoms)


def rotation_order(r):
    m = np.eye(3, dtype=int)
    for n in range(1, 7):
        m = m @ r
        if np.array_equal(m, np.eye(3, dtype=int)):
            return n
    raise RuntimeError


def check_homomorphism(ref, k, sites, lg):
    """P(g1) P(g2) = e^{-2 pi i k.L} P(g12) with g1 g2 = {E|L} g12, over the little group."""
    P = site_permutation_rep(ref, k, sites, lg.ops)
    pos = {g: p for p, g in enumerate(lg.ops)}
    for g1, g2 in itertools.product(lg.ops, repeat=2):
        op = _compose((ref.rotations[g1], ref.translations[g1]),
                      (ref.rotations[g2], ref.translations[g2]))
        g12, L = _locate(op, ref.rotations, ref.translations, lg.ops)
        lhs = P[pos[g1]] @ P[pos[g2]]
        rhs = _phase(k, L) * P[pos[g12]]
        assert np.allclose(lhs, rhs), (g1, g2)
    return P


def brute_force_character(ref, k, sites, g, N):
    """<phi_k| O_g |phi_k> / <phi_k|phi_k> on an N x N in-plane supercell, built explicitly."""
    k = np.asarray(k)
    tau = ref.positions[sites]
    grid = [np.array([i, j, 0]) for i in range(N) for j in range(N)]
    labels = [(s, tuple(L)) for s in range(len(sites)) for L in grid]
    index = {lab: n for n, lab in enumerate(labels)}
    phi = np.array([np.exp(2j * np.pi * k @ (L + tau[s])) for s, L in
                    [(s, np.array(L)) for s, L in labels]])
    r, t = ref.rotations[g], ref.translations[g]
    out = np.zeros_like(phi)
    for n, (s, L) in enumerate(labels):
        image = r @ (np.array(L) + tau[s]) + t
        for s2 in range(len(sites)):
            d = image - tau[s2]
            if np.allclose(d, np.rint(d), atol=1e-6):
                L2 = np.rint(d).astype(int)
                L2[:2] %= N
                out[index[(s2, tuple(L2))]] += phi[n]   # O_g |r> = |g r>
                break
        else:
            raise RuntimeError("image not found")
    return np.vdot(phi, out) / np.vdot(phi, phi)


def main():
    ref = honeycomb_neel()
    print(f"H = {ref.international} (No. {ref.number})")
    assert ref.number == 187, "expected P-6m2"
    up, dn = ref.sites(+1), ref.sites(-1)
    print("up site tau =", ref.positions[up], " down site tau =", ref.positions[dn])

    kpts = {"GM": [0, 0, 0], "K": [1 / 3, 1 / 3, 0], "M": [0.5, 0, 0]}
    for name, k in kpts.items():
        k = np.array(k, float)
        lg = little_group_coreps(ref, k)
        print(f"\n[{name}] k = {k}  |G0k| = {len(lg.ops)}  "
              f"#antiunitary = {len(lg.anti_ops)}  Herring W = {lg.herring}")
        print("   coreps:", [(c.irreps, c.kind, c.dim) for c in lg.coreps])

        for label, sites in (("up", up), ("down", dn)):
            P = check_homomorphism(ref, k, sites, lg)
            chi = np.trace(P, axis1=1, axis2=2)
            n_ir, m_co = decompose(chi, lg)
            for p, g in enumerate(lg.ops):
                bf = brute_force_character(ref, k, sites, g, N=6)
                assert np.isclose(bf, chi[p], atol=1e-8), (name, label, g, bf, chi[p])
            c3 = [p for p, g in enumerate(lg.ops)
                  if rotation_order(ref.rotations[g]) == 3 and np.linalg.det(ref.rotations[g]) > 0]
            c3_txt = f"chi(C3) = {np.round(chi[c3[0]], 4)}" if c3 else ""
            print(f"   {label:4s}: irrep mult = {n_ir}  corep mult = {m_co}  {c3_txt}")

    # Negative control: P3 1' at K (no op maps K -> -K, so complex irreps must stay 1D)
    C3 = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]])
    p3 = ReferenceCell(
        lattice=np.eye(3), positions=np.zeros((0, 3)), species=np.zeros(0, int),
        spin_sign=np.zeros(0, int),
        rotations=np.array([np.eye(3, dtype=int), C3, C3 @ C3]), translations=np.zeros((3, 3)),
        number=143, international="P3", spin_axis=None)
    lg_k = little_group_coreps(p3, [1 / 3, 1 / 3, 0])
    lg_g = little_group_coreps(p3, [0, 0, 0])
    dims_k, dims_g = [c.dim for c in lg_k.coreps], sorted(c.dim for c in lg_g.coreps)
    print(f"\n[P31' control] K corep dims = {dims_k} (expect [1,1,1]); "
          f"GM corep dims = {dims_g} (expect [1,2])")
    assert dims_k == [1, 1, 1] and dims_g == [1, 2]
    print("\nall checks passed")


if __name__ == "__main__":
    main()
