from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from spgrep import get_spacegroup_irreps_from_primitive_symmetry
from build_cell import ReferenceCell
from utils import ATOL, _compose, _frac, _inverse, _locate, _phase


@dataclass
class Corep:
    irreps: tuple[int, ...]   # indices of unitary irreps it contains
    kind: str                 # 'a' (W=+1), 'b' (W=-1), 'c' (W=0), or '-' (no antiunitary)
    dim: int
    characters: np.ndarray    # on little-group ops, aligned with LittleGroupCoreps.ops


@dataclass
class LittleGroupCoreps:
    kpoint: np.ndarray
    ops: np.ndarray                 # indices into ref.rotations (unitary little group, coset reps)
    irreps: list[np.ndarray]        # spgrep unitary irreps, (|G_k|, d, d)
    irrep_characters: np.ndarray    # (n_irreps, |G_k|)
    herring: list[complex | None]
    partner: list[int]
    coreps: list[Corep]
    anti_ops: np.ndarray            # indices g with R^T k = -k (A g in the little group)


def little_group_coreps(ref: ReferenceCell, kpoint) -> LittleGroupCoreps:
    k = np.asarray(kpoint, float)
    rot, trn = ref.rotations, ref.translations
    irreps, ops = get_spacegroup_irreps_from_primitive_symmetry(rot, trn, k)
    ops = np.asarray(ops)
    order = len(ops)

    if sum(ir.shape[1] ** 2 for ir in irreps) != order:
        raise RuntimeError("sum of d^2 != |G_k|: incomplete irrep set")

    chars = np.array([[np.trace(m) for m in ir] for ir in irreps])
    pos_of = {idx: p for p, idx in enumerate(ops)}

    def char(alpha, op):
        idx, L = _locate(op, rot, trn, ops)
        return _phase(k, L) * chars[alpha, pos_of[idx]]

    anti = np.array([i for i, r in enumerate(rot)
                     if np.allclose(_frac(r.T @ k + k), 0, atol=ATOL)], dtype=int)

    herring, partner, coreps = [], [], []

    if len(anti) == 0:
        for a, ir in enumerate(irreps):
            herring.append(None)
            partner.append(a)
            coreps.append(Corep((a,), "-", ir.shape[1], chars[a].copy()))
        return LittleGroupCoreps(k, ops, irreps, chars, herring, partner, coreps, anti)

    if len(anti) != order:
        raise RuntimeError("antiunitary coset size != |G_k|")

    s0 = (rot[anti[0]], trn[anti[0]])
    s0_inv = _inverse(s0)
    seen = set()

    for a, ir in enumerate(irreps):
        # Herring sum: A^2 = +1 and A commutes with space ops, so (A s)^2 = s^2
        w = sum(char(a, _compose((rot[i], trn[i]), (rot[i], trn[i]))) for i in anti) / order
        w_r = np.real_if_close(w)

        if not np.isclose(w, np.rint(np.real(w)), atol=1e-6) or int(np.rint(np.real(w))) not in (-1, 0, 1):
            raise RuntimeError(f"Herring sum not in {{+1,-1,0}}: {w}")

        w_int = int(np.rint(np.real(w)))
        herring.append(w_int)

        # conjugated irrep: chi_bar(h) = chi(s0^-1 h s0)^*
        conj = np.array([np.conj(char(a, _compose(_compose(s0_inv, (rot[h], trn[h])), s0)))
                         for h in ops])
        match = [b for b in range(len(irreps)) if np.allclose(chars[b], conj, atol=1e-6)]

        if len(match) != 1:
            raise RuntimeError("partner irrep not found uniquely")

        b = match[0]
        partner.append(b)

        if (w_int == 0) == (b == a):
            raise RuntimeError("Herring sum inconsistent with partner equivalence")

        d = ir.shape[1]

        if w_int == 1:
            coreps.append(Corep((a,), "a", d, chars[a].copy()))
        elif w_int == -1:
            coreps.append(Corep((a,), "b", 2 * d, 2 * chars[a]))
        elif frozenset((a, b)) not in seen:
            seen.add(frozenset((a, b)))
            coreps.append(Corep(tuple(sorted((a, b))), "c", 2 * d, chars[a] + chars[b]))

    return LittleGroupCoreps(k, ops, irreps, chars, herring, partner, coreps, anti)


# ----------------------------------------------------------------------------
# Site permutation representation P_g(k)
# ----------------------------------------------------------------------------
def site_permutation_rep(ref: ReferenceCell, kpoint, sites, op_indices):
    """P_g(k) on Bloch sums of `sites` (indices into ref.positions).

    O_g |phi_{k,i}> = sum_j P_g(k)[j, i] |phi_{k,j}>,
    P_g(k)[j, i] = exp(2 pi i [k.tau_i - k.(R tau_i + t)]) if g tau_i = tau_j mod lattice.
    Requires each g to map `sites` onto itself and to stabilise k.
    """
    k = np.asarray(kpoint, float)
    sites = np.asarray(sites, int)
    tau = ref.positions[sites]
    n = len(sites)
    mats = np.zeros((len(op_indices), n, n), complex)

    for m, g in enumerate(op_indices):
        r, t = ref.rotations[g], ref.translations[g]

        if not np.allclose(_frac(r.T @ k - k), 0, atol=ATOL):
            raise ValueError(f"op {g} does not stabilise k")

        for i in range(n):
            image = r @ tau[i] + t
            js = [j for j in range(n) if np.allclose(_frac(image - tau[j]), 0, atol=1e-5)]

            if len(js) != 1:
                raise ValueError(f"op {g} does not map the site set onto itself")

            mats[m, js[0], i] = np.exp(2j * np.pi * (k @ tau[i] - k @ image))

    return mats


def decompose(characters, lg: LittleGroupCoreps):
    """Multiplicities of unitary irreps and of coreps; raises if not consistent."""
    chi = np.asarray(characters)
    order = len(lg.ops)
    n = lg.irrep_characters.conj() @ chi / order

    if not np.allclose(n, np.rint(n.real), atol=1e-6) or np.any(np.rint(n.real) < 0):
        raise ValueError(f"non-integer or negative irrep multiplicities: {np.round(n, 6)}")

    n = np.rint(n.real).astype(int)
    m = []

    for c in lg.coreps:
        if c.kind in ("a", "-"):
            m.append(n[c.irreps[0]])
        elif c.kind == "b":
            if n[c.irreps[0]] % 2:
                raise ValueError("type-b irrep appears an odd number of times")
            m.append(n[c.irreps[0]] // 2)
        else:
            a, b = c.irreps
            if n[a] != n[b]:
                raise ValueError("type-c partners appear with different multiplicity")
            m.append(n[a])

    return n, np.array(m)
