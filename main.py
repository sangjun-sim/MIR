"""Run collinear symmetry analysis using POSCAR and INCAR in the current directory."""
import itertools

import numpy as np

import io_vasp
from build_cell import build_reference_cell
from little_coreps import decompose, little_group_coreps, site_permutation_rep


def kpoints(ref):
    pts = {f"({a:g},{b:g},{c:g})": np.array([a, b, c], float)
           for a, b, c in itertools.product([0, 0.5], repeat=3)}

    if 143 <= ref.number <= 194:
        pts["K"] = np.array([1 / 3, 1 / 3, 0])
        pts["H"] = np.array([1 / 3, 1 / 3, 0.5])

    return pts


def sector_coreps(ref, k, sites, lg):
    P = site_permutation_rep(ref, k, sites, lg.ops)
    _, mult = decompose(np.trace(P, axis1=1, axis2=2), lg)

    return [(c.kind, c.dim) for c, m in zip(lg.coreps, mult) for _ in range(m)]


def main():
    magmom = io_vasp.read_incar_magmom("INCAR")
    structure = io_vasp.read_structure("POSCAR", magmom)
    ref = build_reference_cell(*structure, symprec=1e-4)
    up, down = ref.sites(+1), ref.sites(-1)

    print(f"H = {ref.international} (No. {ref.number}), {len(up)} up / {len(down)} down sites")
    print("k-point        coreps (type, dimension)")

    for label, k in kpoints(ref).items():
        lg = little_group_coreps(ref, k)
        line = f"{label:13s}  up: {sector_coreps(ref, k, up, lg)}"
        if len(down):
            line += f"  down: {sector_coreps(ref, k, down, lg)}"
        print(line)


if __name__ == "__main__":
    main()
