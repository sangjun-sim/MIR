"""Run the group layer on POSCAR + MAGMOM inputs.

For each input: H, and at each TRIM (plus K for hexagonal H) the coreps carried by the
magnetic-site Bloch sums of each spin sector. For ferromagnets the predicted degeneracies
are cross-checked against an FM Heisenberg LSWT with random distance-dependent J.

Run:  python3 test_real_inputs.py
"""

import os

import numpy as np

from main import kpoints, sector_coreps
import io_vasp
from build_cell import build_reference_cell
from little_coreps import little_group_coreps
from fm_lswt_check import degeneracies, fm_bands

HERE = os.path.dirname(os.path.abspath(__file__))
EXPECT_H = {"honeycomb_neel": 187, "MnF2": 65, "CoS2": 205, "P212121_FM": 19}


def run(name):
    d = os.path.join(HERE, "inputs", name)
    lat, pos, spc, mag = io_vasp.read_structure(os.path.join(d, "POSCAR"),
                                                open(os.path.join(d, "MAGMOM")).read())
    ref = build_reference_cell(lat, pos, spc, mag, symprec=1e-4)
    up, dn = ref.sites(+1), ref.sites(-1)
    kind = "FM" if len(dn) == 0 else "AFM/FiM"
    print(f"\n=== {name}: H = {ref.international} (No. {ref.number}), {kind}, "
          f"{len(up)} up / {len(dn)} down sites in reference cell")
    assert ref.number == EXPECT_H[name], f"expected No. {EXPECT_H[name]}"
    rng_seed = 11
    for label, k in kpoints(ref).items():
        lg = little_group_coreps(ref, k)
        line = f"  {label:13s} |G0k|={len(lg.ops):2d}  up: {sector_coreps(ref, k, up, lg)}"
        if len(dn):
            line += f"  down: {sector_coreps(ref, k, dn, lg)}"
        else:
            pred = sorted(dim for _, dim in sector_coreps(ref, k, up, lg))
            e = fm_bands(ref.lattice, ref.positions[up], k, np.random.default_rng(rng_seed), rcut=8.0)
            lswt = sorted(degeneracies(e))
            assert pred == lswt, (name, label, pred, lswt)
            line += "  [LSWT degeneracy matches]"
        print(line)


if __name__ == "__main__":
    for name in EXPECT_H:
        run(name)
    print("\nall checks passed")
