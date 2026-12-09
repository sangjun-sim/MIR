from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import spglib
from utils import ATOL, _frac


@dataclass
class ReferenceCell:
    lattice: np.ndarray          # rows = lattice vectors
    positions: np.ndarray        # fractional
    species: np.ndarray          # original species number per site
    spin_sign: np.ndarray        # +1 / -1 / 0 (non-magnetic)
    rotations: np.ndarray        # ops of H in this cell
    translations: np.ndarray
    number: int
    international: str
    spin_axis: np.ndarray | None
    input_transformation: dict = field(default_factory=dict)

    def sites(self, sign):
        return np.where(self.spin_sign == sign)[0]


def build_reference_cell(lattice, positions, species, magmoms, symprec=1e-5, mtol=1e-3):
    """Colour magnetic sites by moment sign, standardise to a primitive cell.

    magmoms: (N, 3) Cartesian moments. Raises if the structure is not collinear.
    """
    lattice = np.asarray(lattice, float)
    positions = np.asarray(positions, float)
    species = np.asarray(species, int)
    magmoms = np.asarray(magmoms, float).reshape(len(species), 3)

    norms = np.linalg.norm(magmoms, axis=1)
    magnetic = norms > mtol

    if not magnetic.any():
        raise ValueError("no magnetic site above mtol")

    axis = magmoms[np.argmax(norms)] / norms.max()
    cross = np.linalg.norm(np.cross(magmoms[magnetic], axis), axis=1) / norms[magnetic]

    if np.any(cross > 1e-3):
        raise ValueError("non-collinear moments: this module assumes a collinear SSG")

    sign = np.where(magnetic, np.sign(magmoms @ axis), 0).astype(int)

    # colour = (species, sign) -> integer label for spglib
    keys = sorted(set(zip(species.tolist(), sign.tolist())))
    colour_of = {key: i + 1 for i, key in enumerate(keys)}
    key_of = {v: k for k, v in colour_of.items()}
    colours = np.array([colour_of[(s, m)] for s, m in zip(species, sign)])

    cell = (lattice, positions, colours)
    ds_in = spglib.get_symmetry_dataset(cell, symprec=symprec)
    std = spglib.standardize_cell(cell, to_primitive=True, no_idealize=False, symprec=symprec)
    s_lat, s_pos, s_col = std
    ds = spglib.get_symmetry_dataset((s_lat, s_pos, s_col), symprec=symprec)

    # the reference cell must be primitive for spgrep
    pure_t = [np.allclose(r, np.eye(3)) and not np.allclose(_frac(t), 0, atol=ATOL)
              for r, t in zip(ds.rotations, ds.translations)]

    if any(pure_t):
        raise RuntimeError("reference cell is not primitive")

    s_species = np.array([key_of[c][0] for c in s_col])
    s_sign = np.array([key_of[c][1] for c in s_col])

    return ReferenceCell(
        lattice=np.asarray(s_lat), positions=np.asarray(s_pos) % 1.0,
        species=s_species, spin_sign=s_sign,
        rotations=np.asarray(ds.rotations), translations=np.asarray(ds.translations),
        number=ds.number, international=ds.international, spin_axis=axis,
        input_transformation=dict(
            transformation_matrix=np.asarray(ds_in.transformation_matrix),
            origin_shift=np.asarray(ds_in.origin_shift),
            std_rotation_matrix=np.asarray(ds_in.std_rotation_matrix),
        ),
    )
