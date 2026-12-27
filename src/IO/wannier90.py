import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pymatgen.core import Element

# The constant is shared with the standalone VESTA tools, which import their folder as plain modules.
sys.path.insert(0, str(Path(__file__).parent / "vesta"))
from vesta_style import BOHR  # noqa: E402

SHELLS = {"s": 1, "p": 3, "d": 5, "f": 7, "sp": 2, "sp2": 3, "sp3": 4, "sp3d": 5, "sp3d2": 6}
L_SIZE = {0: 1, 1: 3, 2: 5, 3: 7, -1: 2, -2: 3, -3: 4, -4: 5, -5: 6}
ORBITALS = {"pz", "px", "py", "dz2", "dxz", "dyz", "dx2-y2", "dxy", "fz3", "fxz2", "fyz2", "fxyz",
            "fz(x2-y2)", "fx(x2-3y2)", "fy(3x2-y2)",
            *(f"{h}-{n + 1}" for h in ("sp", "sp2", "sp3", "sp3d", "sp3d2") for n in range(SHELLS[h]))}


@dataclass
class Wannier:
    H_R: np.ndarray                                        # [R, row, row'], degeneracy divided out
    R: np.ndarray                                          # [R, 3]
    basis: list                                            # (i, m, s) of each row, s = 0 up, 1 down
    lattice: np.ndarray                                    # rows, Angstrom
    positions: np.ndarray                                  # fractional, in the order of the .win file
    species: list                                          # atomic numbers


def read_win(path, groupby="interleaved"):
    """Return lattice, positions, species, basis. Without spinors every s is 0."""
    text = re.sub(r"[!#].*", "", Path(path).read_text())

    def block(name):
        found = re.search(rf"^\s*begin\s+{name}\s*$(.*?)^\s*end\s+{name}\s*$", text, re.I | re.M | re.S)
        lines = [line.strip() for line in found[1].splitlines() if line.strip()] if found else []
        unit = 1.0
        if lines and lines[0].lower() in ("bohr", "ang", "angstrom"):
            unit = BOHR if lines.pop(0).lower() == "bohr" else 1.0
        return lines, unit

    def keyword(name, default=None):
        found = re.search(rf"^\s*{name}\s*[=:\s]\s*(\S+)", text, re.I | re.M)
        return found[1].lower() if found else default

    lines, unit = block("unit_cell_cart")
    lattice = unit * np.array([line.split() for line in lines], float)
    atoms, unit = block("atoms_cart")
    fractional = not atoms
    if fractional:
        atoms, _ = block("atoms_frac")
    labels = [line.split()[0].lower() for line in atoms]
    positions = np.array([line.split()[1:4] for line in atoms], float)
    if not fractional:
        positions = unit * positions @ np.linalg.inv(lattice)
    species = [Element(re.match("[a-z]+", x)[0].capitalize()).Z for x in labels]

    spinors = keyword("spinors", "false").strip(".").startswith("t")
    lines, unit = block("projections")
    basis, count = [], {}
    for line in lines:
        sites, n_orb, spins = parse_projection(line, labels, positions, lattice, unit, spinors)
        for i in sites:
            for _ in range(n_orb):
                for s in spins:
                    m = count.get((i, s), 0)
                    count[i, s] = m + 1
                    basis.append((i, m, s))

    if groupby == "sequential":
        basis.sort(key=lambda b: b[2])                     # stable: the order within each spin is kept
    num_wann = int(keyword("num_wann", 0))
    if len(basis) != num_wann:
        raise ValueError(f"{path}: projections give {len(basis)} functions, num_wann is {num_wann}")
    return lattice, positions, species, basis


def read_mp_grid(path):
    """Return the k mesh of the .win file."""
    found = re.search(r"^\s*mp_grid\s*[=:\s]\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)", Path(path).read_text(), re.I | re.M)
    if not found:
        raise ValueError(f"{path}: no mp_grid")
    return [int(n) for n in found.groups()]


def parse_projection(line, labels, positions, lattice, unit, spinors):
    """Return atoms, number of orbitals, spins of one line, e.g. f=0,0,0.5:d(u) or Ni:l=2,mr=1,4."""
    site, _, rest = re.sub(r"\s", "", line.lower()).partition(":")

    axis = re.search(r"\[(.*?)\]", rest)
    if axis:
        x, y, z = map(float, axis[1].split(","))
        if x or y or z <= 0:
            raise ValueError(f"projection '{line}': only the spin axis [0,0,1] is supported")
        rest = rest.replace(axis[0], "")

    states = rest.split(":")[0]                            # what follows sets axes and radial part
    spin = re.search(r"\(([ud],?[ud]?)\)$", states)
    if spin:
        states = states[:spin.start()]
    spins = [s for s, x in enumerate("ud") if not spin or x in spin[1]] if spinors else [0]

    n_orb = 0
    for state in states.split(";"):
        if state.startswith("l="):
            l, _, mr = state[2:].partition(",mr=")
            n_orb += len(mr.split(",")) if mr else L_SIZE[int(l)]
            continue
        for name in state.split(","):
            if name not in SHELLS and name not in ORBITALS:
                raise ValueError(f"projection '{line}': unknown orbital '{name}'")
            n_orb += SHELLS.get(name, 1)

    if site[:2] in ("f=", "c="):
        x = np.array(site[2:].split(","), float)
        if site[0] == "c":
            x = unit * x @ np.linalg.inv(lattice)
        shift = np.rint(x - positions)
        distance = np.linalg.norm((x - positions - shift) @ lattice, axis=1)
        i = int(distance.argmin())
        if distance[i] > 0.1 or shift[i].any():            # Angstrom
            raise ValueError(f"projection '{line}': no atom of the home cell at this site")
        sites = [i]
    else:
        sites = [i for i, label in enumerate(labels) if label == site]
        if not sites:
            raise ValueError(f"projection '{line}': no atom '{site}'")
    return sites, n_orb, spins


def read_hr(path):
    """Return H_R[R, row, row'] = <row, 0|H|row', R> / degeneracy and R[R, 3]."""
    with open(path) as f:
        f.readline()
        n_wann, n_R = int(f.readline()), int(f.readline())
        degeneracy = []
        while len(degeneracy) < n_R:
            degeneracy += [int(x) for x in f.readline().split()]
        data = np.fromstring(f.read(), sep=" ")

    data = data.reshape(n_R, n_wann ** 2, 7)
    index = data[..., :5].astype(int)
    H_R = np.full((n_R, n_wann, n_wann), np.nan, complex)
    H_R[np.arange(n_R)[:, None], index[..., 3] - 1, index[..., 4] - 1] = data[..., 5] + 1j * data[..., 6]
    return H_R / np.array(degeneracy)[:, None, None], index[:, 0, :3]


def apply_wsvec(path, H_R, R):
    """Move each element to the nearest images R + T of its pair, shared equally between them."""
    with open(path) as f:
        if "write_ndegen_applied=.true." in f.readline():  # hr.dat already contains the images
            return H_R, R
        data = np.fromstring(f.read(), sep=" ", dtype=int)

    starts, n_images, p, values = [], [], 0, data.tolist()
    while p < len(values):
        starts.append(p)
        n_images.append(values[p + 5])
        p += 6 + 3 * values[p + 5]
    starts, n_images = np.array(starts), np.array(n_images)

    cell = {tuple(x): r for r, x in enumerate(R.tolist())}
    head = data[starts[:, None] + np.arange(5)]
    old = np.array([cell[tuple(x)] for x in head[:, :3].tolist()])
    entry = np.repeat(np.arange(len(starts)), n_images)
    number = np.arange(len(entry)) - np.repeat(np.cumsum(n_images) - n_images, n_images)
    T = data[(starts[entry] + 6 + 3 * number)[:, None] + np.arange(3)]

    new_R, new = np.unique(head[entry, :3] + T, axis=0, return_inverse=True)
    row, col = head[entry, 3] - 1, head[entry, 4] - 1
    new_H = np.zeros((len(new_R), *H_R.shape[1:]), complex)
    np.add.at(new_H, (new.ravel(), row, col), H_R[old[entry], row, col] / n_images[entry])
    return new_H, new_R


def read_wannier(seedname, seedname_down=None, groupby="interleaved"):
    """Read one spinor calculation, or the up and down calculations of a collinear one."""
    parts = []
    for seed in (seedname, seedname_down):
        if seed is None:
            continue
        win = read_win(f"{seed}.win", groupby)
        H_R, R = read_hr(f"{seed}_hr.dat")
        wsvec = Path(f"{seed}_wsvec.dat")
        if wsvec.exists():
            H_R, R = apply_wsvec(wsvec, H_R, R)
        parts.append((H_R, R, *win))

    H_R, R, lattice, positions, species, basis = parts[0]
    spinor = any(s for _, _, s in basis)
    if spinor:
        return Wannier(H_R, R, basis, lattice, positions, species)

    if len(parts) < 2:
        raise ValueError(f"{seedname}: a calculation without spinors needs both the up and the down seedname")
    H_down, R_down, lattice_down, positions_down, species_down, basis_down = parts[1]
    if (basis, species) != (basis_down, species_down) or not (
            np.allclose(lattice, lattice_down) and np.allclose(positions, positions_down)):
        raise ValueError(f"{seedname} and {seedname_down} have different structures or projections")
    n = len(basis)
    all_R, index = np.unique(np.vstack([R, R_down]), axis=0, return_inverse=True)
    index = index.ravel()
    H = np.zeros((len(all_R), 2 * n, 2 * n), complex)
    H[index[:len(R)], :n, :n] = H_R
    H[index[len(R):], n:, n:] = H_down
    return Wannier(H, all_R, basis + [(i, m, 1) for i, m, _ in basis], lattice, positions, species)
