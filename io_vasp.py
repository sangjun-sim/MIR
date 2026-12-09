from __future__ import annotations
import re
from pathlib import Path
import numpy as np
from pymatgen.core import Element


def read_incar_magmom(path):
    text = re.sub(r"[#!][^\n]*", "", Path(path).read_text())
    text = re.sub(r"\\[ \t]*\n", " ", text)

    for entry in re.split(r"[;\n]", text):
        key, sep, value = entry.partition("=")
        if sep and key.strip().upper() == "MAGMOM":
            return value.strip()

    raise ValueError(f"{path}: MAGMOM is required")


def parse_magmom(text: str, n_atoms: int) -> np.ndarray:
    text = re.sub(r"^\s*MAGMOM\s*=", "", text.strip(), flags=re.I).split("#")[0].split("!")[0]
    values = []

    for tok in text.split():
        if "*" in tok:
            n, v = tok.split("*")
            values += [float(v)] * int(n)
        else:
            values.append(float(tok))

    values = np.array(values)

    if len(values) == n_atoms:
        out = np.zeros((n_atoms, 3))
        out[:, 2] = values
        return out

    if len(values) == 3 * n_atoms:
        return values.reshape(n_atoms, 3)

    raise ValueError(f"MAGMOM has {len(values)} values; expected {n_atoms} or {3 * n_atoms}")


def read_poscar(path: str):
    lines = [ln.rstrip() for ln in open(path) if ln.strip()]
    scale = float(lines[1].split()[0])
    lattice = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)])
    
    # negative scale = target volume
    factor = (-scale / abs(np.linalg.det(lattice))) ** (1 / 3) if scale < 0 else scale
    lattice *= factor
    symbols = lines[5].split()
    counts = [int(c) for c in lines[6].split()]

    i = 7
    
    if lines[i].strip()[0] in "sS":  # selective dynamics
        i += 1

    direct = lines[i].strip()[0] in "dD"
    n = sum(counts)
    coords = np.array([[float(x) for x in lines[i + 1 + a].split()[:3]] for a in range(n)])

    if not direct:
        coords = (coords * factor) @ np.linalg.inv(lattice)

    species = [Element(s.split("_")[0].split("/")[0]).Z for s, c in zip(symbols, counts) 
                                                        for _ in range(c)]
    return lattice, coords % 1.0, species


def read_structure(poscar_path: str, magmom: str):
    lattice, positions, species = read_poscar(poscar_path)
    return lattice, positions, species, parse_magmom(magmom, len(species))
