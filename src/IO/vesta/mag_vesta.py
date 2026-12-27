#!/usr/bin/env python3
"""Run in a folder containing either OUTCAR or scf.out to write mag.vesta."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import sys
import warnings

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.IO.vesta.element_styles import read_element_styles
from src.IO.vesta.vesta_file import write_vesta
from src.IO.vesta.vesta_style import (
    ARROW_LENGTH, BOHR, MIN_MOMENT, above_moment_cutoff, arrow_vector, bond_rules, collinear_axis, direct, norm,
)


@dataclass
class StructureAtom:
    index: int
    element: str
    label: str
    frac_pos: tuple


@dataclass
class Result:
    lattice: list  # rows, Angstrom
    atoms: list[StructureAtom]
    source: str
    title: str
    moments: dict[int, tuple]  # atom index -> Cartesian moment, mu_B
    collinear: bool
    finished: bool = True


def collinear_moments(scalars, lattice):
    # A scalar carries only a sign, so draw it along the crystal c axis.
    axis = collinear_axis(lattice)
    return {i: tuple(m * x for x in axis) for i, m in scalars.items()}


VASP_FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"
MAG = re.compile(r"^\s*magnetization\s*\(([xyz])\)\s*$")
ITERATION = re.compile(r"Iteration\s+(\d+)\(")


def number(value):
    return float(value.replace("D", "E").replace("d", "e"))


def unit(a):
    length = norm(a)
    return tuple(x / length for x in a)


def spin_to_cart(vector, saxis):
    sx, sy, sz = unit(saxis)
    alpha = math.atan2(sy, sx)
    beta = math.atan2(math.hypot(sx, sy), sz)
    ca, sa, cb, sb = math.cos(alpha), math.sin(alpha), math.cos(beta), math.sin(beta)
    x, y, z = vector
    return (ca*cb*x-sa*y+ca*sb*z, sa*cb*x+ca*y+sa*sb*z, -sb*x+cb*z)


def read_rows(lines, count, skip_separator=False):
    if skip_separator:
        next(lines, "")
    
    rows = []
    
    for _ in range(count):
        # Fixed-width Fortran columns can touch ("0.081305582-23.150000000").
        fields = re.findall(VASP_FLOAT, next(lines, ""))
        rows.append(tuple(number(v) for v in fields[:3]))
    
    return rows


def read_magnetization(lines, count):
    # Read the tot column (including f contributions where present).
    for _ in range(8):
        line = next(lines, "")
        if "# of ion" in line:
            columns = line.split()[3:]
            total_column = columns.index("tot") + 1
            break
    
    next(lines, "")                                        # separator
    values = []
    for ion in range(1, count + 1):
        fields = next(lines, "").split()
        values.append(number(fields[total_column]))
    
    return values


def read_outcar(path):
    species, counts = [], []
    lattice = positions = None
    fractional = False
    noncollinear = False
    saxis = (0.0, 0.0, 1.0)
    components = {}
    saved = None
    ionic = 0
    moment_ionic = None
    finished = False
    with Path(path).open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            if "VRHFIN" in line:
                match = re.search(r"VRHFIN\s*=\s*([A-Z][a-z]?)\s*:", line)
                if match:
                    species.append(match[1])
            elif "ions per type" in line:
                counts = [int(v) for v in line.split("=", 1)[1].split()]
            elif "LNONCOLLINEAR" in line or "LSORBIT" in line:
                match = re.search(r"(?:LNONCOLLINEAR|LSORBIT)\s*=\s*\.?([TF])", line)
                if match and match[1] == "T":
                    noncollinear = True
            elif "SAXIS" in line and "=" in line:
                match = re.search(rf"SAXIS\s*=\s*({VASP_FLOAT})\s+({VASP_FLOAT})\s+({VASP_FLOAT})", line)
                if match:
                    saxis = tuple(number(v) for v in match.groups())
            elif "Iteration" in line:
                match = ITERATION.search(line)
                if match:
                    ionic = int(match[1])
            elif "direct lattice vectors" in line:
                lattice = read_rows(lines, 3)
            elif "position of ions in" in line:
                # Early headers can precede ions per type; the full header
                # repeats these positions after the counts are available.
                if counts:
                    positions = read_rows(lines, sum(counts))
                    fractional = "fractional" in line
            elif "POSITION" in line and "TOTAL-FORCE" in line:
                positions = read_rows(lines, sum(counts), skip_separator=True)
                fractional = False
                # VASP may print the geometry after the moments of this step.
                if saved is not None and moment_ionic == ionic:
                    saved = (lattice, positions, fractional)
            elif "magnetization" in line:
                match = MAG.match(line)
                if match:
                    axis = match[1]
                    if axis == "x":
                        components = {}
                        moment_ionic = ionic
                    components[axis] = read_magnetization(lines, sum(counts))
                    saved = (lattice, positions, fractional)
            elif "General timing and accounting" in line:
                finished = True
    
    noncollinear = noncollinear or "y" in components or "z" in components
    elements = [symbol for symbol, count in zip(species, counts) for _ in range(count)]
    lattice, positions, fractional = saved

    if not fractional:
        positions = [direct(p, lattice) for p in positions]
    atoms = [StructureAtom(i, el, f"{el}{i}", pos) for i, (el, pos) in enumerate(zip(elements, positions), 1)]
    if noncollinear:
        vectors = zip(*(components[axis] for axis in "xyz"))
        moments = {i: spin_to_cart(m, saxis) for i, m in enumerate(vectors, 1)}
        note = "noncollinear, SAXIS rotated"
    else:
        moments = collinear_moments(dict(enumerate(components["x"], 1)), lattice)
        note = "collinear, drawn along c by convention"
    
    return Result(lattice, atoms, "OUTCAR", f"VASP magnetic structure ({note})", moments, not noncollinear, finished)


FLOAT = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
ALAT_RE = re.compile(rf"lattice parameter \(alat\)\s*=\s*({FLOAT})\s*a\.u\.")
CELL_AXIS_RE = re.compile(rf"a\(\d\)\s*=\s*\(\s*({FLOAT})\s+({FLOAT})\s+({FLOAT})\s*\)")
ATOM_HEADER_RE = re.compile(rf"atom number\s+(\d+)\s+relative position\s*:\s*({FLOAT})\s+({FLOAT})\s+({FLOAT})")
MAGN_RE = re.compile(rf"^\s*magnetization\s*:\s*({FLOAT})\s+({FLOAT})\s+({FLOAT})")
COLLINEAR_MAGN_RE = re.compile(rf"^\s*atom\s*:?\s*(\d+)\b.*?\bmagn\s*[:=]\s*({FLOAT})\b", re.IGNORECASE)
NAT_RE = re.compile(r"number of atoms/cell\s*=\s*(\d+)")
FINAL_BLOCK_RE = re.compile(r"(?ms)^\s*Begin final coordinates\s*$\n(?P<body>.*?)^\s*End final coordinates\s*$")
CELL_PARAMETERS_RE = re.compile(r"(?m)^\s*CELL_PARAMETERS\s*(?:\(\s*(?P<unit>[^)]*)\))?\s*$")
ATOMIC_POSITIONS_RE = re.compile(r"(?m)^\s*ATOMIC_POSITIONS\s*(?:\(\s*(?P<unit>[^)]*)\))?\s*$")
VECTOR_RE = re.compile(rf"^\s*({FLOAT})\s+({FLOAT})\s+({FLOAT})\s*$")
POSITION_RE = re.compile(rf"^\s*(\S+)\s+({FLOAT})\s+({FLOAT})\s+({FLOAT})(?:\s+[01]\s+[01]\s+[01])?\s*$")
SITE_HEADER_RE = re.compile(r"site n\.\s+atom\s+positions", re.IGNORECASE)
TAU_RE = re.compile(rf"^\s*(\d+)\s+(\S+)\s+tau\(\s*\d+\)\s*=\s*\(\s*({FLOAT})\s+({FLOAT})\s+({FLOAT})\s*\)")
ELEMENT_PREFIXES = tuple(sorted(read_element_styles()[0], key=lambda symbol: (-len(symbol), symbol)))


def _alat_ang(text: str, path: str) -> float:
    matches = ALAT_RE.findall(text)
    return float(matches[-1]) * BOHR


def _printed_lattice(text: str, alat_ang: float, path: str) -> list:
    axes = CELL_AXIS_RE.findall(text)
    return [tuple(float(x) * alat_ang for x in row) for row in axes[-3:]]


def _unit_scale(unit: str | None, alat_ang: float, path: str) -> float:
    value = (unit or "alat").strip().lower()
    if value.startswith("angstrom"):
        return 1.0
    if value.startswith("bohr"):
        return BOHR
    if value.startswith("alat"):
        match = re.search(FLOAT, value)
        return float(match.group()) * BOHR if match else alat_ang


def _last_final_lattice(text: str, alat_ang: float, path: str) -> list | None:
    blocks = list(FINAL_BLOCK_RE.finditer(text))
    
    if not blocks:
        return None
    
    body = blocks[-1].group("body")
    matches = list(CELL_PARAMETERS_RE.finditer(body))
    if not matches:
        return None
    
    match = matches[-1]
    lines = [line for line in body[match.end() :].splitlines() if line.strip()]
    vectors = [VECTOR_RE.match(line) for line in lines[:3]]
    scale = _unit_scale(match.group("unit"), alat_ang, path)
    
    return [tuple(float(x) * scale for x in vector.groups()) for vector in vectors]


def read_scf_out(path: str) -> Result:
    """Parse the last structure and the last per-atom magnetization of a pw.x output."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    alat_ang = _alat_ang(text, path)
    lattice = _last_final_lattice(text, alat_ang, path)
    if lattice is None:
        lattice = _printed_lattice(text, alat_ang, path)
    
    blocks = list(FINAL_BLOCK_RE.finditer(text))
    if blocks:
        nat_match = NAT_RE.search(text)
        atoms = _parse_positions(blocks[-1].group("body"), lattice, alat_ang, path, int(nat_match.group(1)) if nat_match else None)
        source = "completed final coordinates"
    else:
        warnings.warn("No completed final-coordinate block found; using QE's printed initial structure.", stacklevel=2)
        atoms = _tau_atoms(text, lattice, alat_ang)
        source = "printed initial structure"

    vectors: dict[int, tuple] = {}
    scalars: dict[int, float] = {}
    lines = text.splitlines()
    
    for index, line in enumerate(lines):
        header = ATOM_HEADER_RE.search(line)
        magnetization = next((match for next_line in lines[index + 1 : index + 6] if (match := MAGN_RE.match(next_line))), None) if header else None
        if header and magnetization:
            vectors[int(header.group(1))] = tuple(map(float, magnetization.groups()))
        collinear = COLLINEAR_MAGN_RE.match(line)
        if collinear:
            scalars[int(collinear.group(1))] = float(collinear.group(2))
    
    if vectors:
        note = "noncollinear moments in QE's Cartesian frame"
    elif scalars:
        note = "collinear moments, sign only, drawn along c"
    else:
        note = "no local moments printed in scf.out"
    
    collinear = bool(scalars) and not vectors
    moments = collinear_moments(scalars, lattice) if collinear else vectors
    
    return Result(lattice, atoms, source, f"QE magnetic structure ({note})", moments, collinear)


def _element(label: str) -> str:
    """Infer the leading chemical symbol from standard QE species labels."""
    return next((symbol for symbol in ELEMENT_PREFIXES if label.lower().startswith(symbol.lower())), None)


def _parse_positions(body: str, lattice: list, alat_ang: float, path: str, nat: int | None) -> list[StructureAtom]:
    matches = list(ATOMIC_POSITIONS_RE.finditer(body))
    match = matches[-1]
    unit = (match.group("unit") or "alat").strip().lower()
    atoms = []

    for line in body[match.end() :].splitlines():
        position = POSITION_RE.match(line)
        if not position:
            if atoms:
                break
            continue
        label = position.group(1)
        frac = tuple(map(float, position.groups()[1:4]))
        if not unit.startswith("crystal"):
            scale = _unit_scale(unit, alat_ang, path)
            frac = direct(tuple(x * scale for x in frac), lattice)
        atoms.append(StructureAtom(len(atoms) + 1, _element(label), f"{label}{len(atoms) + 1:03d}", tuple(x % 1.0 for x in frac)))
        if nat and len(atoms) == nat:
            break
    
    return atoms


def _tau_atoms(text: str, lattice: list, alat_ang: float) -> list[StructureAtom]:
    """Atoms of the last 'site n. ... tau(...)' table."""
    blocks = []
    lines = text.splitlines()
    
    for start, line in enumerate(lines):
        if SITE_HEADER_RE.search(line):
            block = []
            for candidate in lines[start + 1 :]:
                match = TAU_RE.match(candidate)
                if not match:
                    break
                block.append(match)
            if block:
                blocks.append(block)
    atoms = []

    for match in blocks[-1]:
        atom_id, label = int(match.group(1)), match.group(2)
        cart_ang = tuple(float(x) * alat_ang for x in match.groups()[2:5])
        atoms.append(StructureAtom(atom_id, _element(label), f"{label}{atom_id:03d}", direct(cart_ang, lattice)))
    
    return atoms


def render(result):
    atoms, arrows = [], []
    
    for i, atom in enumerate(result.atoms, 1):
        atoms.append((atom.element, atom.label, atom.frac_pos))
        moment = result.moments.get(atom.index)
        if moment is not None and above_moment_cutoff(moment):
            arrows.append(([i], arrow_vector(moment, result.lattice, ARROW_LENGTH)))
    
    return write_vesta(result.lattice, atoms, arrows, result.title), arrows


def main():
    outcar, scf = Path("OUTCAR").is_file(), Path("scf.out").is_file()
    result = read_outcar("OUTCAR") if outcar else read_scf_out("scf.out")
    content, arrows = render(result)
    Path("mag.vesta").write_text(content, encoding="utf-8")
    
    print(f"{result.title} from {result.source}")
    print(f"mag.vesta: {len(result.atoms)} atoms, {len(arrows)} arrows with |M| > {MIN_MOMENT} mu_B")
    
    bonds = bond_rules([atom.element for atom in result.atoms])
    print("Bond rules (Angstrom): " + (", ".join(f"{a}-{b} {lo:g}..{hi:g}" for a, b, lo, hi in bonds) or "none"))
    
    for (i,), vector in arrows:
        atom = result.atoms[i - 1]
        m = result.moments[atom.index]
        print(f"  {atom.index:4d} {atom.element:2s}  M={m}  |M|={norm(m):.6f} mu_B  VECTR={vector}")
    if not result.finished:
        print("WARNING: no normal-termination footer; using the latest printed local moments, which may be unconverged.", file=sys.stderr)


if __name__ == "__main__":
    main()
