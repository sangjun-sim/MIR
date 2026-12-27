import math

from .element_styles import DEFAULT_COLOR, DEFAULT_RADIUS, read_element_styles
from .vesta_style import ARROW_COLOR, ARROW_RADIUS, bond_rules, dot, norm, sbond_lines, style_lines


def cell_parameters(lattice):
    """a, b, c (Angstrom) and alpha, beta, gamma (degrees) of a lattice given as rows."""
    def angle(a, b):
        return math.degrees(math.acos(max(-1, min(1, dot(a, b) / (norm(a)*norm(b))))))
    return [norm(v) for v in lattice] + [angle(lattice[i], lattice[j]) for i, j in ((1, 2), (0, 2), (0, 1))]


def vector_blocks(arrows, radius=ARROW_RADIUS, color=ARROW_COLOR):
    """Lines of the VECTR and VECTT entries. arrows = [(atom numbers, VECTR components)], see arrow_vector."""
    vectr, vectt = [], []
    for vector_id, (atom_ids, vector) in enumerate(arrows, 1):
        vectr += [f"{vector_id} " + " ".join(f"{v:.10f}" for v in vector) + " 0",
                  *(f" {atom_id} 0 0 0 0" for atom_id in atom_ids), " 0 0 0 0 0"]
        vectt.append(f"{vector_id} {radius:.4f} " + " ".join(str(v) for v in color) + " 0")
    return vectr, vectt


def write_vesta(lattice, atoms, arrows, title, radius=ARROW_RADIUS, color=ARROW_COLOR):
    """Text of a P1 VESTA file with automatic metal-ligand bonds."""
    colors, radii = read_element_styles()
    atoms = list(atoms)
    elements = [element for element, _, _ in atoms]

    def style(element):
        rgb = " ".join(str(v) for v in colors.get(element, DEFAULT_COLOR))
        return f"{radii.get(element, DEFAULT_RADIUS):.4f} {rgb} {rgb} 204"

    identity = "0 0 0 1 0 0 0 1 0 0 0 1 1"
    lines = ["#VESTA_FORMAT_VERSION 3.5.4", "", "CRYSTAL", "", "TITLE", " ".join(title.splitlines()),
             "", "GROUP", "1 1 P 1", "SYMOP", identity,
             " -1.0 -1.0 -1.0 0 0 0 0 0 0 0 0 0", "TRANM 0", identity,
             "LTRANSL", " -1", " 0 0 0 0 0 0", "CELLP",
             " " + " ".join(f"{v:.9f}" for v in cell_parameters(lattice)), " 0 0 0 0 0 0", "STRUC"]
    for i, (element, label, p) in enumerate(atoms, 1):
        lines += [f"{i:4d} {element} {label} 1.0000 " + " ".join(f"{v:.9f}" for v in p) + " 1a 1",
                  " 0.000000 0.000000 0.000000 0.00"]
    lines += [" 0 0 0 0 0 0 0", "BOUND", " 0 1 0 1 0 1", " 0 0 0 0 0",
              *sbond_lines(bond_rules(elements, radii=radii)), "SITET"]
    lines += [f"{i} {label} {style(element)} 0" for i, (element, label, _) in enumerate(atoms, 1)]
    vectr, vectt = vector_blocks(arrows, radius, color)
    lines += [" 0 0 0 0 0 0", "VECTR", *vectr, " 0 0 0 0 0", "VECTT", *vectt, " 0 0 0 0 0", "ATOMT"]
    lines += [f"{i} {element} {style(element)}" for i, element in enumerate(dict.fromkeys(elements), 1)]
    lines += [" 0 0 0 0 0 0", *style_lines(), ""]
    return "\n".join(lines)
