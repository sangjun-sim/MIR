import math

from .element_styles import read_element_styles

BOHR = 0.529177210544                                      # Angstrom, CODATA 2022
ARROW_LENGTH = 2.0                                         # Angstrom, every arrow
ARROW_RADIUS = 0.3                                         # Angstrom
ARROW_COLOR = (255, 0, 0)
MIN_MOMENT = 0.1                                           # mu_B, no arrow at or below
BOND_FACTOR = 1.2                                          # times the sum of covalent radii
BOND_RADIUS = 0.25                                         # Angstrom

# A pragmatic list for automatic visualization, not oxidation-state inference.
TRANSITION_METALS = set("Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd La Lu Hf Ta W Re Os Ir Pt Au Hg Ac Lr Rf Db Sg Bh Hs Mt Ds Rg Cn".split())
LIGANDS = set("H B C N O F Si P S Cl Ge As Se Br Sb Te I Po At Ts".split())


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def norm(a):
    return math.sqrt(dot(a, a))


def above_moment_cutoff(moment, minimum=MIN_MOMENT):
    # Rotating a moment onto the crystal axes can round its norm slightly upward.
    magnitude = norm(moment)
    return magnitude > minimum and not math.isclose(magnitude, minimum, rel_tol=1e-15)


def direct(vector, lattice):
    """Components of a Cartesian vector along the lattice vectors (rows of lattice)."""
    a, b, c = lattice
    volume = dot(a, cross(b, c))
    if abs(volume) < 1e-12:
        raise ValueError("Singular lattice")
    return tuple(dot(vector, v) / volume for v in (cross(b, c), cross(c, a), cross(a, b)))


def collinear_axis(lattice):
    """Unit vector of the drawing axis for collinear moments: the crystal c axis."""
    return tuple(x / norm(lattice[2]) for x in lattice[2])


def bond_rules(elements, maximum=None, radii=None, factor=BOND_FACTOR):
    """Element-pair distance rules (metal, ligand, min, max); VESTA searches periodic neighbors itself."""
    if radii is None:
        _, radii = read_element_styles()

    species = list(dict.fromkeys(elements))
    rules = []
    
    for tm in species:
        if tm not in TRANSITION_METALS:
            continue
        for ligand in species:
            if ligand not in LIGANDS:
                continue
            cutoff = maximum
            if cutoff is None:
                cutoff = factor * (radii[tm] + radii[ligand]) if tm in radii and ligand in radii else 3.0
            rules.append((tm, ligand, 0.0, cutoff))
    
    return rules


def sbond_lines(bonds, bond_radius=BOND_RADIUS):
    lines = ["SBOND"]
    for i, (tm, ligand, lower, upper) in enumerate(bonds, 1):
        lines.append(f"{i} {tm} {ligand} {lower:.6f} {upper:.6f} 0 1 0 0 1 {bond_radius:.4f} 2.000 128 128 128")
    return lines + [" 0 0 0 0"]


def style_lines(bond_radius=BOND_RADIUS):
    return ["STYLE", "MODEL 0 1 0", "BONDS 1", "BONDP", f" 1 16 {bond_radius:.4f} 1.000 128 128 128"]


def arrow_vector(moment, lattice, arrow_length=None, scale=1.0):
    """VECTR components of a Cartesian moment (mu_B): arrow_length long (Angstrom) if given, else scale * |M|."""
    factor = arrow_length / norm(moment) if arrow_length is not None else scale
    return [u * norm(axis) * factor for u, axis in zip(direct(moment, lattice), lattice)]
