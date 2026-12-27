import csv
from pathlib import Path

ELEMENT_TABLE = Path(__file__).resolve().with_name("element_styles.csv")
DEFAULT_COLOR, DEFAULT_RADIUS = (128, 128, 128), 1.0


def read_element_styles(path=ELEMENT_TABLE):
    colors, radii = {}, {}

    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            symbol = row["element"]
            rgb = tuple(int(row[key]) for key in ("red", "green", "blue"))
            colors[symbol] = rgb
            if row["covalent_radius_angstrom"]:
                radius = float(row["covalent_radius_angstrom"])
                radii[symbol] = radius

    return colors, radii
