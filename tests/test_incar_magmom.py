from io_vasp import parse_magmom, read_incar_magmom


def test_incar_magmom(tmp_path):
    incar = tmp_path / "INCAR"
    incar.write_text("# MAGMOM = 0\nISPIN = 2; magmom = 2*3 " + "\\\n" + " -3 ! moment\nENCUT = 500\n")
    moments = parse_magmom(read_incar_magmom(incar), 3)
    assert moments[:, 2].tolist() == [3, 3, -3]
