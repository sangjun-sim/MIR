import io
import tempfile
import unittest
import warnings
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.IO.vesta import mag_vesta as tool
from src.IO.vesta.vesta_file import vector_blocks
from src.IO.vesta.vesta_style import collinear_axis


QE_OUT_WITH_FINAL_COORDINATES = """
     lattice parameter (alat)  =      10.0000  a.u.
     crystal axes: (cart. coord. in units of alat)
               a(1) = (   1.000000   0.000000   0.000000 )
               a(2) = (   0.000000   1.000000   0.000000 )
               a(3) = (   0.000000   0.000000   1.000000 )
     site n.     atom                  positions (alat units)
         1           Fe  tau(   1) = (   0.0000000   0.0000000   0.0000000  )
         2            O  tau(   2) = (   0.5000000   0.5000000   0.5000000  )
     atom number    1 relative position :   0.0000   0.0000   0.0000
          charge :    5.377640
          magnetization :        1.000000     0.000000     0.000000
     atom number    2 relative position :   0.5000   0.5000   0.5000
          charge :    6.000000
          magnetization :        0.000000     0.000000     0.000000
Begin final coordinates
CELL_PARAMETERS (alat= 10.00000000)
1.000000 0.000000 0.000000
0.000000 1.000000 0.000000
0.000000 0.000000 1.000000
ATOMIC_POSITIONS (crystal)
Fe1 0.100000 0.200000 0.300000
O_site  0.400000 0.500000 0.600000
End final coordinates
"""

QE_OUT_WITH_TAU_ONLY = """
     lattice parameter (alat)  =       8.0000  a.u.
     crystal axes: (cart. coord. in units of alat)
               a(1) = (   1.000000   0.000000   0.000000 )
               a(2) = (   0.500000   1.000000   0.000000 )
               a(3) = (   0.000000   0.000000   1.000000 )
     site n.     atom                  positions (alat units)
         1           Fe  tau(   1) = (   0.7500000   0.5000000   0.0000000  )
     atom number    1 relative position :   0.5000   0.5000   0.0000
          charge :    5.377640
          magnetization :        0.000000     0.000000     2.000000
"""


QE_OUT_COLLINEAR = """
     lattice parameter (alat)  =      10.0000  a.u.
     crystal axes: (cart. coord. in units of alat)
               a(1) = (   1.000000   0.000000   0.000000 )
               a(2) = (   0.000000   1.000000   0.000000 )
               a(3) = (   0.000000   0.000000   1.000000 )
     site n.     atom                  positions (alat units)
         1           Fe  tau(   1) = (   0.0000000   0.0000000   0.0000000  )
         2            O  tau(   2) = (   0.5000000   0.5000000   0.5000000  )
     Magnetic moment per site:
     atom:    1    charge:    5.3776    magn:    1.0000    constr:    0.0000
     atom:    2    charge:    6.0000    magn:   -1.0000    constr:    0.0000
     Magnetic moment per site:
     atom:    1    charge:    5.3776    magn:    1.5000    constr:    0.0000
     atom:    2    charge:    6.0000    magn:   -1.2500    constr:    0.0000
"""


QE_OUT_COLLINEAR_TILTED_CELL = """
     lattice parameter (alat)  =      10.0000  a.u.
     crystal axes: (cart. coord. in units of alat)
               a(1) = (   0.000000   1.000000   0.000000 )
               a(2) = (   0.000000   0.000000   1.000000 )
               a(3) = (   1.000000   0.000000   0.000000 )
     site n.     atom                  positions (alat units)
         1           Fe  tau(   1) = (   0.0000000   0.0000000   0.0000000  )
     Magnetic moment per site:
     atom:    1    charge:    5.3776    magn:    1.5000    constr:    0.0000
"""


QE_IN_NONCOLLINEAR = """
&SYSTEM
  ibrav = 0, nat = 1, ntyp = 1,
  noncolin = .true.
  lspinorb = .true.
  starting_magnetization(1) = 0.5
  angle1(1) = 90.0, angle2(1) = 0.0
/
ATOMIC_SPECIES
Fe 55.845 Fe.upf
ATOMIC_POSITIONS crystal
Fe 0.0 0.0 0.0
"""


QE_OUT_WITHOUT_MAGNETIZATION = """
     lattice parameter (alat)  =      10.0000  a.u.
     crystal axes: (cart. coord. in units of alat)
               a(1) = (   1.000000   0.000000   0.000000 )
               a(2) = (   0.000000   1.000000   0.000000 )
               a(3) = (   0.000000   0.000000   1.000000 )
     site n.     atom                  positions (alat units)
         1           Fe  tau(   1) = (   0.0000000   0.0000000   0.0000000  )
"""


class QeMagVestaTests(unittest.TestCase):
    def write_qe_output(self, directory: Path, text: str) -> Path:
        path = directory / "scf.out"
        path.write_text(text, encoding="utf-8")
        return path

    def run_tool(self, qe_out: str, qe_in: str | None = None) -> str:
        """Run the tool in a folder holding scf.out (and scf.in) and return mag.vesta."""
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self.write_qe_output(directory, qe_out)
            if qe_in:
                (directory / "scf.in").write_text(qe_in, encoding="utf-8")
            with chdir(directory), patch("sys.stdout", new=io.StringIO()):
                tool.main()
            return (directory / "mag.vesta").read_text(encoding="utf-8")

    def test_writes_p1_vesta_using_final_crystal_coordinates(self):
        text = self.run_tool(QE_OUT_WITH_FINAL_COORDINATES)
        self.assertIn("#VESTA_FORMAT_VERSION 3.5.4", text)
        self.assertIn("GROUP\n1 1 P 1", text)
        self.assertIn("CELLP\n 5.291772105 5.291772105 5.291772105 90.000000000 90.000000000 90.000000000", text)
        self.assertIn("   1 Fe Fe1001 1.0000 0.100000000 0.200000000 0.300000000 1a 1", text)
        self.assertIn("   2 O O_site002 1.0000 0.400000000 0.500000000 0.600000000 1a 1", text)
        # Every arrow is 2 Angstrom long; the O atom has no moment and no arrow.
        self.assertIn("VECTR\n1 2.0000000000 0.0000000000 0.0000000000 0\n 1 0 0 0 0\n 0 0 0 0 0\n 0 0 0 0 0\nVECTT", text)
        self.assertIn("SBOND\n1 Fe O 0.000000 2.376000 0 1 0 0 1 0.2500 2.000 128 128 128\n 0 0 0 0\nSITET", text)
        self.assertIn("STYLE\nMODEL 0 1 0\nBONDS 1\nBONDP\n 1 16 0.2500 1.000 128 128 128", text)
        self.assertIn("VECTT\n1 0.3000 255 0 0 0", text)
        # Colors and radii come from src/IO/vesta/element_styles.csv.
        self.assertIn("SITET\n1 Fe1001 1.3200 224 102 51 224 102 51 204 0", text)
        self.assertIn("ATOMT\n1 Fe 1.3200 224 102 51 224 102 51 204\n2 O 0.6600 255 13 13 255 13 13 204", text)
        self.assertNotIn("2 0.3000 255 0 0 0", text)

    def test_collinear_scf_out_gives_signed_arrows_along_c(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            text = self.run_tool(QE_OUT_COLLINEAR)
        self.assertEqual(text.count("VECTR\n"), 1)
        self.assertIn("VECTR\n1 0.0000000000 0.0000000000 2.0000000000 0\n 1 0 0 0 0", text)
        self.assertIn("2 0.0000000000 0.0000000000 -2.0000000000 0\n 2 0 0 0 0", text)
        self.assertIn("VECTT\n1 0.3000 255 0 0 0", text)

    def test_identical_moments_on_same_site_get_separate_vectors(self):
        same_site = QE_OUT_WITH_FINAL_COORDINATES.replace("O_site", "Fe1").replace(
            "magnetization :        0.000000     0.000000     0.000000",
            "magnetization :        1.000000     0.000000     0.000000",
        )
        text = self.run_tool(same_site)
        for i in (1, 2):
            self.assertIn(f"\n{i} 2.0000000000 0.0000000000 0.0000000000 0\n {i} 0 0 0 0\n 0 0 0 0 0", text)
            self.assertIn(f"\n{i} 0.3000 255 0 0 0", text)

    def test_structure_parser_falls_back_to_tau_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            qe_out = self.write_qe_output(Path(temp), QE_OUT_WITH_TAU_ONLY)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                qe = tool.read_scf_out(str(qe_out))

        self.assertIn("printed initial structure", str(caught[-1].message))
        self.assertEqual([(atom.index, atom.element) for atom in qe.atoms], [(1, "Fe")])
        np.testing.assert_allclose(qe.atoms[0].frac_pos, [0.5, 0.5, 0.0])

    def test_structure_is_the_final_one_and_moments_keep_their_atom_numbers(self):
        with tempfile.TemporaryDirectory() as temp:
            qe_out = self.write_qe_output(Path(temp), QE_OUT_WITH_FINAL_COORDINATES)
            qe = tool.read_scf_out(str(qe_out))

        self.assertEqual(qe.source, "completed final coordinates")
        np.testing.assert_allclose(qe.atoms[0].frac_pos, [0.1, 0.2, 0.3])
        np.testing.assert_allclose(qe.atoms[1].frac_pos, [0.4, 0.5, 0.6])
        np.testing.assert_allclose(qe.moments[1], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(qe.moments[2], [0.0, 0.0, 0.0])

    def test_relax_output_without_final_cell_uses_the_printed_cell(self):
        relax = QE_OUT_WITH_FINAL_COORDINATES.replace(
            "CELL_PARAMETERS (alat= 10.00000000)\n1.000000 0.000000 0.000000\n0.000000 1.000000 0.000000\n0.000000 0.000000 1.000000\n", "")
        self.assertNotIn("CELL_PARAMETERS", relax)
        with tempfile.TemporaryDirectory() as temp:
            qe = tool.read_scf_out(str(self.write_qe_output(Path(temp), relax)))

        np.testing.assert_allclose(qe.lattice, np.eye(3) * 5.291772105, atol=1e-6)
        np.testing.assert_allclose(qe.atoms[0].frac_pos, [0.1, 0.2, 0.3])

    def test_collinear_magnetization_is_mapped_to_the_z_axis(self):
        with tempfile.TemporaryDirectory() as temp:
            qe_out = self.write_qe_output(Path(temp), QE_OUT_COLLINEAR)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                qe = tool.read_scf_out(str(qe_out))

        self.assertTrue(qe.collinear)
        np.testing.assert_allclose(qe.moments[1], [0.0, 0.0, 1.5])
        np.testing.assert_allclose(qe.moments[2], [0.0, 0.0, -1.25])
        np.testing.assert_allclose(qe.atoms[1].frac_pos, [0.5, 0.5, 0.5])

    def test_collinear_vectors_follow_the_crystal_c_axis_of_a_tilted_cell(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            text = self.run_tool(QE_OUT_COLLINEAR_TILTED_CELL)
        self.assertIn("VECTR\n1 0.0000000000 0.0000000000 2.0000000000 0", text)

    def test_tilted_moment_at_cutoff_has_no_arrow(self):
        output = QE_OUT_COLLINEAR_TILTED_CELL.replace("10.0000", "7.0000").replace(
            "1.000000   0.000000   0.000000", "1.000000   1.000000   1.000000"
        ).replace("1.5000", "-0.1000")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            text = self.run_tool(output)
        self.assertIn("VECTR\n 0 0 0 0 0\nVECTT", text)

    def test_collinear_axis_is_the_c_axis(self):
        lattice = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [4.0, 0.0, 0.0]])

        np.testing.assert_allclose(collinear_axis(lattice), [1.0, 0.0, 0.0])

    def test_missing_moments_leave_structure_without_arrows_even_with_scf_in(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            text = self.run_tool(QE_OUT_WITHOUT_MAGNETIZATION, QE_IN_NONCOLLINEAR)
            self.assertEqual(text, self.run_tool(QE_OUT_WITHOUT_MAGNETIZATION))
        self.assertIn("STRUC\n   1 Fe", text)
        self.assertIn("VECTR\n 0 0 0 0 0\nVECTT\n 0 0 0 0 0", text)

    def test_write_vesta_accepts_atom_iterator(self):
        lattice = np.eye(3)
        atoms = [("Fe", "Fe1", (0, 0, 0)), ("O", "O2", (0.5, 0.5, 0.5))]
        expected = tool.write_vesta(lattice, atoms, [], "FeO")
        self.assertEqual(tool.write_vesta(lattice, iter(atoms), [], "FeO"), expected)

    def test_vector_blocks_keep_one_vector_per_magnetic_atom(self):
        vectr, vectt = vector_blocks(
            [([3], np.array([0.1, 0.2, 0.3]))], radius=0.25, color=(1, 2, 3)
        )

        self.assertEqual(vectr, ["1 0.1000000000 0.2000000000 0.3000000000 0", " 3 0 0 0 0", " 0 0 0 0 0"])
        self.assertEqual(vectt, ["1 0.2500 1 2 3 0"])

    def test_vector_block_assigns_a_site_vector_to_multiple_atoms(self):
        vectr, vectt = vector_blocks(
            [([3, 4], np.array([0.1, 0.2, 0.3]))], radius=0.25, color=(1, 2, 3)
        )

        self.assertEqual(vectr, ["1 0.1000000000 0.2000000000 0.3000000000 0", " 3 0 0 0 0", " 4 0 0 0 0", " 0 0 0 0 0"])
        self.assertEqual(vectt, ["1 0.2500 1 2 3 0"])


if __name__ == "__main__":
    unittest.main()
