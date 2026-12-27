import io
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path

from src.IO.vesta import mag_vesta as tool


OUTCAR = """VRHFIN =Fe:
ions per type = 3
direct lattice vectors
3 0 0
0 3 0
1 1 1
position of ions in fractional coordinates
0 0 0
0 0 0.3
0 0 0.6
magnetization (x)
# of ion s p d tot
----
1 0 0 0 0.1
2 0 0 0 -0.1
3 0 0 0 0.100001
General timing and accounting
"""


class MagVestaTests(unittest.TestCase):
    def test_outcar_tilted_moments_at_cutoff_have_no_arrows(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder), redirect_stdout(io.StringIO()):
            Path("OUTCAR").write_text(OUTCAR)
            tool.main()
            text = Path("mag.vesta").read_text()
        self.assertIn("VASP magnetic structure", text)
        self.assertEqual(text.split("VECTR\n")[1].split("VECTT")[0].splitlines()[1:],
                         [" 3 0 0 0 0", " 0 0 0 0 0", " 0 0 0 0 0"])

    def test_missing_or_ambiguous_input_preserves_output(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            output = Path("mag.vesta")
            output.write_text("existing")
            with self.assertRaisesRegex(SystemExit, "No OUTCAR"):
                tool.main()
            Path("OUTCAR").touch()
            Path("scf.out").touch()
            with self.assertRaisesRegex(SystemExit, "both OUTCAR"):
                tool.main()
            self.assertEqual(output.read_text(), "existing")
