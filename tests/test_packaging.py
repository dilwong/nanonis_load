"""Check the published files with the build frontend and setuptools installed."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile


class PackagingTest(unittest.TestCase):
    def test_wheel_from_sdist_contains_colormap_data(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as output:
            # By default, build creates the wheel from the source distribution.
            subprocess.run(
                [sys.executable, "-m", "build", "--no-isolation", "--outdir", output],
                cwd=root,
                check=True,
            )
            with ZipFile(next(Path(output).glob("*.whl"))) as wheel:
                for channel in "rgb":
                    path = f"nanonis_load/cmaps/w_{channel}.csv"
                    self.assertEqual(wheel.read(path), (root / path).read_bytes())
