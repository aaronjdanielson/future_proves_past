"""Review 2026-11-27, release surface: the command line runs from a checkout without the research checkout's pinned files
(finding 7), the NumPy/SciPy model imports without PyTorch, and an installed wheel carries the protocol and the PER
constants it reads."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from fpp.cli import main
from fpp.specification import verify_specification

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "config" / "protocol.json"

BLOCK_TORCH = """
import sys
class _BlockTorch:
    def find_spec(self, name, path, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("PyTorch is not installed (simulated)")
sys.meta_path.insert(0, _BlockTorch())
"""


def _public_clone(tmp: Path) -> Path:
    """A project directory as a fresh public clone has it: config/protocol.json, none of the research files."""
    (tmp / "config").mkdir(parents=True)
    shutil.copyfile(ROOT / "fpp" / "protocol.json", tmp / "config" / "protocol.json")
    return tmp


class MissingSpecificationFileTests(unittest.TestCase):
    def test_smoke_runs_with_a_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _public_clone(Path(tmp) / "clone")
            out = Path(tmp) / "smoke.json"
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                code = main(["--project", str(project), "smoke", "--out", str(out), "--draws", "2", "--score-first", "1"])
            self.assertEqual(code, 0, err.getvalue())
            self.assertIn("specification verification skipped", err.getvalue())
            spec = json.loads(out.read_text())["specification"]
            self.assertTrue(spec["skipped"] and not spec["verified"])
            self.assertIn("DECISIONS.md", spec["missing"])
            self.assertEqual(len(spec["protocol_sha256"]), 64)

    def test_verify_spec_still_requires_the_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _public_clone(Path(tmp))
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--project", str(project), "verify-spec"]), 1)
            with self.assertRaises(OSError):
                verify_specification(project)

    def test_training_startup_gets_past_the_specification(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _public_clone(Path(tmp) / "clone")
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                code = main(["--project", str(project), "train", "--tables", str(Path(tmp) / "no_tables"), "--fold", "2023",
                             "--out", str(Path(tmp) / "run")])
            self.assertEqual(code, 1)
            self.assertIn("specification verification skipped", err.getvalue())
            self.assertIn("manifest.json", err.getvalue())               # it failed on the (absent) tables, as it should

    def test_a_present_file_is_still_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _public_clone(Path(tmp))
            source = json.loads((project / "config" / "protocol.json").read_text())["specification"]["source"]
            (project / source).parent.mkdir(parents=True)
            (project / source).write_text("an unregistered paper\n")
            with self.assertRaisesRegex(ValueError, "hash disagrees"):
                verify_specification(project, allow_missing=True)

    @unittest.skipUnless((ROOT / "DECISIONS.md").is_file(), "research checkout only")
    def test_research_checkout_is_verified_in_full(self):
        self.assertTrue(verify_specification(ROOT, allow_missing=True)["verified"])


class PackagingTests(unittest.TestCase):
    @unittest.skipUnless(PROTOCOL.is_file(), "needs the repository's config/protocol.json")
    def test_packaged_protocol_is_the_registered_protocol(self):
        self.assertEqual((ROOT / "fpp" / "protocol.json").read_bytes(), PROTOCOL.read_bytes())

    def test_protocol_season_without_a_project_config(self):
        import fpp.experiments.train as T
        saved = T.PROTOCOL_PATH
        try:
            T.PROTOCOL_PATH = Path("/nonexistent/config/protocol.json")
            self.assertEqual(T.protocol_test_season(), json.loads((ROOT / "fpp" / "protocol.json").read_text())["experiment"]["test_season"])
        finally:
            T.PROTOCOL_PATH = saved

    def test_base_model_imports_without_pytorch(self):
        code = BLOCK_TORCH + """
import fpp.model.likelihood, fpp.model.production, fpp.model.distributions, fpp.model.conditional_law
from fpp.experiments.synthetic import run_smoke
run_smoke(1, 3, 1, 4)
assert "torch" not in sys.modules
print("ok")
"""
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "ok")

    def test_wheel_installs_with_its_data(self):
        try:
            import setuptools  # noqa: F401
        except ImportError:
            self.skipTest("setuptools is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "src"
            src.mkdir()
            shutil.copyfile(ROOT / "pyproject.toml", src / "pyproject.toml")
            shutil.copytree(ROOT / "fpp", src / "fpp", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            env = {**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INDEX": "1"}
            build = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-q", "-w", str(tmp / "dist"), str(src)],
                                   capture_output=True, text=True, env=env)
            if build.returncode != 0:
                self.skipTest(f"cannot build a wheel here: {build.stderr[-300:]}")
            wheel = next((tmp / "dist").glob("*.whl"))
            names = set(zipfile.ZipFile(wheel).namelist())
            self.assertIn("fpp/protocol.json", names)
            self.assertIn("fpp/data/per_constants.parquet", names)
            site = tmp / "site"
            inst = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "-q", "--target", str(site), str(wheel)],
                                  capture_output=True, text=True, env=env)
            self.assertEqual(inst.returncode, 0, inst.stderr)
            outside = tmp / "elsewhere"
            outside.mkdir()
            check = """
import fpp, fpp.experiments.train as T
from fpp.data.ncaa_per import per_constants
assert "site" in fpp.__file__, fpp.__file__
print(T.protocol_test_season(), len(per_constants()) > 0)
"""
            run = subprocess.run([sys.executable, "-c", check], cwd=outside, capture_output=True, text=True,
                                 env={**env, "PYTHONPATH": str(site)})
            self.assertEqual(run.returncode, 0, run.stderr)
            season = json.loads((ROOT / "fpp" / "protocol.json").read_text())["experiment"]["test_season"]
            self.assertEqual(run.stdout.split(), [str(season), "True"])
            smoke = subprocess.run([sys.executable, "-m", "fpp", "smoke", "--out", str(outside / "s.json"), "--draws", "2", "--score-first", "1"],
                                   cwd=outside, capture_output=True, text=True, env={**env, "PYTHONPATH": str(site)})
            self.assertEqual(smoke.returncode, 0, smoke.stderr)


if __name__ == "__main__":
    unittest.main()
