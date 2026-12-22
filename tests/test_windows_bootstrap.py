"""Run the real batch file in cmd.exe with offline doubles for Windows tools."""
from io import BytesIO
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[1]
BATCH = "launch_deer_studio.bat"
TOOL = r"""
from pathlib import Path
import os, shutil, sys

tool = Path(sys.argv[0]).stem.lower()
args = sys.argv[1:]
case = os.environ["TEST_CASE"]
with open("calls.txt", "a") as record:
    print(tool, *args, file=record)
if args[0] == "install":
    if tool == "winget" and case in ("winget", "no-py"):
        assert "--scope" in args and "user" in args and "x64" in args
        target = Path(os.environ["LOCALAPPDATA"]) / "Programs/Python/Python312/python.exe"
        target.parent.mkdir(parents=True)
        shutil.copyfile(sys.argv[0], target)
    elif tool == case and args == ["install", "3.12"]:
        Path("installed").touch()
    sys.exit(0)  # The installer may report success without installing anything.
if tool == "python" or Path("installed").exists() or case in ("ready", "crash"):
    assert args[-1] != "--probe-compatible"
    if args[-1] == "--probe-312":
        sys.exit(73)
    assert args[-5:] == ["--cpu", "--port", "8766", "--data-dir", "field work"]
    sys.exit(-7 if case == "crash" else 0)
if case == "compatible" and args[0] == "-3.11":
    sys.exit(73 if args[-1] == "--probe-compatible" else 0)
print("No runtime installed that matches 3.12.", file=sys.stderr)
sys.exit(-1 if case == "py" else 0)
"""


@unittest.skipUnless(sys.platform == "win32", "requires Windows cmd.exe")
class WindowsBootstrap(unittest.TestCase):
    def setUp(self):
        import ensurepip
        # Reuse the console launcher bundled with CPython to make temporary
        # py.exe and winget.exe commands. No compiler or package download.
        bundled = Path(ensurepip.__file__).parent / "_bundled"
        wheel = next(bundled.glob("pip-*.whl"), None)
        if not wheel:
            self.skipTest("requires CPython's bundled pip wheel")
        with zipfile.ZipFile(wheel) as archive:
            stub = archive.read("pip/_vendor/distlib/t64.exe")
        tmp = tempfile.TemporaryDirectory(prefix="studio test ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / BATCH).write_bytes((ROOT / BATCH).read_text().replace("\n", "\r\n").encode())
        (self.root / "scripts").mkdir()
        (self.root / "scripts/studio_setup.py").touch()
        self.tools = self.root / "fake tools"
        self.tools.mkdir()
        exe = self.tools / "py.exe"
        script = BytesIO()
        with zipfile.ZipFile(script, "w") as archive:
            archive.writestr("__main__.py", TOOL)
        exe.write_bytes(stub + f'#!"{sys.executable}"\n'.encode() + script.getvalue())

    def launch(self, case, *, fail=False, custom=""):
        for name in ("winget", "pymanager"):
            if name != "pymanager" or case == name:
                (self.tools / f"{name}.exe").write_bytes((self.tools / "py.exe").read_bytes())
        if case in ("no-py", "empty"):
            (self.tools / "py.exe").unlink()
        if case == "empty":
            (self.tools / "winget.exe").unlink()
        # Set PATH inside cmd so neither system tools nor Wine aliases are used.
        (self.root / "test.cmd").write_text(
            '@echo off\nset "PATH=%CD%\\fake tools"\nset "LOCALAPPDATA=%CD%\\local"\n'
            'set "ProgramFiles=%CD%\\programs"\nset "STUDIO_PYTHON=' + custom + '"\n'
            + BATCH + ' --cpu --port 8766 --data-dir "field work"\n')
        result = subprocess.run([os.environ["COMSPEC"], "/d", "/c", "test.cmd"],
                                cwd=self.root, env=dict(os.environ, TEST_CASE=case),
                                capture_output=True, input="", text=True, timeout=60)
        self.assertEqual(result.returncode, int(fail), result.stdout + result.stderr)
        record = self.root / "calls.txt"
        return record.read_text() if record.exists() else ""

    def test_missing_runtime_negative_status(self):
        calls = self.launch("py")
        self.assertIn("py install 3.12\n", calls)
        self.assertNotIn("winget", calls)
        self.assertIn("py -3.12 -I scripts\\studio_setup.py --cpu --port 8766 --data-dir field work", calls)

    def test_missing_runtime_zero_status(self):
        calls = self.launch("pymanager")
        self.assertIn("pymanager install 3.12\n", calls)
        self.assertNotIn("py install", calls)
        self.assertNotIn("winget", calls)

    def test_winget_without_path_refresh(self):
        calls = self.launch("winget")
        self.assertIn("winget install --id Python.Python.3.12 --exact", calls)
        self.assertIn("python -I scripts\\studio_setup.py --cpu", calls)

    def test_winget_without_python_launcher(self):
        calls = self.launch("no-py")
        self.assertTrue(calls.startswith("winget install "))
        self.assertIn("python -I scripts\\studio_setup.py --cpu", calls)

    def test_no_python_or_install_tool(self):
        self.assertEqual(self.launch("empty", fail=True), "")

    def test_installed_runtime_skips_installers(self):
        self.assertNotIn(" install ", self.launch("ready"))

    def test_compatible_interpreter_skips_installations(self):
        calls = self.launch("compatible")
        self.assertIn("py -3.11 -I scripts\\studio_setup.py --cpu", calls)
        self.assertNotIn(" install ", calls)

    def test_zero_status_from_every_tool_is_not_success(self):
        self.assertNotIn("--cpu", self.launch("missing", fail=True))

    def test_negative_startup_status_is_failure(self):
        self.assertIn("--cpu", self.launch("crash", fail=True))

    def test_respect_explicit_interpreter(self):
        self.assertEqual(self.launch("missing", fail=True, custom=r"%CD%\absent.exe"), "")


if __name__ == "__main__":
    unittest.main()
