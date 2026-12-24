"""Check the versioned archive using a tiny temporary Git repository."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts import build_release


@unittest.skipUnless(shutil.which("git"), "Packaging requires Git")
class TestRelease(unittest.TestCase):
    def test_archive_keeps_only_tracked_files_and_explicit_additions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            def git(*args):
                subprocess.run(["git", *args], check=True, cwd=root, capture_output=True)

            git("init")
            git("config", "core.autocrlf", "true")
            for name in (".gitignore", ".gitattributes"):
                source = build_release.ROOT / name
                if not source.exists():
                    self.skipTest("Git metadata excluded from this release")
                shutil.copy(source, root / name)
            (root / ".github").mkdir()
            (root / ".github/check.yml").write_text("test")
            (root / ".zenodo.json").write_text('{"version":"2.4.0"}')
            (root / "README.md").write_text("test")
            git("add", ".")
            git("-c", "user.name=Test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
                "commit", "-m", "fixture")
            with self.assertRaisesRegex(ValueError, "Missing models/oof"):
                build_release.build(root)
            (root / "personal.csv").write_text("local work")
            extra = root / "models/oof/test/predictions_oof.csv.gz"
            extra.parent.mkdir(parents=True)
            extra.write_bytes(b"test")
            (extra.parent / "cache.joblib").write_bytes(b"cache")
            prefix = "Deer-Studio-2.4.0"
            target = root / "test.zip"
            build_release.archive(root, target, prefix, [extra])
            with ZipFile(target) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(z.read(f"{prefix}/models/oof/test/predictions_oof.csv.gz"), extra.read_bytes())
                self.assertEqual({i.filename for i in z.infolist() if not i.is_dir()}, {
                    f"{prefix}/README.md", f"{prefix}/.zenodo.json",
                    f"{prefix}/models/oof/test/predictions_oof.csv.gz",
                })
            (root / "old.zip").write_bytes(b"unused")
            git("add", "old.zip")
            git("-c", "user.name=Test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
                "commit", "-m", "obsolete")
            with self.assertRaisesRegex(ValueError, "nested ZIP"):
                build_release.archive(root, target, prefix, [])
