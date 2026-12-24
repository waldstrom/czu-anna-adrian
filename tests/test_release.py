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
    def test_archive_requires_committed_predictions_and_excludes_local_files(self):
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
            prediction = root / "models/oof/test/predictions_oof.parquet"
            prediction.parent.mkdir(parents=True)
            prediction.write_bytes(b"test")
            (prediction.parent / "cache.joblib").write_bytes(b"cache")
            prefix = "Deer-Studio-2.4.0"
            target = root / "test.zip"
            with self.assertRaisesRegex(ValueError, "Missing committed release file"):
                build_release.archive(root, target, prefix, [prediction])
            git("add", "models/oof/test/predictions_oof.parquet")
            git("-c", "user.name=Test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
                "commit", "-m", "verified predictions")
            build_release.archive(root, target, prefix, [prediction])
            with ZipFile(target) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(z.read(f"{prefix}/models/oof/test/predictions_oof.parquet"), prediction.read_bytes())
                self.assertEqual({i.filename for i in z.infolist() if not i.is_dir()}, {
                    f"{prefix}/README.md", f"{prefix}/.zenodo.json",
                    f"{prefix}/models/oof/test/predictions_oof.parquet",
                })
            (root / "old.zip").write_bytes(b"unused")
            git("add", "old.zip")
            git("-c", "user.name=Test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
                "commit", "-m", "obsolete")
            with self.assertRaisesRegex(ValueError, "nested ZIP"):
                build_release.archive(root, target, prefix, [])
