"""Safety and integrity checks for the course entry point."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from course_io import ROOT, sha256, verify_manifest, fresh_directory


class CourseIOTests(unittest.TestCase):
    def test_valid_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / 'x.txt'
            file.write_text('test')
            (root / 'SHA256SUMS').write_text(f'{sha256(file)}  x.txt\n')
            self.assertEqual(verify_manifest(root), 1)
            file.write_text('modified')
            with self.assertRaises(ValueError):
                verify_manifest(root)

    def test_manifest_traversal(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'SHA256SUMS').write_text('0' * 64 + '  ../x\n')
            with self.assertRaises(ValueError):
                verify_manifest(root)

    def test_protected_output(self):
        with self.assertRaises(ValueError):
            fresh_directory(ROOT / 'new_output')
        with self.assertRaises(ValueError):
            fresh_directory(ROOT.parent)

    def test_fresh_output_only(self):
        with TemporaryDirectory() as tmp:
            new = Path(tmp) / 'new'
            fresh_directory(new)
            with self.assertRaises(FileExistsError):
                fresh_directory(new)


if __name__ == '__main__':
    unittest.main()
