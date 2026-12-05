import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from app.services.repository_tree import build_repository_tree


class RepositoryTreeTests(unittest.TestCase):
    def test_builds_safe_tree_and_marks_indexed_files(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "src").mkdir()
            (root / "src" / "app.py").write_text(
                "print('hello')\n",
                encoding="utf-8",
            )
            (root / "notes.txt").write_text("notes\n", encoding="utf-8")
            (root / ".env").write_text("SECRET=value\n", encoding="utf-8")
            (root / "node_modules").mkdir()
            (root / "node_modules" / "package.js").write_text(
                "ignored\n",
                encoding="utf-8",
            )

            tree = build_repository_tree(root)

        entries = {entry.path: entry for entry in tree.entries}
        self.assertIn("src", entries)
        self.assertTrue(entries["src/app.py"].indexed)
        self.assertEqual(entries["src/app.py"].language, "Python")
        self.assertIn("notes.txt", entries)
        self.assertFalse(entries["notes.txt"].indexed)
        self.assertNotIn(".env", entries)
        self.assertFalse(
            any(path.startswith("node_modules") for path in entries)
        )
        self.assertFalse(tree.truncated)

    def test_reports_when_tree_entry_limit_is_reached(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for index in range(4):
                (root / f"file_{index}.py").write_text(
                    f"value = {index}\n",
                    encoding="utf-8",
                )

            tree = build_repository_tree(root, max_entries=2)

        self.assertEqual(len(tree.entries), 2)
        self.assertTrue(tree.truncated)


if __name__ == "__main__":
    unittest.main()
