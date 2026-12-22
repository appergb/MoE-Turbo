"""Run the repository lint as part of unittest discovery."""

import unittest
from pathlib import Path

from tools import lint_repo

ROOT = Path(__file__).resolve().parents[1]


class RepoLint(unittest.TestCase):
    def test_repository_lint_clean(self):
        problems = lint_repo.run(ROOT, ROOT.parent)
        self.assertEqual(problems, [], "\n".join(problems))


if __name__ == "__main__":
    unittest.main()
