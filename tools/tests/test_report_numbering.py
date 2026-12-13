# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check report numbering when writers reserve folders concurrently."""

import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.new_report import reserve_report


class ReportNumberingTests(unittest.TestCase):
    """Check that each report gets its own daily index."""

    def test_reserved_index_is_skipped_for_another_report_name(self) -> None:
        """A simultaneous writer must not reuse a reserved number under a different name."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            day = date(2026, 12, 13)
            (root / f"{day}-001_first").mkdir()
            (root / f".{day}-002").mkdir()
            report = reserve_report(root, day, "review")
            self.assertTrue(report.is_dir())
            self.assertEqual(report.name, f"{day}-003_review")
            with self.assertRaises(ValueError):
                reserve_report(root, day, "../escape")
