# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check report numbering and changelog reminders with small local fixtures."""

import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.new_report import reserve_report
from tools.review_changelog import affected_products, unreleased_entries


class ReviewHelperTests(unittest.TestCase):
    """Protect the decisions that affect concurrent writers and change reviewers."""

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

    def test_product_changes_exclude_tooling_and_tests(self) -> None:
        """A binding change must only prompt a review of its own product."""
        paths = [
            "designoptpy/packages/example/tests/test_case.py",
            "designoptrs/python/designoptrs/example.py",
        ]
        self.assertEqual(affected_products(paths), {"designoptrs"})
        paths = ["designoptrs/crates/xtask/src/main.rs", "designoptpy/apps/demo/src/demo.py"]
        self.assertEqual(affected_products(paths), {"designoptpy"})

    def test_old_release_edits_do_not_count_as_new_entries(self) -> None:
        """An edit to an old release must not suppress a reminder."""
        text = "## Unreleased\n\n- New option.\n\n## 1.0\n\n- Earlier change.\n"
        self.assertEqual(unreleased_entries(text), {"New option."})
