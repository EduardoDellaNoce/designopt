# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""What information survives a table or archive round trip?

A comma-separated values (CSV) table lets another program read each
design and response as a row. A run archive keeps named arrays and
metadata together. Both files live in a temporary directory.

Try adding a response column. Inspect the arrays returned by run().
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from designoptrs import DesignBox, RunArchive, read_numeric_csv, sample_box, write_numeric_csv


def run() -> RunArchive:
    """Write and read a sample table and return the archive after both files are removed."""
    seed = 7
    rows = sample_box(DesignBox([-1, -1], [1, 1]), 8, seed=seed)
    responses = np.sum(rows**2, axis=1, keepdims=True)
    table = np.column_stack((rows, responses))
    archive = RunArchive({"designs": rows, "responses": responses}, metadata={"seed": seed})
    with TemporaryDirectory() as folder:
        csv = Path(folder) / "samples.csv"
        write_numeric_csv(csv, table.tolist())
        loaded = np.asarray(read_numeric_csv(csv), dtype=float)
        path = Path(folder) / "run.archive"
        archive.write(path)
        restored = RunArchive.read(path)
    np.testing.assert_allclose(loaded, table)
    np.testing.assert_array_equal(restored.arrays["designs"], rows)
    np.testing.assert_array_equal(restored.arrays["responses"], responses)
    np.testing.assert_equal(restored.metadata["seed"], seed)
    print("First table row", loaded[0])
    print("Archive arrays", list(restored.arrays), "metadata", restored.metadata)
    return restored


if __name__ == "__main__":
    run()
