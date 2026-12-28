"""Atomic UTF-8 CSV writing shared by analysis exporters."""

import csv
from itertools import islice
import os
from pathlib import Path
import tempfile


class NumericCsvRows:
    """Rows built exclusively from preformatted numbers and empty fields."""

    def __init__(self, *columns):
        # A short limit column must fail the write, never truncate a curve.
        self._rows = zip(*columns, strict=True)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._rows)

    def write_to(self, stream):
        # Numeric fields need no CSV quoting. Keep the default Excel line ending.
        lines = map(",".join, self._rows)
        while block := list(islice(lines, 4096)):
            stream.write("\r\n".join(block))
            stream.write("\r\n")


def write_csv_atomic(path, header, rows, *, sync_to_disk=True):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8-sig",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(header)
            if isinstance(rows, NumericCsvRows):
                rows.write_to(stream)
            else:
                writer.writerows(rows)
            stream.flush()
            if sync_to_disk:
                os.fsync(stream.fileno())
        os.replace(temporary_path, target)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
