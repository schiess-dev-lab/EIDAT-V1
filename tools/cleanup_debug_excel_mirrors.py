"""
Remove debug-only Excel mirrors that EIDAT generated next to its SQLite files.

Nothing in EIDAT reads these files back; they are full copies of data that already
lives in the SQLite next to them (and in the original source file). Only these are
matched, anywhere under the given root:

  1. `<name>.sqlite3.xlsx`             - one-to-one SQLite mirror
  2. `<name>.xlsx` beside `<name>.sqlite3`, inside `Test Data File Extractions/`
                                        - rebuilt TD workbook (per source bundle / per serial)
  3. `implementation_trending.xlsx`, `test_data_raw_cache.xlsx`, `test_data_raw_points.xlsx`
     beside the project SQLite they mirror

Original source files, project workbooks, support workbooks, SQLite files and
metadata are never touched.

Usage:
    python tools/cleanup_debug_excel_mirrors.py "<Global Repo or node root>"            # dry run
    python tools/cleanup_debug_excel_mirrors.py "<Global Repo or node root>" --delete   # delete
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

TD_EXTRACTIONS_DIRNAME = "test data file extractions"
PROJECT_MIRRORS = {
    "implementation_trending.xlsx": "implementation_trending.sqlite3",
    "test_data_raw_cache.xlsx": "test_data_raw_cache.sqlite3",
    "test_data_raw_points.xlsx": "test_data_raw_cache.sqlite3",
}
SKIP_DIRS = {".git", ".venv", "__pycache__", "lib", "site-packages"}


def find_mirrors(root: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d.casefold() not in SKIP_DIRS]
        names = {name.casefold() for name in filenames}
        in_td_extractions = TD_EXTRACTIONS_DIRNAME in {part.casefold() for part in Path(dirpath).parts}
        for name in filenames:
            low = name.casefold()
            if not low.endswith(".xlsx") or low.startswith("~$"):
                continue
            if low.endswith(".sqlite3.xlsx"):
                match = low[: -len(".xlsx")] in names
            elif low in PROJECT_MIRRORS:
                match = PROJECT_MIRRORS[low] in names
            else:
                match = in_td_extractions and (low[: -len(".xlsx")] + ".sqlite3") in names
            if match:
                found.append(Path(dirpath) / name)
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="Global Repo / node root (or an `EIDAT Support` folder) to clean.")
    ap.add_argument("--delete", action="store_true", help="Actually delete. Without this, only lists what would go.")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    if not root.is_dir():
        print(f"Not a folder: {root}", file=sys.stderr)
        return 2

    total = 0
    removed = 0
    failed = 0
    for path in find_mirrors(root):
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        total += size
        print(f"{size / 1048576:10.1f} MB  {path}")
        if args.delete:
            try:
                path.unlink()
                removed += 1
            except OSError as exc:
                failed += 1
                print(f"    could not delete: {exc}", file=sys.stderr)

    verb = f"deleted {removed} file(s)" if args.delete else "dry run - nothing deleted (add --delete)"
    print(f"\n{total / 1048576:.1f} MB in debug Excel mirrors; {verb}.")
    if failed:
        print(f"{failed} file(s) could not be deleted (open in Excel?).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
