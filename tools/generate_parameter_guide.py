"""
Create / refresh the EIDAT parameter guide (the cross reference from source-data column
names to the parameter names you want displayed).

The guide is pre-filled with every source parameter name found in the Global Repo's
ProgramRequirements workbooks. Rows you already filled in are kept as they are.

Usage:
    python tools/generate_parameter_guide.py "<Global Repo>"
    python tools/generate_parameter_guide.py "<Global Repo>" --out "C:/somewhere/parameter_guide.csv"

Then fill in `displayed_parameter` for each source name and run Update Project.
(The same thing is available in the app: Project Parameters -> "Parameter Guide...".)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "EIDAT_App_Files"))

from ui_next import backend as be  # type: ignore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("global_repo", help="Global Repo (node root) whose ProgramRequirements workbooks are scanned.")
    ap.add_argument("--out", default="", help="Where to write the guide (default: user_inputs/parameter_guide.csv).")
    args = ap.parse_args()

    repo = Path(args.global_repo).expanduser()
    if not repo.is_dir():
        print(f"Not a folder: {repo}", file=sys.stderr)
        return 2
    result = be.td_generate_parameter_guide(repo, out_path=(Path(args.out) if args.out else None))
    print(f"Guide: {result['path']}")
    print(f"Scanned {len(result['workbooks'])} ProgramRequirements workbook(s).")
    print(
        f"Rows: {result['row_count']} (kept {result['kept_count']}, new {result['added_count']}, "
        f"still to fill in {result['unfilled_count']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
