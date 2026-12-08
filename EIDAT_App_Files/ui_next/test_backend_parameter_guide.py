from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from ui_next import backend as be
except Exception:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ui_next import backend as be


GUIDE_TEXT = """# comment line, ignored
displayed_parameter,preferred_units,ingested_parameter,program_title,asset_type,asset_specific_type,enabled,notes
Thrust,lbf,Thrust (lbf),,,,,
Thrust,lbf,F_thrust,,,,,
Chamber Pressure,psia,Pc,,,,,
Chamber Pressure (B),psia,Pc,Program B,,,,program specific
,,Spare Channel 7,,,,0,hide it
,,not filled in yet,,,,,
"""


def _row(ingested: str, program: str = "Program A", display: str = "", units: str = "") -> dict[str, object]:
    return {
        "program_title": program,
        "ingested_parameter": ingested,
        "displayed_parameter": display or ingested,
        "preferred_units": units,
    }


class TestParameterGuide(unittest.TestCase):
    def _write_guide(self, folder: Path, text: str = GUIDE_TEXT) -> Path:
        path = folder / "parameter_guide.csv"
        path.write_text(text, encoding="utf-8")
        return path

    def test_load_skips_comments_and_unfilled_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rows = be.load_td_parameter_guide(self._write_guide(Path(td)))
        self.assertEqual(
            [row["ingested_parameter"] for row in rows],
            ["Thrust (lbf)", "F_thrust", "Pc", "Pc", "Spare Channel 7"],
        )
        self.assertIs(rows[-1]["enabled"], False)
        self.assertIsNone(rows[0]["enabled"])
        self.assertEqual(be.load_td_parameter_guide(Path(td) / "missing.csv"), [])

    def test_apply_maps_listed_names_and_leaves_the_rest_alone(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            guide = be.load_td_parameter_guide(self._write_guide(Path(td)))
        applied = be.td_apply_parameter_guide(
            [
                _row("thrust_LBF", display="Some Earlier Manual Name"),  # punctuation / case insensitive
                _row("F_thrust"),
                _row("Pc"),
                _row("Pc", program="Program B"),
                _row("Spare Channel 7"),
                _row("Valve Temp", display="Valve Temperature", units="F"),
            ],
            guide_rows=guide,
        )
        by_key = {(row["program_title"], row["ingested_parameter"]): row for row in applied}
        self.assertEqual(by_key[("Program A", "thrust_LBF")]["displayed_parameter"], "Thrust")
        self.assertEqual(by_key[("Program A", "thrust_LBF")]["default_display_parameter"], "Thrust")
        self.assertEqual(by_key[("Program A", "thrust_LBF")]["preferred_units"], "lbf")
        self.assertEqual(by_key[("Program A", "F_thrust")]["displayed_parameter"], "Thrust")
        # Both source names now share one canonical parameter.
        self.assertEqual(
            be._td_program_parameter_canonical_id(by_key[("Program A", "thrust_LBF")]["displayed_parameter"]),
            be._td_program_parameter_canonical_id(by_key[("Program A", "F_thrust")]["displayed_parameter"]),
        )
        # Program-scoped guide row beats the global one for that program only.
        self.assertEqual(by_key[("Program A", "Pc")]["displayed_parameter"], "Chamber Pressure")
        self.assertEqual(by_key[("Program B", "Pc")]["displayed_parameter"], "Chamber Pressure (B)")
        # enabled-only row hides the parameter without renaming it.
        self.assertFalse(by_key[("Program A", "Spare Channel 7")]["enabled"])
        self.assertEqual(by_key[("Program A", "Spare Channel 7")]["displayed_parameter"], "Spare Channel 7")
        # Not in the guide: untouched.
        self.assertEqual(by_key[("Program A", "Valve Temp")]["displayed_parameter"], "Valve Temperature")
        self.assertEqual(by_key[("Program A", "Valve Temp")]["preferred_units"], "F")
        self.assertTrue(by_key[("Program A", "Valve Temp")]["enabled"])

    def test_generate_prefills_from_program_requirements_and_guide_then_drives_the_mapping(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            guide_path = Path(td) / "parameter_guide.csv"
            workbook = be.td_program_requirements_workbook_path_for(repo, "Program A")
            discovered = [
                _row("Thrust (lbf)", units="lbf"),
                _row("F_thrust"),
                _row("Pc", display="Chamber Pressure", units="psia"),
            ]
            with mock.patch.dict(os.environ, {"EIDAT_TD_PARAMETER_GUIDE": str(guide_path)}):
                be._td_program_requirements_write_workbook(
                    workbook,
                    program_title="Program A",
                    discovered_conditions=[],
                    discovered_parameter_mappings=discovered,
                )
                result = be.td_generate_parameter_guide(repo)
                self.assertEqual(Path(result["path"]), guide_path)
                self.assertEqual(result["added_count"], 3)
                self.assertEqual(result["unfilled_count"], 2)
                rows = {row[2]: row for row in self._read_guide_table(guide_path)}
                self.assertEqual(rows["Thrust (lbf)"][0], "")  # nothing cross-referenced yet -> blank to fill in
                self.assertEqual(rows["Thrust (lbf)"][1], "lbf")
                self.assertEqual(rows["Pc"][0], "Chamber Pressure")  # existing mapping offered as a start
                self.assertEqual(rows["Pc"][3], "Program A")

                # User fills the guide in (globally, for every program).
                guide_path.write_text(
                    "displayed_parameter,preferred_units,ingested_parameter,program_title,asset_type,asset_specific_type,enabled,notes\n"
                    "Thrust,lbf,Thrust (lbf),,,,,\n"
                    "Thrust,lbf,F_thrust,,,,,mine\n",
                    encoding="utf-8",
                )
                # Regenerating keeps the user's rows and only adds names not covered yet.
                again = be.td_generate_parameter_guide(repo)
                self.assertEqual(again["kept_count"], 2)
                self.assertEqual(again["added_count"], 1)
                table = self._read_guide_table(guide_path)
                self.assertIn(["Thrust", "lbf", "F_thrust", "", "", "", "", "mine"], table)
                self.assertEqual(sum(1 for row in table if row[2] == "F_thrust"), 1)

                # Next discovery: existing workbook rows are re-mapped by the guide.
                be._td_program_requirements_write_workbook(
                    workbook,
                    program_title="Program A",
                    discovered_conditions=[],
                    discovered_parameter_mappings=discovered,
                )
                mapped = {
                    row["ingested_parameter"]: row
                    for row in be._td_program_requirements_read_parameter_mappings(workbook)
                }
            self.assertEqual(mapped["Thrust (lbf)"]["displayed_parameter"], "Thrust")
            self.assertEqual(mapped["F_thrust"]["displayed_parameter"], "Thrust")
            self.assertEqual(mapped["F_thrust"]["preferred_units"], "lbf")
            self.assertEqual(mapped["Pc"]["displayed_parameter"], "Chamber Pressure")

    @staticmethod
    def _read_guide_table(path: Path) -> list[list[str]]:
        import csv

        lines = [
            line
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        return list(csv.reader(lines))[1:]


if __name__ == "__main__":
    unittest.main()
