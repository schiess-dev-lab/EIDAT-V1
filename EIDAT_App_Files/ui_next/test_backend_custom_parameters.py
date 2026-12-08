from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from ui_next import backend as be
    from ui_next import td_custom_parameters as tcp
except Exception:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ui_next import backend as be
    from ui_next import td_custom_parameters as tcp


def _have_openpyxl() -> bool:
    try:
        import openpyxl  # type: ignore  # noqa: F401
    except Exception:
        return False
    return True


class TestCustomParameterExpressions(unittest.TestCase):
    def test_brackets_bare_names_and_power(self) -> None:
        import numpy as np  # type: ignore

        compiled = tcp.compile_expression("[Thrust (lbf)] / ([Chamber Pressure] * A_throat) + 2^3")
        self.assertEqual(compiled.refs, ["Thrust (lbf)", "Chamber Pressure", "A_throat"])
        result = compiled.evaluate(
            {
                "thrustlbf": np.array([10.0, 20.0]),
                "chamberpressure": np.array([5.0, 10.0]),
                "athroat": 2.0,
            }
        )
        self.assertEqual(list(result), [9.0, 9.0])

    def test_functions_and_constants(self) -> None:
        import numpy as np  # type: ignore

        self.assertAlmostEqual(tcp.compile_expression("sqrt(16) + abs(-2) + pi").evaluate({}), 6.0 + 3.141592653589793)
        self.assertEqual(tcp.compile_expression("mean([a])").evaluate({"a": np.array([1.0, 2.0, 6.0])}), 3.0)
        self.assertEqual(
            list(tcp.compile_expression("max([a], 2)").evaluate({"a": np.array([1.0, 2.0, 6.0])})),
            [2.0, 2.0, 6.0],
        )
        self.assertEqual(tcp.compile_expression("max([a])").evaluate({"a": np.array([1.0, 2.0, 6.0])}), 6.0)

    def test_rejects_anything_that_is_not_math(self) -> None:
        for bad in (
            "",
            "__import__('os').system('x')",
            "[a].real",
            "[a] if 1 else 2",
            "open('x')",
            "[a] + 'text'",
            "[a",
            "lambda: 1",
        ):
            with self.subTest(expression=bad):
                with self.assertRaises(tcp.TDCustomParameterError):
                    tcp.compile_expression(bad)

    def test_validation_reports_user_problems(self) -> None:
        errors = tcp.validate_definitions(
            [
                {"name": "A_throat", "kind": "constant", "value": 1.5},
                {"name": "A_throat", "kind": "constant", "value": 1.6},
                {"name": "Thrust", "kind": "constant", "value": 1.0},
                {"name": "Cf", "kind": "equation", "expression": "[Thrust] / [Nope]"},
                {"name": "Loop A", "kind": "equation", "expression": "[Loop B] + 1"},
                {"name": "Loop B", "kind": "equation", "expression": "[Loop A] + 1"},
                {"name": "No Value", "kind": "constant"},
            ],
            source_parameter_names=["Thrust"],
        )
        text = "\n".join(errors)
        self.assertIn("defined twice", text)
        self.assertIn("already exists in the test data", text)
        self.assertIn("'Nope' is not a known parameter", text)
        self.assertIn("enter a numeric value", text)

        loop_errors = tcp.validate_definitions(
            [
                {"name": "Loop A", "kind": "equation", "expression": "[Loop B] + 1"},
                {"name": "Loop B", "kind": "equation", "expression": "[Loop A] + 1"},
            ]
        )
        self.assertTrue(any("loop" in item for item in loop_errors))

    def test_most_specific_definition_wins(self) -> None:
        plan = tcp.DefinitionPlan(
            [
                {"name": "K", "kind": "constant", "value": 1.0},
                {"name": "K", "kind": "constant", "value": 2.0, "serial": "SN2"},
                {"name": "K", "kind": "constant", "value": 3.0, "serial": "SN2", "run_type": "SS"},
                {"name": "K", "kind": "constant", "value": 9.0, "serial": "SN9", "enabled": False},
            ]
        )
        self.assertEqual(plan.pick("k", serial="SN1", run_type="PM")["value"], 1.0)
        self.assertEqual(plan.pick("k", serial="SN2", run_type="PM")["value"], 2.0)
        self.assertEqual(plan.pick("k", serial="SN2", run_type="Steady State")["value"], 3.0)
        self.assertEqual(plan.pick("k", serial="SN9", run_type="PM")["value"], 1.0)

    def test_signature_ignores_disabled_and_is_blank_when_empty(self) -> None:
        self.assertEqual(tcp.definitions_signature([]), "")
        self.assertEqual(tcp.definitions_signature([{"name": "K", "value": 1, "enabled": False}]), "")
        first = tcp.definitions_signature([{"name": "K", "value": 1}])
        self.assertTrue(first)
        self.assertNotEqual(first, tcp.definitions_signature([{"name": "K", "value": 2}]))


class TestCustomParametersRawCache(unittest.TestCase):
    """Drive the raw-cache writer directly with a hand-built cache."""

    def _add_curve(self, conn, run: str, name: str, obs: str, serial: str, program: str, xs, ys) -> None:
        conn.execute(
            """
            INSERT INTO td_curves_raw
            (run_name, y_name, x_name, observation_id, serial, x_json, y_json, n_points, source_mtime_ns, computed_epoch_ns, program_title, source_run_name)
            VALUES (?, ?, 'Time', ?, ?, ?, ?, ?, 1, 1, ?, ?)
            """,
            (run, name, obs, serial, json.dumps(xs), json.dumps(ys), len(xs), program, run),
        )

    def _build_raw(self, root: Path) -> Path:
        raw_path = be.td_raw_cache_db_path_for(root)
        with sqlite3.connect(str(raw_path)) as conn:
            be._ensure_test_data_raw_cache_tables(conn)
            # Program A names chamber pressure "Pc"; Program B names it "Chamber Press" and
            # samples it on different rows than thrust.
            self._add_curve(conn, "PM1", "Pc", "a_pm", "SN1", "Program A", [0, 1, 2], [100.0, 100.0, 100.0])
            self._add_curve(conn, "PM1", "thrust", "a_pm", "SN1", "Program A", [0, 1, 2], [10.0, 20.0, 30.0])
            self._add_curve(conn, "SS1", "Pc", "a_ss", "SN1", "Program A", [0, 1], [200.0, 200.0])
            self._add_curve(conn, "SS1", "thrust", "a_ss", "SN1", "Program A", [0, 1], [40.0, 80.0])
            self._add_curve(conn, "PM1", "Chamber Press", "b_pm", "SN2", "Program B", [0, 2], [50.0, 150.0])
            self._add_curve(conn, "PM1", "thrust", "b_pm", "SN2", "Program B", [0, 1, 2], [10.0, 20.0, 30.0])
            self._add_curve(conn, "PM1", "thrust", "c_pm", "SN3", "Program A", [0, 1], [1.0, 2.0])
            for obs, run, serial, run_type in (
                ("a_pm", "PM1", "SN1", "PM"),
                ("a_ss", "SS1", "SN1", "SS"),
                ("b_pm", "PM1", "SN2", "Pulse Mode"),
                ("c_pm", "PM1", "SN3", "PM"),
            ):
                conn.execute(
                    "INSERT INTO td_raw_condition_observations(observation_id, run_name, serial, run_type, computed_epoch_ns) VALUES (?, ?, ?, ?, 1)",
                    (obs, run, serial, run_type),
                )
            conn.commit()
        return raw_path

    @staticmethod
    def _resolver(_project_dir, _impl_db, _workbook_path):
        shown = {"pc": "Chamber Pressure", "chamberpress": "Chamber Pressure", "thrust": "Thrust"}
        return lambda raw, _program, _serial: shown.get(be._td_param_norm_name(raw), raw)

    def _curves(self, raw_path: Path, name: str) -> dict[str, tuple[list[float], list[float]]]:
        with sqlite3.connect(str(raw_path)) as conn:
            rows = conn.execute(
                "SELECT observation_id, x_json, y_json FROM td_curves_raw WHERE y_name=? ORDER BY observation_id",
                (name,),
            ).fetchall()
        return {str(obs): (json.loads(xs), json.loads(ys)) for obs, xs, ys in rows}

    def test_displayed_names_scope_and_alignment(self) -> None:
        from unittest import mock

        definitions = [
            {"name": "A_throat", "kind": "constant", "value": 2.0, "units": "in^2"},
            {"name": "A_throat", "kind": "constant", "value": 5.0, "serial": "SN1", "run_type": "SS"},
            {"name": "Cf", "kind": "equation", "expression": "[Thrust] / ([Chamber Pressure] * [A_throat])"},
            {"name": "Pc Peak", "kind": "equation", "expression": "max([Chamber Pressure])", "run_type": "PM"},
        ]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            raw_path = self._build_raw(root)
            with mock.patch.object(be, "_td_custom_parameters_display_resolver", self._resolver):
                summary = be._td_custom_parameters_apply_to_raw_cache(root, raw_path, definitions=definitions)

                area = self._curves(raw_path, "A_throat")
                self.assertEqual(area["a_pm"], ([0, 1, 2], [2.0, 2.0, 2.0]))
                self.assertEqual(area["a_ss"][1], [5.0, 5.0], "serial + SS row beats the all-serials row")
                self.assertEqual(area["c_pm"][1], [2.0, 2.0])

                cf = self._curves(raw_path, "Cf")
                self.assertEqual(cf["a_pm"][1], [0.05, 0.1, 0.15])
                self.assertEqual(cf["a_ss"][1], [0.04, 0.08])
                # Program B: other raw name, pressure interpolated onto the thrust rows.
                self.assertEqual(cf["b_pm"][0], [0, 1, 2])
                self.assertEqual([round(v, 6) for v in cf["b_pm"][1]], [0.1, 0.1, 0.1])
                self.assertNotIn("c_pm", cf, "no chamber pressure in that sequence")

                peak = self._curves(raw_path, "Pc Peak")
                self.assertEqual(set(peak), {"a_pm", "b_pm"}, "PM only")
                self.assertEqual(peak["b_pm"][1], [150.0, 150.0])

                skipped = {(item["name"], item["reason"]): item["sequences"] for item in summary["skipped"]}
                self.assertEqual(skipped[("Cf", "'Chamber Pressure' is not available in the sequence")], 1)
                self.assertEqual(summary["curves_written"], 4 + 3 + 2)

                with sqlite3.connect(str(raw_path)) as conn:
                    catalog = conn.execute(
                        "SELECT units, source_kind FROM td_raw_curve_catalog WHERE run_name='PM1' AND parameter_name='A_throat'"
                    ).fetchone()
                self.assertEqual(tuple(catalog), ("in^2", be.TD_CUSTOM_PARAMETER_SOURCE_KIND))

                # Re-applying replaces (never duplicates), and a same-named measured parameter is never touched.
                summary = be._td_custom_parameters_apply_to_raw_cache(
                    root,
                    raw_path,
                    definitions=[{"name": "thrust", "kind": "constant", "value": 0.0}],
                )
                self.assertEqual(summary["curves_removed"], 9)
                self.assertEqual(summary["curves_written"], 0)
                self.assertEqual(self._curves(raw_path, "Cf"), {})
                self.assertEqual(self._curves(raw_path, "thrust")["a_pm"][1], [10.0, 20.0, 30.0])
                summary = be._td_custom_parameters_apply_to_raw_cache(root, raw_path, definitions=[])
                self.assertEqual(self._curves(raw_path, "thrust")["a_pm"][1], [10.0, 20.0, 30.0])
                self.assertEqual(len(self._curves(raw_path, "thrust")), 4)


class TestCustomParameterLinks(TestCustomParametersRawCache):
    """Serials and measured parameters are linked to the latest saved project state."""

    SOURCES = [
        {"name": "Chamber Pressure", "raw_names": ["Pc", "Chamber Press"]},
        {"name": "Thrust", "raw_names": ["thrust"]},
    ]

    @staticmethod
    def _mappings(pressure_name: str) -> list[dict[str, object]]:
        return [
            {"program_title": "Program A", "ingested_parameter": "Pc", "displayed_parameter": pressure_name},
            {"program_title": "Program B", "ingested_parameter": "Chamber Press", "displayed_parameter": pressure_name},
            {"program_title": "", "ingested_parameter": "thrust", "displayed_parameter": "Thrust"},
            {"program_title": "", "ingested_parameter": "mdot", "displayed_parameter": "Mass Flow", "preferred_units": "lbm/s"},
            {"program_title": "", "ingested_parameter": "Cf", "displayed_parameter": "Cf"},
        ]

    def test_rewrite_references(self) -> None:
        self.assertEqual(
            tcp.rewrite_references("[Thrust] / ([chamber pressure]*A_throat) + sqrt(Thrust)", {"Chamber Pressure": "Pc", "thrust": "F"}),
            "[F] / ([Pc]*A_throat) + sqrt([F])",
        )
        self.assertEqual(tcp.rewrite_references("max(a, 1e5) * pi", {"max": "x", "e5": "x", "pi": "x"}), "max(a, 1e5) * pi")

    def test_relink_records_links_and_follows_renames(self) -> None:
        rows, changes = tcp.relink_definitions(
            [
                {"name": "A_throat", "kind": "constant", "value": 2.0},
                {"name": "Cf", "kind": "equation", "expression": "[Thrust] / ([Chamber Pressure] * [A_throat])"},
            ],
            self.SOURCES,
        )
        self.assertEqual(changes, [])
        self.assertEqual(
            rows[1]["links"],
            {
                "thrust": {"name": "Thrust", "raw_names": ["thrust"]},
                "chamberpressure": {"name": "Chamber Pressure", "raw_names": ["Chamber Press", "Pc"]},
            },
        )
        self.assertEqual(rows[0]["links"], {})

        renamed = [{"name": "P Chamber", "raw_names": ["Pc", "Chamber Press"]}, self.SOURCES[1]]
        rows, changes = tcp.relink_definitions(rows, renamed)
        self.assertEqual(rows[1]["expression"], "[Thrust] / ([P Chamber] * [A_throat])")
        self.assertEqual(sorted(rows[1]["links"]), ["pchamber", "thrust"])
        self.assertEqual(len(changes), 1)
        self.assertIn("[P Chamber]", changes[0])
        # Stable once followed, and untouched when the list of measured parameters is unknown.
        self.assertEqual(tcp.relink_definitions(rows, renamed)[1], [])
        kept, changes = tcp.relink_definitions(rows, [])
        self.assertEqual((kept[1]["expression"], kept[1]["links"], changes), (rows[1]["expression"], rows[1]["links"], []))
        # Split into two different names: ambiguous, so the equation is left alone.
        split = [{"name": "Pc A", "raw_names": ["Pc"]}, {"name": "Pc B", "raw_names": ["Chamber Press"]}, self.SOURCES[1]]
        kept, changes = tcp.relink_definitions(rows, split)
        self.assertEqual((kept[1]["expression"], changes), (rows[1]["expression"], []))
        self.assertIn("pchamber", kept[1]["links"])

    def test_lists_come_from_saved_state_and_equations_follow_saved_renames(self) -> None:
        from unittest import mock

        definitions = [
            {"name": "A_throat", "kind": "constant", "value": 2.0},
            {"name": "Cf", "kind": "equation", "expression": "[Thrust] / ([Chamber Pressure] * [A_throat])"},
        ]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            raw_path = self._build_raw(root)
            saved_names = {"pressure": "Chamber Pressure"}
            with mock.patch.object(
                be, "load_td_repo_parameter_mappings", side_effect=lambda *_a, **_k: self._mappings(saved_names["pressure"])
            ), mock.patch.object(be, "_td_custom_parameters_saved_serials", return_value={"SN1", "SN4"}):
                context = be.td_custom_parameter_builder_context(root, None)
                self.assertEqual(context["serials"], ["SN1", "SN2", "SN3", "SN4"])
                self.assertEqual(context["pending_serials"], ["SN4"], "saved in the project, not in the cache yet")
                listed = {item["name"]: item for item in context["parameters"]}
                self.assertEqual(sorted(listed), ["Cf", "Chamber Pressure", "Mass Flow", "Thrust"])
                self.assertEqual(listed["Chamber Pressure"]["raw_names"], ["Chamber Press", "Pc"])
                self.assertTrue(listed["Thrust"]["in_cache"])
                self.assertEqual((listed["Mass Flow"]["in_cache"], listed["Mass Flow"]["units"]), (False, "lbm/s"))

                with self.assertRaises(RuntimeError) as ctx:
                    be.save_td_custom_parameters(
                        root, [{"name": "Bad", "kind": "equation", "expression": "[Thrust] * [Nope]"}]
                    )
                self.assertIn("'Nope' is not a known parameter", str(ctx.exception))

                saved = be.save_td_custom_parameters(root, definitions)
                self.assertEqual(sorted(saved[1]["links"]), ["chamberpressure", "thrust"])
                # Its own name in the saved mappings (written there after an earlier apply) is not a source.
                context = be.td_custom_parameter_builder_context(root, None)
                self.assertNotIn("Cf", [item["name"] for item in context["parameters"]])
                be._td_custom_parameters_apply_to_raw_cache(root, raw_path)
                before = self._curves(raw_path, "Cf")
                self.assertEqual(set(before), {"a_pm", "a_ss", "b_pm"})

                # The measured parameter is renamed and saved; nothing is applied yet.
                saved_names["pressure"] = "P Chamber"
                check = be.td_check_custom_parameters(root, None, be.load_td_custom_parameters(root))
                self.assertEqual(check["errors"], [])
                self.assertEqual({item["name"]: item["sequences"] for item in check["results"]}["Cf"], 3)
                self.assertIn("Chamber Pressure", be.load_td_custom_parameters(root)[1]["expression"], "Check must not write")

                summary = be._td_custom_parameters_apply_to_raw_cache(root, raw_path)
                self.assertEqual(len(summary["relinked"]), 1)
                self.assertEqual(self._curves(raw_path, "Cf"), before)
                stored = be.load_td_custom_parameters(root)
                self.assertEqual(stored[1]["expression"], "[Thrust] / ([P Chamber] * [A_throat])")

                saved_names["pressure"] = "Pc"
                context = be.td_custom_parameter_builder_context(root, None)
                self.assertEqual(len(context["relinked"]), 1)
                self.assertEqual(context["definitions"][1]["expression"], "[Thrust] / ([Pc] * [A_throat])")
                self.assertEqual(be.load_td_custom_parameters(root)[1]["expression"], "[Thrust] / ([Pc] * [A_throat])")

                # Without a cache the pick lists still come from the saved settings.
                context = be.td_custom_parameter_builder_context(root / "no_cache_project", None)
                self.assertFalse(context["cache_ready"])
                self.assertEqual(context["serials"], ["SN1", "SN4"])
                self.assertEqual([item["name"] for item in context["parameters"]], ["Cf", "Mass Flow", "Pc", "Thrust"])
                self.assertFalse(any(item["in_cache"] for item in context["parameters"]))

    def test_saved_serials_use_the_saved_project_selection(self) -> None:
        from unittest import mock

        docs = [
            {"metadata_rel": "a/meta.json", "serial_number": "SN8"},
            {"metadata_rel": "b/meta.json", "serial_number": "SN9"},
            {"metadata_rel": "c/meta.json", "serial_number": "SN10"},
        ]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            with mock.patch.object(be, "_project_selected_metadata_rels", return_value={"A/meta.json", "c/meta.json"}), \
                    mock.patch.object(be, "_td_project_global_repo", return_value=root), \
                    mock.patch.object(be, "read_eidat_index_documents", return_value=docs):
                self.assertEqual(be._td_custom_parameters_saved_serials(root, None, None), {"SN8", "SN10"})


@unittest.skipUnless(_have_openpyxl(), "openpyxl not installed")
class TestCustomParametersInProjectCache(unittest.TestCase):
    THRUST = {"SN1": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0], "SN2": [12.0, 24.0, 36.0, 48.0, 60.0, 72.0]}

    def _make_source_sqlite(self, path: Path, thrust: list[float]) -> None:
        with sqlite3.connect(str(path)) as conn:
            conn.execute(
                'CREATE TABLE "sheet__RunA" (excel_row INTEGER NOT NULL, "Time" REAL, "feed pressure" REAL, thrust REAL)'
            )
            conn.executemany(
                'INSERT INTO "sheet__RunA"(excel_row,"Time","feed pressure",thrust) VALUES(?,?,?,?)',
                [(index + 1, float(index), 100.0, value) for index, value in enumerate(thrust)],
            )
            conn.commit()

    def _build_project(self, root: Path) -> Path:
        docs = []
        for serial, thrust in self.THRUST.items():
            src = root / f"src_{serial}.sqlite3"
            self._make_source_sqlite(src, thrust)
            docs.append({"serial_number": serial, "excel_sqlite_rel": str(src)})
        wb_path = root / "project.xlsx"
        param_defs = [{"name": "thrust", "units": "lbf"}, {"name": "feed pressure", "units": "psia"}]
        be._write_test_data_trending_workbook(
            wb_path,
            global_repo=root,
            serials=list(self.THRUST),
            docs=docs,
            config={
                "description": "custom parameter test",
                "data_group": "Excel Data",
                "columns": [dict(item, range_min=None, range_max=None) for item in param_defs],
                "statistics": ["mean", "min", "max", "std"],
                "statistics_ignore_first_n": 0,
                "performance_plotters": [],
                "sheet_name": None,
                "header_row": 0,
            },
        )
        be._write_td_support_workbook(
            be.td_support_workbook_path_for(wb_path, project_dir=root),
            sequence_names=["RunA"],
            param_defs=param_defs,
        )
        return wb_path

    def _metric(self, root: Path, table: str, column: str, stat: str = "mean") -> dict[str, float]:
        with sqlite3.connect(str(root / be.EIDAT_PROJECT_IMPLEMENTATION_DB)) as conn:
            rows = conn.execute(
                f"SELECT serial, value_num FROM {table} WHERE column_name=? AND stat=? ORDER BY serial",
                (column, stat),
            ).fetchall()
        return {str(serial): float(value) for serial, value in rows if value is not None}

    DEFINITIONS = [
        {"name": "A_throat", "units": "in^2", "kind": "constant", "value": 2.0},
        {"name": "A_throat", "units": "in^2", "kind": "constant", "value": 4.0, "serial": "SN2"},
        {"name": "Cf", "units": "-", "kind": "equation", "expression": "[thrust] / ([feed pressure] * [A_throat])"},
    ]

    def test_full_rebuild_logs_custom_parameters_like_measured_ones(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            wb_path = self._build_project(root)
            be.save_td_custom_parameters(root, self.DEFINITIONS, workbook_path=wb_path)

            payload = be.sync_test_data_project_cache(root, wb_path, rebuild=True)
            summary = dict(payload.get("custom_parameters") or {})
            self.assertEqual(summary.get("error"), None)
            self.assertEqual(summary.get("curves_written"), 4)

            thrust_mean = self._metric(root, "td_metrics_calc", "thrust")
            self.assertEqual(self._metric(root, "td_metrics_calc", "A_throat"), {"SN1": 2.0, "SN2": 4.0})
            cf_mean = self._metric(root, "td_metrics_calc", "Cf")
            self.assertAlmostEqual(cf_mean["SN1"], thrust_mean["SN1"] / (100.0 * 2.0))
            self.assertAlmostEqual(cf_mean["SN2"], thrust_mean["SN2"] / (100.0 * 4.0))
            self.assertEqual(set(self._metric(root, "td_metrics_calc_sequences", "Cf")), {"SN1", "SN2"})
            self.assertEqual(self._metric(root, "td_metrics_calc", "A_throat", "std"), {"SN1": 0.0, "SN2": 0.0})

            with sqlite3.connect(str(root / be.EIDAT_PROJECT_IMPLEMENTATION_DB)) as conn:
                calc_columns = {
                    str(name): str(units or "")
                    for name, units in conn.execute("SELECT name, units FROM td_columns_calc").fetchall()
                }
            self.assertEqual(calc_columns.get("Cf"), "-")
            self.assertEqual(calc_columns.get("A_throat"), "in^2")

            # Usable in the GUI like any other parameter: selectors and curve plots.
            context = be.td_load_parameter_runtime_context(root, root / be.EIDAT_PROJECT_IMPLEMENTATION_DB)
            labels = {
                str(option.get("label") or option.get("display_name") or "").split(" (")[0]
                for option in be.td_build_parameter_selector_options(context)
            }
            self.assertIn("thrust", labels)
            self.assertIn("Cf", labels)
            self.assertIn("A_throat", labels)
            curves = be.td_load_curves(root / be.EIDAT_PROJECT_IMPLEMENTATION_DB, "RunA", "Cf", "Time")
            self.assertEqual({str(item.get("serial")) for item in curves}, {"SN1", "SN2"})

            # A second update with nothing changed must not recompute.
            again = be.sync_test_data_project_cache(root, wb_path)
            self.assertEqual(again.get("mode"), "noop")
            self.assertNotIn("custom_parameters", again)

    def test_edit_apply_and_remove_without_re_reading_sources(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            wb_path = self._build_project(root)
            be.sync_test_data_project_cache(root, wb_path, rebuild=True)
            self.assertEqual(self._metric(root, "td_metrics_calc", "Cf"), {})

            context = be.td_custom_parameter_builder_context(root, wb_path)
            self.assertTrue(context["cache_ready"])
            self.assertEqual(context["serials"], ["SN1", "SN2"])
            self.assertEqual([item["name"] for item in context["parameters"]], ["feed pressure", "thrust"])

            check = be.td_check_custom_parameters(root, wb_path, self.DEFINITIONS)
            self.assertEqual(check["errors"], [])
            by_name = {item["name"]: item for item in check["results"]}
            self.assertEqual(by_name["Cf"]["sequences"], 2)
            self.assertEqual(by_name["Cf"]["serials"], ["SN1", "SN2"])
            self.assertEqual(self._metric(root, "td_metrics_calc", "Cf"), {}, "Check must not write")

            self.assertFalse(be.td_custom_parameters_pending(root))
            be.save_td_custom_parameters(root, self.DEFINITIONS, workbook_path=wb_path)
            self.assertTrue(be.td_custom_parameters_pending(root), "saved but not in the cache yet")
            be.td_apply_custom_parameters(root, wb_path)
            self.assertFalse(be.td_custom_parameters_pending(root))
            self.assertEqual(set(self._metric(root, "td_metrics_calc", "Cf")), {"SN1", "SN2"})
            # Every Trend / Analyze selector lists them once applied.
            db_path = root / be.EIDAT_PROJECT_IMPLEMENTATION_DB
            runtime = be.td_load_parameter_runtime_context(root, db_path)
            for surface in ("metrics", "performance", "curves"):
                shown = {str(o.get("display_name")) for o in be.td_build_parameter_selector_options(runtime, surface=surface)}
                self.assertTrue({"A_throat", "Cf"} <= shown, surface)
            for lister in (be.td_list_metric_y_columns, be.td_list_raw_y_columns, be.td_list_y_columns):
                self.assertTrue({"A_throat", "Cf"} <= {str(c["name"]) for c in lister(db_path, "RunA")}, lister.__name__)
            self.assertTrue({"A_throat", "Cf"} <= {str(c["name"]) for c in be.td_list_curve_y_columns(db_path, "RunA", "Time")})
            # Custom names are not offered as "source" names once applied.
            context = be.td_custom_parameter_builder_context(root, wb_path)
            self.assertEqual([item["name"] for item in context["parameters"]], ["feed pressure", "thrust"])

            # Restrict to one serial through Update Project (no source change -> noop + custom refresh).
            edited = [dict(item) for item in self.DEFINITIONS]
            edited[2]["serial"] = "SN2"
            be.save_td_custom_parameters(root, edited, workbook_path=wb_path)
            payload = be.sync_test_data_project_cache(root, wb_path)
            self.assertEqual(payload.get("mode"), "noop")
            self.assertEqual(dict(payload.get("custom_parameters") or {}).get("curves_written"), 3)
            self.assertEqual(set(self._metric(root, "td_metrics_calc", "Cf")), {"SN2"})

            # Removing every definition removes the derived data and leaves the measured data alone.
            be.save_td_custom_parameters(root, [], workbook_path=wb_path)
            be.td_apply_custom_parameters(root, wb_path)
            self.assertEqual(self._metric(root, "td_metrics_calc", "Cf"), {})
            self.assertEqual(self._metric(root, "td_metrics_calc", "A_throat"), {})
            self.assertEqual(set(self._metric(root, "td_metrics_calc", "thrust")), {"SN1", "SN2"})
            with sqlite3.connect(str(be.td_raw_cache_db_path_for(root))) as conn:
                names = {str(row[0]) for row in conn.execute("SELECT DISTINCT y_name FROM td_curves_raw").fetchall()}
                tables = {
                    str(row[0])
                    for row in conn.execute("SELECT name FROM sqlite_master WHERE name GLOB 'td_raw__*'").fetchall()
                }
            self.assertEqual(names, {"feed pressure", "thrust"})
            self.assertFalse(any("cf" in name or "a_throat" in name for name in tables), tables)

    def test_save_rejects_bad_definitions_and_reports_unresolved_inputs(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            wb_path = self._build_project(root)
            be.sync_test_data_project_cache(root, wb_path, rebuild=True)

            with self.assertRaises(RuntimeError) as ctx:
                be.save_td_custom_parameters(
                    root,
                    [{"name": "thrust", "kind": "constant", "value": 1.0}],
                    workbook_path=wb_path,
                )
            self.assertIn("already exists in the test data", str(ctx.exception))
            self.assertFalse(be.td_custom_parameters_path(root).exists())

            check = be.td_check_custom_parameters(
                root,
                wb_path,
                [{"name": "Bad", "kind": "equation", "expression": "[thrust] / [Chamber Pressure]"}],
            )
            self.assertIn("'Chamber Pressure' is not a known parameter", "\n".join(check["errors"]))

            # Stored file is plain JSON the user can read.
            be.save_td_custom_parameters(root, self.DEFINITIONS, workbook_path=wb_path)
            stored = json.loads(be.td_custom_parameters_path(root).read_text(encoding="utf-8"))
            self.assertEqual([item["name"] for item in stored["parameters"]], ["A_throat", "A_throat", "Cf"])


if __name__ == "__main__":
    unittest.main()
