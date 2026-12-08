import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


try:
    from PySide6 import QtWidgets
    from ui_next import backend as be
    from ui_next.qt_main import MainWindow, ProjectTaskWorker, TDCustomParameterBuilderWidget, TDParameterNormalizationDialog
except Exception:  # pragma: no cover - optional dependency guard for local runs
    QtWidgets = None  # type: ignore[assignment]
    be = None  # type: ignore[assignment]
    MainWindow = None  # type: ignore[assignment]
    ProjectTaskWorker = None  # type: ignore[assignment]
    TDCustomParameterBuilderWidget = None  # type: ignore[assignment]
    TDParameterNormalizationDialog = None  # type: ignore[assignment]


def _start_worker_sync(worker) -> None:
    worker.run()


def _context(definitions: list[dict[str, object]] | None = None) -> dict[str, object]:
    return {
        "path": "td_custom_parameters.json",
        "definitions": list(definitions or []),
        "serials": ["SN1", "SN2"],
        "parameters": [
            {"name": "Chamber Pressure", "units": "psia", "raw_names": ["Pc"]},
            {"name": "Thrust", "units": "lbf", "raw_names": ["thrust"]},
        ],
        "functions": {"sqrt": "sqrt(x)", "abs": "abs(x)"},
        "cache_ready": True,
    }


@unittest.skipIf(QtWidgets is None or TDCustomParameterBuilderWidget is None, "PySide6 is required")
class TestCustomParameterBuilderWidget(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def _make_widget(self, definitions: list[dict[str, object]] | None = None):
        patcher = patch("ui_next.qt_main.be.td_custom_parameter_builder_context", return_value=_context(definitions))
        patcher.start()
        self.addCleanup(patcher.stop)
        widget = TDCustomParameterBuilderWidget(Path("."), Path("dummy.xlsx"))
        self.addCleanup(widget.deleteLater)
        return widget

    def test_build_constant_for_one_serial_and_equation_for_all(self) -> None:
        widget = self._make_widget()
        self.assertEqual([widget.cb_serial.itemText(i) for i in range(widget.cb_serial.count())], ["All serials", "SN1", "SN2"])
        self.assertFalse(widget.form_box.isEnabled())

        widget.btn_new_constant.click()
        widget.ed_name.setText("A_throat")
        widget.ed_units.setText("in^2")
        widget.ed_value.setText("0.125")
        widget.cb_serial.setCurrentIndex(widget.cb_serial.findText("SN2"))
        widget.cb_run_type.setCurrentIndex(widget.cb_run_type.findData("SS"))
        widget._on_form_edited()

        widget.btn_new_equation.click()
        widget.ed_name.setText("Cf")
        widget._on_form_edited()
        texts = [widget.list_params.item(i).text() for i in range(widget.list_params.count())]
        self.assertEqual(
            texts,
            [
                "Custom parameters  (2)",
                "   A_throat  (constant, in^2)",
                "   Cf  (equation, this row)",
                "Source parameters  (2)",
                "   Chamber Pressure  (psia)",
                "   Thrust  (lbf)",
            ],
        )
        items = {
            widget.list_params.item(i).data(0x0100): widget.list_params.item(i)
            for i in range(widget.list_params.count())
            if widget.list_params.item(i).data(0x0100)
        }
        self.assertEqual(sorted(items), ["A_throat", "Chamber Pressure", "Thrust"], "the row itself cannot be inserted")
        widget._insert_parameter_item(items["Thrust"])
        widget.ed_expression.insertPlainText(" / (")
        widget._insert_parameter_item(items["Chamber Pressure"])
        widget.ed_expression.insertPlainText(" * ")
        widget._insert_parameter_item(items["A_throat"])
        widget.ed_expression.insertPlainText(")")

        self.assertTrue(widget.dirty)
        rows = widget.definitions()
        self.assertEqual(
            {key: rows[0][key] for key in ("name", "units", "kind", "value", "serial", "run_type", "enabled")},
            {"name": "A_throat", "units": "in^2", "kind": "constant", "value": 0.125, "serial": "SN2", "run_type": "SS", "enabled": True},
        )
        self.assertEqual(rows[1]["kind"], "equation")
        self.assertEqual(rows[1]["serial"], "")
        self.assertEqual(rows[1]["expression"], "[Thrust] / ([Chamber Pressure] * [A_throat])")
        self.assertEqual(widget.tbl.item(0, widget.COL_SERIAL).text(), "SN2")
        self.assertEqual(widget.tbl.item(0, widget.COL_RUN_TYPE).text(), "SS only")
        self.assertEqual(widget.tbl.item(1, widget.COL_SERIAL).text(), "All serials")
        self.assertEqual(widget.tbl.item(1, widget.COL_BODY).text(), rows[1]["expression"])

        # A constant row still shows both lists, but nothing is inserted into it.
        widget.tbl.selectRow(0)
        texts = [widget.list_params.item(i).text() for i in range(widget.list_params.count())]
        self.assertIn("   A_throat  (constant, in^2, this row)", texts)
        self.assertIn("   Cf  (equation)", texts)
        self.assertIn("   Thrust  (lbf)", texts)
        self.assertTrue(widget.insert_box.isEnabled())
        thrust = next(
            widget.list_params.item(i)
            for i in range(widget.list_params.count())
            if widget.list_params.item(i).data(0x0100) == "Thrust"
        )
        widget._insert_parameter_item(thrust)
        self.assertEqual(widget.definitions()[1]["expression"], rows[1]["expression"])
        widget.ed_param_filter.setText("thr")
        texts = [widget.list_params.item(i).text() for i in range(widget.list_params.count())]
        self.assertEqual(
            texts,
            ["Custom parameters  (1)", "   A_throat  (constant, in^2, this row)", "Source parameters  (1)", "   Thrust  (lbf)"],
        )

    def test_duplicate_delete_and_selection_keep_rows_separate(self) -> None:
        widget = self._make_widget(
            [{"id": "a1", "name": "A_throat", "kind": "constant", "value": 1.0, "serial": "SN1", "run_type": "all", "enabled": True}]
        )
        self.assertFalse(widget.dirty)
        self.assertEqual(widget.ed_name.text(), "A_throat")
        widget.btn_duplicate.click()
        widget.cb_serial.setCurrentIndex(widget.cb_serial.findData("SN2"))
        widget.ed_value.setText("2.5")
        widget._on_form_edited()
        rows = widget.definitions()
        self.assertEqual([(row["serial"], row["value"]) for row in rows], [("SN1", 1.0), ("SN2", 2.5)])
        self.assertEqual(rows[1]["id"], "")

        widget.tbl.selectRow(0)
        self.assertEqual(widget.ed_value.text(), "1")
        widget.btn_delete.click()
        self.assertEqual([(row["serial"], row["value"]) for row in widget.definitions()], [("SN2", 2.5)])

    def test_check_save_and_apply_call_backend(self) -> None:
        widget = self._make_widget(
            [{"id": "a1", "name": "A_throat", "kind": "constant", "value": 1.0, "serial": "", "run_type": "all", "enabled": True}]
        )
        summary = {
            "errors": [],
            "results": [
                {"name": "A_throat", "units": "in^2", "sequences": 6, "serials": ["SN1", "SN2"],
                 "sample": {"serial": "SN1", "sequence": "RunA", "mean": 1.0}},
                {"name": "Cf", "units": "", "sequences": 0, "serials": [], "sample": None},
            ],
            "skipped": [{"name": "Cf", "reason": "'Pc' is not available in the sequence", "sequences": 6}],
            "problems": [],
        }
        with patch("ui_next.qt_main.be.td_check_custom_parameters", return_value=summary) as check:
            widget.btn_check.click()
        check.assert_called_once()
        text = widget.txt_result.toPlainText()
        self.assertIn("A_throat [in^2]: 6 sequence(s) across 2 serial(s); e.g. SN1 / RunA mean = 1", text)
        self.assertIn("Cf: not computed for any sequence", text)
        self.assertIn("Cf: 6 sequence(s), 'Pc' is not available in the sequence", text)

        self.assertIn("Fix these first", widget.format_summary({"errors": ["'X': enter a numeric value."]}))

        widget.ed_value.setText("3")
        widget._on_form_edited()
        applied: list[bool] = []
        widget.applied.connect(lambda: applied.append(True))
        with patch("ui_next.qt_main.be.save_td_custom_parameters", side_effect=lambda _p, rows, **_k: list(rows)) as save, \
                patch("ui_next.qt_main.be.td_apply_custom_parameters", return_value={"custom_parameters": summary}) as apply, \
                patch.object(ProjectTaskWorker, "start", _start_worker_sync):
            widget.btn_save_apply.click()
        self.assertEqual(save.call_args[0][1][0]["value"], 3.0)
        apply.assert_called_once()
        self.assertEqual(applied, [True])
        self.assertFalse(widget.dirty)
        self.assertIn("Applied to the project cache.", widget.txt_result.toPlainText())

        with patch("ui_next.qt_main.be.save_td_custom_parameters", side_effect=RuntimeError("bad name")), \
                patch.object(QtWidgets.QMessageBox, "warning") as warning, \
                patch("ui_next.qt_main.be.td_apply_custom_parameters") as apply_again:
            widget.ed_value.setText("4")
            widget._on_form_edited()
            widget.btn_save_apply.click()
        warning.assert_called_once()
        apply_again.assert_not_called()
        self.assertTrue(widget.dirty)

    def test_real_backend_round_trip_without_cache(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            widget = TDCustomParameterBuilderWidget(Path(td), Path(td) / "project.xlsx")
            self.addCleanup(widget.deleteLater)
            self.assertIn("has not been built yet", widget.txt_result.toPlainText())
            widget.btn_new_constant.click()
            widget.ed_name.setText("A_throat")
            widget.ed_value.setText("1.5")
            widget._on_form_edited()
            self.assertFalse(widget.cb_serial.isEditable(), "serials are picked, not typed")
            self.assertTrue(widget.save())
            stored = be.load_td_custom_parameters(Path(td))
            self.assertEqual([(row["name"], row["value"], row["serial"]) for row in stored], [("A_throat", 1.5, "")])

            # A saved serial that the project no longer lists is kept, and flagged.
            be.save_td_custom_parameters(Path(td), [dict(stored[0], serial="SN7")])
            widget.reload()
            self.assertEqual(widget.cb_serial.currentData(), "SN7")
            self.assertIn("not in project", widget.cb_serial.currentText())
            widget.ed_value.setText("2")
            widget._on_form_edited()
            self.assertEqual(widget.definitions()[0]["serial"], "SN7")

    def test_references_are_picked_and_stay_linked(self) -> None:
        context = _context(
            [
                {"id": "a1", "name": "A_throat", "kind": "constant", "value": 1.0, "serial": "", "run_type": "all", "enabled": True},
                {"id": "c1", "name": "Cf", "kind": "equation", "expression": "[Thrust] / [A_throat]", "serial": "",
                 "run_type": "all", "enabled": True},
            ]
        )
        context["serials"] = ["SN1", "SN2", "SN3"]
        context["pending_serials"] = ["SN3"]
        context["parameters"].append({"name": "Mass Flow", "units": "lbm/s", "raw_names": ["mdot"], "in_cache": False})
        with patch("ui_next.qt_main.be.td_custom_parameter_builder_context", return_value=context) as loader:
            widget = TDCustomParameterBuilderWidget(Path("."), Path("dummy.xlsx"))
            self.addCleanup(widget.deleteLater)
            self.assertEqual(widget.cb_serial.itemText(3), "SN3  (not in cache yet)")
            self.assertEqual(widget.cb_serial.itemData(3), "SN3")

            widget.tbl.selectRow(1)
            labels = [widget.list_params.item(i).text() for i in range(widget.list_params.count())]
            self.assertIn("   Mass Flow  (lbm/s, saved, not in cache yet)", labels)
            self.assertIn("Linked: Thrust, A_throat", widget.lbl_links.text())
            self.assertNotIn("Not found", widget.lbl_links.text())

            # Typing "[" then picking completes the reference instead of typing the name.
            widget.ed_expression.setPlainText("[Thrust] / [A_throat] * [ma")
            cursor = widget.ed_expression.textCursor()
            cursor.movePosition(cursor.MoveOperation.End)
            widget.ed_expression.setTextCursor(cursor)
            self.assertEqual(widget.ed_expression.open_reference_prefix(), "ma")
            widget.ed_expression.insert_reference("Mass Flow")
            self.assertEqual(widget.definitions()[1]["expression"], "[Thrust] / [A_throat] * [Mass Flow]")
            self.assertIsNone(widget.ed_expression.open_reference_prefix())
            widget.ed_expression.insertPlainText(" + [Nope]")
            self.assertIn("Not found: Nope", widget.lbl_links.text())

            # Renaming a custom parameter keeps the equations that use it linked.
            widget.tbl.selectRow(0)
            widget.ed_name.setText("Throat Area")
            widget._on_form_edited()
            widget._on_name_committed()
            self.assertEqual(widget.definitions()[1]["expression"], "[Thrust] / [Throat Area] * [Mass Flow] + [Nope]")

            # Saving the Source Parameters tab re-links the unsaved rows against the new saved names.
            renamed = dict(context, definitions=[dict(row) for row in widget.definitions()], relinked=["'Cf': [Thrust] now follows [F]"])
            renamed["definitions"][1]["expression"] = "[F] / [Throat Area] * [Mass Flow] + [Nope]"
            loader.return_value = renamed
            widget.refresh_links()
            self.assertEqual(loader.call_args.kwargs["definitions"][1]["expression"], "[Thrust] / [Throat Area] * [Mass Flow] + [Nope]")
            self.assertTrue(widget.dirty)
            self.assertEqual(widget.definitions()[1]["expression"], renamed["definitions"][1]["expression"])
            self.assertIn("now follows [F]", widget.txt_result.toPlainText())


@unittest.skipIf(QtWidgets is None or TDParameterNormalizationDialog is None, "PySide6 is required")
class TestProjectParametersDialogCustomTab(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_dialog_has_custom_tab_and_guards_unsaved_rows_on_close(self) -> None:
        with patch("ui_next.qt_main.be.validate_test_data_project_cache_for_open", return_value=Path("dummy.sqlite3")), \
                patch("ui_next.qt_main.be.td_load_parameter_runtime_context", return_value={"repo_parameter_rows": [], "inventory": []}), \
                patch("ui_next.qt_main.be.td_custom_parameter_builder_context", return_value=_context()):
            dialog = TDParameterNormalizationDialog(Path("."), Path("dummy.xlsx"))
        self.addCleanup(dialog.deleteLater)
        self.assertEqual([dialog.tabs.tabText(i) for i in range(dialog.tabs.count())], ["Source Parameters", "Custom Parameters"])
        dialog.show()
        self.assertTrue(dialog.btn_save.isVisible())
        dialog.tabs.setCurrentWidget(dialog.custom_builder)
        self.assertFalse(dialog.btn_save.isVisible())
        self.assertFalse(dialog.btn_parameter_guide.isVisible())
        self.assertEqual(dialog.lbl_title.text(), "Custom Parameters")
        dialog.tabs.setCurrentIndex(0)
        self.assertTrue(dialog.btn_save.isVisible())
        self.assertEqual(dialog.lbl_title.text(), "Project Parameters")

        dialog.custom_builder.btn_new_constant.click()
        self.assertTrue(dialog.custom_builder.dirty)
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.StandardButton.Cancel) as question:
            dialog._act_close()
        question.assert_called_once()
        self.assertTrue(dialog.isVisible())
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.StandardButton.Discard):
            dialog._act_close()
        self.assertFalse(dialog.isVisible())


@unittest.skipIf(QtWidgets is None or TDCustomParameterBuilderWidget is None, "PySide6 is required")
class TestPendingCustomParametersAreApplied(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_pending_definitions_are_applied_before_the_plotter_opens(self) -> None:
        host = QtWidgets.QWidget()
        self.addCleanup(host.deleteLater)
        summary = {"custom_parameters": {"results": [{"name": "A_throat", "sequences": 4}, {"name": "Cf", "sequences": 0}]}}
        with patch("ui_next.qt_main.be.td_custom_parameters_pending", return_value=False), \
                patch("ui_next.qt_main.be.td_apply_custom_parameters") as apply:
            self.assertFalse(MainWindow._apply_pending_td_custom_parameters(host, Path("."), Path("x.xlsx")))
        apply.assert_not_called()

        with patch("ui_next.qt_main.be.td_custom_parameters_pending", return_value=True), \
                patch("ui_next.qt_main.be.td_apply_custom_parameters", return_value=summary) as apply,                 patch.object(ProjectTaskWorker, "start", _start_worker_sync), \
                patch.object(QtWidgets.QMessageBox, "information") as info:
            self.assertTrue(MainWindow._apply_pending_td_custom_parameters(host, Path("."), Path("x.xlsx")))
        apply.assert_called_once()
        self.assertIn("Cf", info.call_args[0][2])
        self.assertNotIn("A_throat", info.call_args[0][2])

        with patch("ui_next.qt_main.be.td_custom_parameters_pending", return_value=True), \
                patch("ui_next.qt_main.be.td_apply_custom_parameters", side_effect=RuntimeError("cache locked")), \
                patch.object(ProjectTaskWorker, "start", _start_worker_sync), \
                patch.object(QtWidgets.QMessageBox, "warning") as warning:
            self.assertFalse(MainWindow._apply_pending_td_custom_parameters(host, Path("."), Path("x.xlsx")))
        self.assertIn("cache locked", warning.call_args[0][2])

        opened: list[str] = []
        with patch("ui_next.qt_main.be.validate_test_data_project_cache_for_open", return_value=Path("x.sqlite3")), \
                patch("ui_next.qt_main.be._xlsx_file_problem", return_value=""), \
                patch("ui_next.qt_main.be.inspect_test_data_trend_open_status", return_value={"snapshot_exists": True}), \
                patch.object(MainWindow, "_apply_pending_td_custom_parameters", side_effect=lambda *_a: opened.append("apply")), \
                patch.object(MainWindow, "_open_test_data_trend_dialog", side_effect=lambda *_a, **_k: opened.append("open")):
            MainWindow._open_test_data_trend_dialog_with_preopen_gate(host, {"folder": ".", "workbook": "x.xlsx"})
        self.assertEqual(opened, ["apply", "open"])


if __name__ == "__main__":
    unittest.main()
