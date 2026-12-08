from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

try:
    from ui_next import backend as be
    from ui_next import qt_main
except Exception:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ui_next import backend as be
    from ui_next import qt_main


class TestPlotExcelExport(unittest.TestCase):
    def _sheet_rows(self, path: Path, sheet_index: int = 1) -> list[tuple]:
        from openpyxl import load_workbook

        wb = load_workbook(str(path), read_only=True, data_only=True)
        try:
            ws = wb[wb.sheetnames[sheet_index]]
            return [tuple(row) for row in ws.iter_rows(values_only=True)]
        finally:
            wb.close()

    def test_metric_style_axes_exports_series_with_serial_tick_labels(self) -> None:
        from matplotlib.figure import Figure

        fig = Figure()
        ax = fig.add_subplot(111)
        ax.set_title("250 psia | Thrust mean")
        ax.set_xlabel("Serial Number")
        ax.set_ylabel("mean")
        ax.plot([-0.1, 0.0, 0.1, 1.0], [1.0, 2.0, 6.0, 4.0], linestyle="", marker="o", label="Thrust.mean")
        ax.plot([0.0], [3.0], linestyle="", marker="_", label="Thrust.mean (sequence mean)")
        ax.plot([0.0], [2.0], linestyle="", marker="o")  # unlabeled highlight marker -> not exported
        ax.axvline(0.5)  # unlabeled guide -> not exported
        ax.axhline(5.0, label="Upper bound")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["SN-001", "SN-002"])

        payloads = qt_main._td_plot_export_payloads_from_figure(fig)
        self.assertEqual(len(payloads), 1)
        payload = payloads[0]
        self.assertEqual(payload["title"], "250 psia | Thrust mean")
        self.assertEqual(
            [item["label"] for item in payload["series"]],
            ["Thrust.mean", "Thrust.mean (sequence mean)", "Upper bound"],
        )
        self.assertEqual(payload["series"][0]["x_text"], ["SN-001", "SN-001", "SN-001", "SN-002"])
        self.assertEqual(payload["series"][0]["kind"], "points")
        self.assertEqual(payload["series"][2]["y"], [5.0, 5.0])

        with tempfile.TemporaryDirectory() as td:
            result = be.td_export_plot_data_workbook(Path(td) / "plot", payloads)
            out = Path(result["path"])
            self.assertEqual(out.suffix, ".xlsx")
            self.assertEqual((result["plot_count"], result["series_count"], result["point_count"]), (1, 3, 7))
            rows = self._sheet_rows(out)
        self.assertEqual(rows[0][:2], ("Plot", "250 psia | Thrust mean"))
        header_idx = next(idx for idx, row in enumerate(rows) if row and row[0] == "Series")
        self.assertEqual(rows[header_idx][:5], ("Series", "Type", "Serial Number", "X Label", "mean"))
        self.assertEqual(rows[header_idx + 1][:5], ("Thrust.mean", "points", -0.1, "SN-001", 1.0))
        self.assertEqual(rows[header_idx + 4][:5], ("Thrust.mean", "points", 1.0, "SN-002", 4.0))
        # Horizontal bound line: the Y value is real, the axes-fraction X is dropped.
        self.assertEqual(rows[-1][:5], ("Upper bound", "line", None, None, 5.0))

    def test_performance_style_scatter_uses_gid_for_unlabeled_serials_and_handles_3d(self) -> None:
        from matplotlib.figure import Figure

        fig = Figure()
        ax = fig.add_subplot(121)
        ax.set_xlabel("Pressure.mean (psia)")
        ax.set_ylabel("Thrust.mean (lbf)")
        ax.scatter([1.0, 2.0], [10.0, 20.0], color="#64748b", gid="SN-001")
        ax.scatter([1.0, 2.0], [11.0, 21.0], color="#ef4444", label="SN-002")
        ax.plot([1.0, 2.0], [10.5, 20.5], linestyle="--", label="master fit (linear)")
        ax3 = fig.add_subplot(122, projection="3d")
        ax3.scatter([1.0, 2.0], [3.0, 4.0], [5.0, 6.0], label="SN-003")

        payloads = qt_main._td_plot_export_payloads_from_figure(fig, fallback_title="Saved graph")
        self.assertEqual(len(payloads), 2)
        self.assertEqual(payloads[0]["title"], "Saved graph")
        self.assertEqual(
            sorted(item["label"] for item in payloads[0]["series"]),
            ["SN-001", "SN-002", "master fit (linear)"],
        )
        self.assertEqual(payloads[1]["series"][0]["z"], [5.0, 6.0])

        with tempfile.TemporaryDirectory() as td:
            result = be.td_export_plot_data_workbook(Path(td) / "perf.xlsx", payloads)
            rows_3d = self._sheet_rows(Path(result["path"]), sheet_index=2)
            summary = self._sheet_rows(Path(result["path"]), sheet_index=0)
        self.assertEqual(len(summary), 3)
        header = next(row for row in rows_3d if row and row[0] == "Series")
        self.assertEqual(len([cell for cell in header if cell]), 6)
        self.assertEqual(rows_3d[-1][:6], ("SN-003", "points", 2.0, None, 4.0, 6.0))

    def test_export_refuses_when_nothing_is_plotted(self) -> None:
        from matplotlib.figure import Figure

        fig = Figure()
        fig.add_subplot(111)
        self.assertEqual(qt_main._td_plot_export_payloads_from_figure(fig), [])
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(RuntimeError):
                be.td_export_plot_data_workbook(Path(td) / "empty.xlsx", [])
            self.assertFalse((Path(td) / "empty.xlsx").exists())


if __name__ == "__main__":
    unittest.main()
