from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from preprocess import (
    DatasetBundle,
    QualityReport,
    SchemaValidationError,
    Tolerances,
    build_default_config,
    load_all_datasets,
    load_target_workbook,
    load_trajectory_workbook,
    main,
    write_quality_reports,
    validate_targets,
    validate_trajectory,
)


class ValidationTests(unittest.TestCase):
    def test_valid_trajectory_passes_and_reports_motion_metrics(self) -> None:
        frame = pd.DataFrame(
            {
                "time_s": [0.0, 0.25, 0.5],
                "x_m": [0.0, 3.0, 6.0],
                "y_m": [0.0, 4.0, 8.0],
            }
        )

        report = validate_trajectory(
            frame,
            expected_dt=0.25,
            tolerances=Tolerances(),
            source="附件1.xlsx",
            sheet="方式1(4Hz)",
        )

        self.assertEqual(report.status, "PASS")
        self.assertEqual(report.metrics["row_count"], 3)
        self.assertTrue(report.metrics["time_strictly_increasing"])
        self.assertAlmostEqual(report.metrics["dt_median_s"], 0.25)
        self.assertAlmostEqual(report.metrics["approx_path_length_m"], 10.0)

    def test_invalid_trajectory_fails_without_mutating_input(self) -> None:
        frame = pd.DataFrame(
            {
                "time_s": [0.0, 0.25, 0.25, 0.2],
                "x_m": [0.0, 1.0, np.inf, 3.0],
                "y_m": [0.0, 1.0, 2.0, 3.0],
            }
        )
        original = frame.copy(deep=True)

        report = validate_trajectory(
            frame,
            expected_dt=0.25,
            tolerances=Tolerances(),
            source="异常.xlsx",
            sheet="方式1(4Hz)",
        )

        self.assertEqual(report.status, "FAIL")
        self.assertGreater(report.metrics["nonfinite_count"], 0)
        self.assertGreater(report.metrics["duplicate_key_count"], 0)
        self.assertFalse(report.metrics["time_strictly_increasing"])
        pd.testing.assert_frame_equal(frame, original)

    def test_duplicate_target_identifier_fails(self) -> None:
        frame = pd.DataFrame(
            {
                "target_id": ["S01", "S01"],
                "x_m": [1.0, 2.0],
                "y_m": [3.0, 4.0],
            }
        )

        report = validate_targets(
            frame,
            tolerances=Tolerances(),
            source="附件4.xlsx",
            sheet="射击目标",
        )

        self.assertEqual(report.status, "FAIL")
        self.assertEqual(report.metrics["duplicate_key_count"], 2)


class WorkbookIoTests(unittest.TestCase):
    def test_chinese_workbook_is_loaded_with_standardized_columns(self) -> None:
        with tempfile.TemporaryDirectory(prefix="中文路径-") as temp_dir:
            path = Path(temp_dir) / "附件测试.xlsx"
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                pd.DataFrame(
                    {
                        "时间(s)": [1.0, 1.25],
                        "X坐标(m)": [2.0, 3.0],
                        "Y坐标(m)": [4.0, 5.0],
                    }
                ).to_excel(writer, sheet_name="方式1(4Hz)", index=False)

            loaded = load_trajectory_workbook(path, {"方式1(4Hz)": 0.25})

            self.assertEqual(list(loaded["方式1(4Hz)"].columns), ["time_s", "x_m", "y_m"])
            self.assertTrue(all(dtype == np.dtype("float64") for dtype in loaded["方式1(4Hz)"].dtypes))

    def test_target_workbook_is_loaded_with_string_identifier(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "附件4.xlsx"
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                pd.DataFrame(
                    {"编号": ["S01"], "X坐标(m)": [1], "Y坐标(m)": [2]}
                ).to_excel(writer, sheet_name="射击目标", index=False)

            loaded = load_target_workbook(path, ["射击目标"])

            self.assertEqual(list(loaded["射击目标"].columns), ["target_id", "x_m", "y_m"])
            self.assertEqual(loaded["射击目标"].loc[0, "target_id"], "S01")

    def test_missing_source_column_raises_schema_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "坏表.xlsx"
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                pd.DataFrame({"时间(s)": [0], "X坐标(m)": [1]}).to_excel(
                    writer, sheet_name="方式1(4Hz)", index=False
                )

            with self.assertRaises(SchemaValidationError):
                load_trajectory_workbook(path, {"方式1(4Hz)": 0.25})

    def test_non_numeric_source_value_is_reported_after_standardization(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "含文本.xlsx"
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                pd.DataFrame(
                    {
                        "时间(s)": [0.0, 0.25],
                        "X坐标(m)": [1.0, "错误文本"],
                        "Y坐标(m)": [2.0, 3.0],
                    }
                ).to_excel(writer, sheet_name="方式1(4Hz)", index=False)

            frame = load_trajectory_workbook(path, {"方式1(4Hz)": 0.25})["方式1(4Hz)"]
            report = validate_trajectory(frame, 0.25, Tolerances())

            self.assertEqual(report.status, "FAIL")
            self.assertEqual(report.metrics["non_numeric_count"], 1)
            self.assertEqual(report.issue_examples["non_numeric_rows"], [3])


class ReportWriterTests(unittest.TestCase):
    def test_reports_are_written_as_utf8_csv_json_and_log(self) -> None:
        report = QualityReport(
            source="附件1.xlsx",
            sheet="方式1(4Hz)",
            kind="trajectory",
            metrics={"row_count": 3, "sample_period_ok": True},
            warnings=["测试告警"],
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir)

            paths = write_quality_reports([report], output)

            self.assertEqual(set(paths), {"summary", "details", "log"})
            self.assertTrue((output / "data_quality_summary.csv").read_bytes().startswith(b"\xef\xbb\xbf"))
            self.assertIn("测试告警", (output / "data_quality_details.json").read_text(encoding="utf-8"))
            self.assertIn("WARNING", (output / "preprocess.log").read_text(encoding="utf-8"))


def _write_trajectory_attachment(path: Path, bad_period: bool = False) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        first_times = [0.0, 0.3, 0.6] if bad_period else [0.0, 0.25, 0.5]
        pd.DataFrame(
            {"时间(s)": first_times, "X坐标(m)": [0, 1, 2], "Y坐标(m)": [0, 1, 2]}
        ).to_excel(writer, sheet_name="方式1(4Hz)", index=False)
        pd.DataFrame(
            {"时间(s)": [0.0, 0.2, 0.4], "X坐标(m)": [0, 1, 2], "Y坐标(m)": [0, 1, 2]}
        ).to_excel(writer, sheet_name="方式2(5Hz)", index=False)


def _write_target_attachment(path: Path) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet, prefix in (("射击目标", "S"), ("拍照目标", "P")):
            pd.DataFrame(
                {"编号": [f"{prefix}01"], "X坐标(m)": [1.0], "Y坐标(m)": [2.0]}
            ).to_excel(writer, sheet_name=sheet, index=False)


class ConfigurationAndCliTests(unittest.TestCase):
    def test_load_all_datasets_discovers_nested_attachments(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "嵌套目录"
            source.mkdir()
            for index in (1, 2, 3):
                _write_trajectory_attachment(source / f"附件{index}.xlsx")
            _write_target_attachment(source / "附件4.xlsx")
            output = Path(temp_dir) / "输出"
            config = build_default_config(project_root=ROOT, source_dir=Path(temp_dir), output_dir=output)

            bundle = load_all_datasets(config)

            self.assertIsInstance(bundle, DatasetBundle)
            self.assertEqual(len(bundle.trajectories), 6)
            self.assertEqual(len(bundle.targets), 2)
            self.assertEqual(len(bundle.reports), 8)
            self.assertTrue(all(report.status == "PASS" for report in bundle.reports))

    def test_cli_strict_and_non_strict_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source"
            source.mkdir()
            _write_trajectory_attachment(source / "附件1.xlsx", bad_period=True)
            _write_trajectory_attachment(source / "附件2.xlsx")
            _write_trajectory_attachment(source / "附件3.xlsx")
            _write_target_attachment(source / "附件4.xlsx")

            strict_output = Path(temp_dir) / "strict"
            relaxed_output = Path(temp_dir) / "relaxed"
            strict_code = main(["--source-dir", str(source), "--output-dir", str(strict_output)])
            relaxed_code = main(
                ["--source-dir", str(source), "--output-dir", str(relaxed_output), "--no-strict"]
            )

            self.assertEqual(strict_code, 1)
            self.assertEqual(relaxed_code, 0)
            self.assertTrue((strict_output / "data_quality_details.json").is_file())
            self.assertTrue((relaxed_output / "data_quality_details.json").is_file())


class RealAttachmentSmokeTests(unittest.TestCase):
    def test_current_competition_attachments_match_observed_shapes(self) -> None:
        config = build_default_config(project_root=ROOT)

        bundle = load_all_datasets(config)

        expected_rows = {
            ("附件1.xlsx", "方式1(4Hz)"): 3000,
            ("附件1.xlsx", "方式2(5Hz)"): 4001,
            ("附件2.xlsx", "方式1(4Hz)"): 3000,
            ("附件2.xlsx", "方式2(5Hz)"): 3948,
            ("附件3.xlsx", "方式1(4Hz)"): 1381,
            ("附件3.xlsx", "方式2(5Hz)"): 1621,
            ("附件4.xlsx", "射击目标"): 18,
            ("附件4.xlsx", "拍照目标"): 18,
        }
        actual_rows = {
            (report.source, report.sheet): report.metrics["row_count"] for report in bundle.reports
        }
        self.assertEqual(actual_rows, expected_rows)
        self.assertTrue(all(report.status == "PASS" for report in bundle.reports))


if __name__ == "__main__":
    unittest.main()
