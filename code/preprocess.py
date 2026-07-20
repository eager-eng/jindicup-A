"""数学建模竞赛公共数据读取与质量审计。

本模块只做无损读取、字段标准化和质量检查；不执行去噪、插值、
异常值删除、时间对齐或任何问题一求解逻辑。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import platform
from pathlib import Path
import sys
from typing import Any, Iterable, Literal, Mapping

import numpy as np
import pandas as pd


Status = Literal["PASS", "WARNING", "FAIL"]

TRAJECTORY_SOURCE_COLUMNS = ("时间(s)", "X坐标(m)", "Y坐标(m)")
TARGET_SOURCE_COLUMNS = ("编号", "X坐标(m)", "Y坐标(m)")


class SchemaValidationError(ValueError):
    """Raised when a workbook or sheet does not match the required schema."""


@dataclass(frozen=True)
class WorkbookSpec:
    filename: str
    kind: Literal["trajectory", "target"]
    sheets: tuple[tuple[str, float | None], ...]


@dataclass(frozen=True)
class PreprocessConfig:
    project_root: Path
    source_dir: Path
    output_dir: Path
    tolerances: Tolerances
    workbooks: tuple[WorkbookSpec, ...]


@dataclass
class DatasetBundle:
    """Validated datasets keyed by ``(attachment filename, sheet name)``."""

    trajectories: dict[tuple[str, str], pd.DataFrame]
    targets: dict[tuple[str, str], pd.DataFrame]
    reports: list[QualityReport]


@dataclass(frozen=True)
class Tolerances:
    """Numerical tolerances shared by all validation routines."""

    time_atol_s: float = 1e-8
    sample_period_atol_s: float = 1e-9
    max_issue_examples: int = 10


@dataclass
class QualityReport:
    """Structured quality result for one workbook sheet."""

    source: str
    sheet: str
    kind: Literal["trajectory", "target"]
    metrics: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    issue_examples: dict[str, list[int]] = field(default_factory=dict)

    @property
    def status(self) -> Status:
        if self.errors:
            return "FAIL"
        if self.warnings:
            return "WARNING"
        return "PASS"

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["status"] = self.status
        return result


def _row_examples(mask: pd.Series | np.ndarray, limit: int) -> list[int]:
    values = np.asarray(mask, dtype=bool)
    return (np.flatnonzero(values)[:limit] + 2).astype(int).tolist()


def _base_metrics(df: pd.DataFrame, key_column: str) -> tuple[dict[str, Any], dict[str, list[int]]]:
    numeric_columns = [column for column in ("time_s", "x_m", "y_m") if column in df.columns]
    missing_mask = df.isna()
    duplicate_row_mask = df.duplicated(keep=False)
    duplicate_key_mask = df[key_column].duplicated(keep=False) if key_column in df.columns else pd.Series(False, index=df.index)

    nonfinite_mask = pd.Series(False, index=df.index)
    if numeric_columns:
        numeric = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
        nonfinite_mask = pd.Series(~np.isfinite(numeric.to_numpy()).all(axis=1), index=df.index)

    metrics: dict[str, Any] = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_count": int(missing_mask.sum().sum()),
        "nonfinite_count": int(nonfinite_mask.sum()),
        "duplicate_row_count": int(duplicate_row_mask.sum()),
        "duplicate_key_count": int(duplicate_key_mask.sum()),
    }
    examples = {
        "missing_rows": _row_examples(missing_mask.any(axis=1), 10),
        "nonfinite_rows": _row_examples(nonfinite_mask, 10),
        "duplicate_rows": _row_examples(duplicate_row_mask, 10),
        "duplicate_key_rows": _row_examples(duplicate_key_mask, 10),
    }
    return metrics, examples


def _non_numeric_provenance(df: pd.DataFrame, columns: Iterable[str]) -> tuple[int, list[int]]:
    stored_count = int(df.attrs.get("non_numeric_count", 0))
    stored_rows = [int(value) for value in df.attrs.get("non_numeric_rows", [])]
    if stored_count:
        return stored_count, stored_rows

    count = 0
    rows: set[int] = set()
    for column in columns:
        original = df[column]
        converted = pd.to_numeric(original, errors="coerce")
        mask = original.notna() & converted.isna()
        count += int(mask.sum())
        rows.update(_row_examples(mask, len(df)))
    return count, sorted(rows)


def validate_trajectory(
    df: pd.DataFrame,
    expected_dt: float,
    tolerances: Tolerances,
    source: str = "",
    sheet: str = "",
) -> QualityReport:
    """Validate a standardized trajectory without modifying it."""

    required = {"time_s", "x_m", "y_m"}
    missing_columns = sorted(required.difference(df.columns))
    if missing_columns:
        return QualityReport(
            source=source,
            sheet=sheet,
            kind="trajectory",
            metrics={"row_count": int(len(df)), "missing_columns": missing_columns},
            errors=[f"缺少标准字段: {', '.join(missing_columns)}"],
        )

    metrics, examples = _base_metrics(df, "time_s")
    warnings: list[str] = []
    errors: list[str] = []

    numeric = df[["time_s", "x_m", "y_m"]].apply(pd.to_numeric, errors="coerce")
    non_numeric_count, non_numeric_rows = _non_numeric_provenance(df, ("time_s", "x_m", "y_m"))
    metrics["non_numeric_count"] = non_numeric_count
    if non_numeric_rows:
        examples["non_numeric_rows"] = non_numeric_rows
    values = numeric.to_numpy(dtype=float)
    finite_rows = np.isfinite(values).all(axis=1)
    times = values[:, 0]
    finite_times = np.isfinite(times)
    dt = np.diff(times) if len(times) >= 2 else np.array([], dtype=float)
    finite_dt = dt[np.isfinite(dt)]

    strictly_increasing = bool(len(dt) == 0 or (np.isfinite(dt).all() and np.all(dt > tolerances.time_atol_s)))
    period_ok = bool(
        len(dt) == 0
        or (
            np.isfinite(dt).all()
            and np.allclose(dt, expected_dt, rtol=0.0, atol=tolerances.sample_period_atol_s)
        )
    )
    metrics.update(
        {
            "expected_dt_s": float(expected_dt),
            "time_strictly_increasing": strictly_increasing,
            "sample_period_ok": period_ok,
            "t_start_s": float(times[0]) if len(times) and finite_times[0] else None,
            "t_end_s": float(times[-1]) if len(times) and finite_times[-1] else None,
            "duration_s": float(times[-1] - times[0]) if len(times) >= 2 and finite_times[[0, -1]].all() else None,
            "dt_min_s": float(np.min(finite_dt)) if len(finite_dt) else None,
            "dt_median_s": float(np.median(finite_dt)) if len(finite_dt) else None,
            "dt_max_s": float(np.max(finite_dt)) if len(finite_dt) else None,
        }
    )

    finite_xy = values[finite_rows, 1:3]
    if len(finite_xy):
        metrics.update(
            {
                "x_min_m": float(np.min(finite_xy[:, 0])),
                "x_max_m": float(np.max(finite_xy[:, 0])),
                "y_min_m": float(np.min(finite_xy[:, 1])),
                "y_max_m": float(np.max(finite_xy[:, 1])),
            }
        )
    else:
        metrics.update({key: None for key in ("x_min_m", "x_max_m", "y_min_m", "y_max_m")})

    adjacent_finite = finite_rows[:-1] & finite_rows[1:] if len(finite_rows) >= 2 else np.array([], dtype=bool)
    steps = np.linalg.norm(np.diff(values[:, 1:3], axis=0)[adjacent_finite], axis=1) if adjacent_finite.any() else np.array([])
    metrics.update(
        {
            "step_distance_min_m": float(np.min(steps)) if len(steps) else None,
            "step_distance_median_m": float(np.median(steps)) if len(steps) else None,
            "step_distance_max_m": float(np.max(steps)) if len(steps) else None,
            "approx_path_length_m": float(np.sum(steps)) if len(steps) else 0.0,
        }
    )

    if metrics["missing_count"]:
        errors.append("存在缺失值")
    if metrics["nonfinite_count"]:
        errors.append("存在非数值或无穷值")
    if metrics["non_numeric_count"]:
        errors.append("存在无法转换为数值的文本")
    if metrics["duplicate_row_count"]:
        errors.append("存在重复数据行")
    if metrics["duplicate_key_count"]:
        errors.append("存在重复时间戳")
    if not strictly_increasing:
        errors.append("时间戳未严格递增")
    if not period_ok:
        errors.append(f"采样周期与预期 {expected_dt:g} s 不一致")
    if len(df) < 2:
        warnings.append("数据点不足2个，无法计算采样周期与路径统计")

    examples = {key: value[: tolerances.max_issue_examples] for key, value in examples.items() if value}
    return QualityReport(source, sheet, "trajectory", metrics, warnings, errors, examples)


def validate_targets(
    df: pd.DataFrame,
    tolerances: Tolerances,
    source: str = "",
    sheet: str = "",
) -> QualityReport:
    """Validate a standardized target table without modifying it."""

    required = {"target_id", "x_m", "y_m"}
    missing_columns = sorted(required.difference(df.columns))
    if missing_columns:
        return QualityReport(
            source=source,
            sheet=sheet,
            kind="target",
            metrics={"row_count": int(len(df)), "missing_columns": missing_columns},
            errors=[f"缺少标准字段: {', '.join(missing_columns)}"],
        )

    metrics, examples = _base_metrics(df, "target_id")
    errors: list[str] = []
    identifiers = df["target_id"].astype("string")
    blank_identifier_mask = identifiers.isna() | identifiers.str.strip().eq("")
    metrics["blank_identifier_count"] = int(blank_identifier_mask.sum())
    metrics["unique_identifier_count"] = int(identifiers.dropna().nunique())

    numeric = df[["x_m", "y_m"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    non_numeric_count, non_numeric_rows = _non_numeric_provenance(df, ("x_m", "y_m"))
    metrics["non_numeric_count"] = non_numeric_count
    if non_numeric_rows:
        examples["non_numeric_rows"] = non_numeric_rows
    finite_rows = np.isfinite(numeric).all(axis=1)
    finite_xy = numeric[finite_rows]
    metrics.update(
        {
            "x_min_m": float(np.min(finite_xy[:, 0])) if len(finite_xy) else None,
            "x_max_m": float(np.max(finite_xy[:, 0])) if len(finite_xy) else None,
            "y_min_m": float(np.min(finite_xy[:, 1])) if len(finite_xy) else None,
            "y_max_m": float(np.max(finite_xy[:, 1])) if len(finite_xy) else None,
        }
    )

    if metrics["missing_count"]:
        errors.append("存在缺失值")
    if metrics["nonfinite_count"]:
        errors.append("存在非数值或无穷值")
    if metrics["non_numeric_count"]:
        errors.append("存在无法转换为数值的文本")
    if metrics["duplicate_row_count"]:
        errors.append("存在重复数据行")
    if metrics["duplicate_key_count"]:
        errors.append("存在重复目标编号")
    if metrics["blank_identifier_count"]:
        errors.append("存在空目标编号")

    examples["blank_identifier_rows"] = _row_examples(blank_identifier_mask, tolerances.max_issue_examples)
    examples = {key: value[: tolerances.max_issue_examples] for key, value in examples.items() if value}
    return QualityReport(source, sheet, "target", metrics, [], errors, examples)


def _check_workbook_schema(
    excel: pd.ExcelFile,
    required_sheets: Iterable[str],
) -> None:
    missing_sheets = sorted(set(required_sheets).difference(excel.sheet_names))
    if missing_sheets:
        raise SchemaValidationError(f"工作簿缺少工作表: {', '.join(missing_sheets)}")


def _require_columns(df: pd.DataFrame, required: tuple[str, ...], source: Path, sheet: str) -> None:
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise SchemaValidationError(
            f"{source.name}/{sheet} 缺少字段: {', '.join(missing)}"
        )


def load_trajectory_workbook(
    path: str | Path,
    sheet_specs: Mapping[str, float],
) -> dict[str, pd.DataFrame]:
    """Load trajectory sheets and return standardized, unsorted copies."""

    workbook_path = Path(path)
    if not workbook_path.is_file():
        raise FileNotFoundError(f"轨迹附件不存在: {workbook_path}")

    result: dict[str, pd.DataFrame] = {}
    with pd.ExcelFile(workbook_path, engine="openpyxl") as excel:
        _check_workbook_schema(excel, sheet_specs.keys())
        for sheet in sheet_specs:
            raw = pd.read_excel(excel, sheet_name=sheet)
            raw.columns = [str(column).strip() for column in raw.columns]
            _require_columns(raw, TRAJECTORY_SOURCE_COLUMNS, workbook_path, sheet)
            standardized = raw.loc[:, TRAJECTORY_SOURCE_COLUMNS].rename(
                columns={"时间(s)": "time_s", "X坐标(m)": "x_m", "Y坐标(m)": "y_m"}
            )
            non_numeric_count = 0
            non_numeric_rows: set[int] = set()
            for column in ("time_s", "x_m", "y_m"):
                original = standardized[column]
                converted = pd.to_numeric(original, errors="coerce")
                mask = original.notna() & converted.isna()
                non_numeric_count += int(mask.sum())
                non_numeric_rows.update(_row_examples(mask, len(standardized)))
                standardized[column] = converted.astype("float64")
            standardized.attrs["non_numeric_count"] = non_numeric_count
            standardized.attrs["non_numeric_rows"] = sorted(non_numeric_rows)
            result[sheet] = standardized
    return result


def load_target_workbook(
    path: str | Path,
    sheet_specs: Iterable[str],
) -> dict[str, pd.DataFrame]:
    """Load target sheets and return standardized copies."""

    workbook_path = Path(path)
    if not workbook_path.is_file():
        raise FileNotFoundError(f"目标附件不存在: {workbook_path}")

    sheets = tuple(sheet_specs)
    result: dict[str, pd.DataFrame] = {}
    with pd.ExcelFile(workbook_path, engine="openpyxl") as excel:
        _check_workbook_schema(excel, sheets)
        for sheet in sheets:
            raw = pd.read_excel(excel, sheet_name=sheet, dtype={"编号": "string"})
            raw.columns = [str(column).strip() for column in raw.columns]
            _require_columns(raw, TARGET_SOURCE_COLUMNS, workbook_path, sheet)
            standardized = raw.loc[:, TARGET_SOURCE_COLUMNS].rename(
                columns={"编号": "target_id", "X坐标(m)": "x_m", "Y坐标(m)": "y_m"}
            )
            standardized["target_id"] = standardized["target_id"].astype("string")
            non_numeric_count = 0
            non_numeric_rows: set[int] = set()
            for column in ("x_m", "y_m"):
                original = standardized[column]
                converted = pd.to_numeric(original, errors="coerce")
                mask = original.notna() & converted.isna()
                non_numeric_count += int(mask.sum())
                non_numeric_rows.update(_row_examples(mask, len(standardized)))
                standardized[column] = converted.astype("float64")
            standardized.attrs["non_numeric_count"] = non_numeric_count
            standardized.attrs["non_numeric_rows"] = sorted(non_numeric_rows)
            result[sheet] = standardized
    return result


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"无法序列化类型: {type(value).__name__}")


def write_quality_reports(
    reports: Iterable[QualityReport],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write compact CSV, full JSON and a human-readable UTF-8 log."""

    report_list = list(reports)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "data_quality_summary.csv"
    details_path = output / "data_quality_details.json"
    log_path = output / "preprocess.log"

    rows: list[dict[str, Any]] = []
    for report in report_list:
        row: dict[str, Any] = {
            "source": report.source,
            "sheet": report.sheet,
            "kind": report.kind,
            "status": report.status,
            "warning_count": len(report.warnings),
            "error_count": len(report.errors),
            "warnings": " | ".join(report.warnings),
            "errors": " | ".join(report.errors),
        }
        row.update(report.metrics)
        rows.append(row)
    pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")

    details = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "reports": [report.to_dict() for report in report_list],
    }
    details_path.write_text(
        json.dumps(details, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )

    lines = [
        f"生成时间: {details['generated_at']}",
        f"Python: {details['python']}",
        f"平台: {details['platform']}",
        "",
    ]
    for report in report_list:
        lines.append(f"[{report.status}] {report.source} / {report.sheet} ({report.kind})")
        lines.extend(f"  WARNING: {message}" for message in report.warnings)
        lines.extend(f"  ERROR: {message}" for message in report.errors)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"summary": summary_path, "details": details_path, "log": log_path}


def build_default_config(
    project_root: str | Path | None = None,
    source_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> PreprocessConfig:
    """Build the competition attachment configuration."""

    root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parents[1]
    source = Path(source_dir).resolve() if source_dir is not None else root / "source"
    output = Path(output_dir).resolve() if output_dir is not None else root / "code" / "outputs" / "preprocess"
    trajectory_sheets = (("方式1(4Hz)", 0.25), ("方式2(5Hz)", 0.20))
    return PreprocessConfig(
        project_root=root,
        source_dir=source,
        output_dir=output,
        tolerances=Tolerances(),
        workbooks=(
            WorkbookSpec("附件1.xlsx", "trajectory", trajectory_sheets),
            WorkbookSpec("附件2.xlsx", "trajectory", trajectory_sheets),
            WorkbookSpec("附件3.xlsx", "trajectory", trajectory_sheets),
            WorkbookSpec("附件4.xlsx", "target", (("射击目标", None), ("拍照目标", None))),
        ),
    )


def _find_attachment(source_dir: Path, filename: str) -> Path:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"附件目录不存在: {source_dir}")
    matches = sorted(path for path in source_dir.rglob(filename) if path.is_file())
    if not matches:
        raise FileNotFoundError(f"在 {source_dir} 中未找到 {filename}")
    if len(matches) > 1:
        joined = ", ".join(str(path) for path in matches)
        raise OSError(f"发现多个同名附件 {filename}: {joined}")
    return matches[0]


def load_all_datasets(config: PreprocessConfig) -> DatasetBundle:
    """Load, standardize and validate all configured attachments."""

    trajectories: dict[tuple[str, str], pd.DataFrame] = {}
    targets: dict[tuple[str, str], pd.DataFrame] = {}
    reports: list[QualityReport] = []

    for workbook in config.workbooks:
        path = _find_attachment(config.source_dir, workbook.filename)
        if workbook.kind == "trajectory":
            sheet_specs = {name: float(expected_dt) for name, expected_dt in workbook.sheets if expected_dt is not None}
            loaded = load_trajectory_workbook(path, sheet_specs)
            for sheet, frame in loaded.items():
                trajectories[(workbook.filename, sheet)] = frame
                reports.append(
                    validate_trajectory(
                        frame,
                        expected_dt=sheet_specs[sheet],
                        tolerances=config.tolerances,
                        source=workbook.filename,
                        sheet=sheet,
                    )
                )
        else:
            sheet_names = [name for name, _ in workbook.sheets]
            loaded = load_target_workbook(path, sheet_names)
            for sheet, frame in loaded.items():
                targets[(workbook.filename, sheet)] = frame
                reports.append(
                    validate_targets(
                        frame,
                        tolerances=config.tolerances,
                        source=workbook.filename,
                        sheet=sheet,
                    )
                )

    return DatasetBundle(trajectories=trajectories, targets=targets, reports=reports)


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="读取附件1—4并执行无损数据质量审计；不进行去噪、插值或问题求解。"
    )
    parser.add_argument("--source-dir", type=Path, help="附件目录；默认使用项目 source/ 并递归查找")
    parser.add_argument("--output-dir", type=Path, help="审计输出目录；默认 code/outputs/preprocess/")
    parser.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="严格模式下任一质量检查失败则退出码为1（默认启用）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command line entry point. Returns 0, 1 (quality), or 2 (I/O/config)."""

    args = _build_argument_parser().parse_args(argv)
    config = build_default_config(source_dir=args.source_dir, output_dir=args.output_dir)
    try:
        bundle = load_all_datasets(config)
        paths = write_quality_reports(bundle.reports, config.output_dir)
    except SchemaValidationError as exc:
        print(f"数据模式校验失败: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"附件读取或配置错误: {exc}", file=sys.stderr)
        return 2

    failed = [report for report in bundle.reports if report.status == "FAIL"]
    warning_count = sum(len(report.warnings) for report in bundle.reports)
    print(f"已检查 {len(bundle.reports)} 个工作表：FAIL={len(failed)}，WARNING={warning_count}")
    print(f"汇总: {paths['summary']}")
    print(f"详情: {paths['details']}")
    print(f"日志: {paths['log']}")
    if args.strict and failed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
