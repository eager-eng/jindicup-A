"""问题一：固定时间偏差估计与无噪声10 Hz轨迹重建。

符号约定：同一物理状态下 ``delta = t2 - t1``。因此方式2校正到
方式1参考时间轴时使用 ``tau2 = t2 - delta``。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
from typing import Any, Callable, Literal, Sequence

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator, interp1d
from scipy.optimize import minimize_scalar


InterpolationMethod = Literal["pchip", "linear", "cubic"]


@dataclass(frozen=True)
class AlignmentEstimate:
    """一次固定时间偏差估计的完整结果。"""

    delta_s: float
    loss: float
    success: bool
    message: str
    feasible_interval_s: tuple[float, float]
    overlap_interval_s: tuple[float, float]
    overlap_ratio: float
    scan: pd.DataFrame
    candidates: pd.DataFrame


@dataclass(frozen=True)
class Problem1Analysis:
    """问题一主结果、诊断表与10 Hz轨迹。"""

    alignment: AlignmentEstimate
    sensitivity: pd.DataFrame
    segment_stability: pd.DataFrame
    residuals: pd.DataFrame
    trajectory_10hz: pd.DataFrame
    metrics: dict[str, Any]


def _validate_times(time: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(time, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError(f"{name}必须是一维且至少包含2个时间戳")
    if not np.isfinite(values).all():
        raise ValueError(f"{name}包含NaN或无穷值")
    if np.any(np.diff(values) <= 0.0):
        raise ValueError(f"{name}必须严格递增")
    return values


def _validate_positions(position: np.ndarray, expected_rows: int, name: str) -> np.ndarray:
    values = np.asarray(position, dtype=np.float64)
    if values.shape != (expected_rows, 2):
        raise ValueError(f"{name}必须是形状为({expected_rows}, 2)的X/Y坐标数组")
    if not np.isfinite(values).all():
        raise ValueError(f"{name}包含NaN或无穷值")
    return values


def _validated_inputs(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    time1 = _validate_times(t1, "方式1时间")
    time2 = _validate_times(t2, "方式2时间")
    position1 = _validate_positions(p1, len(time1), "方式1位置")
    position2 = _validate_positions(p2, len(time2), "方式2位置")
    return time1, position1, time2, position2


def compute_feasible_delta_interval(
    t1: np.ndarray,
    t2: np.ndarray,
    overlap_ratio: float = 0.8,
) -> tuple[float, float]:
    """由重叠长度约束解析计算 ``delta=t2-t1`` 的可行区间。"""

    time1 = _validate_times(t1, "方式1时间")
    time2 = _validate_times(t2, "方式2时间")
    if not 0.0 < overlap_ratio <= 1.0:
        raise ValueError("overlap_ratio必须位于(0, 1]内")

    duration1 = float(time1[-1] - time1[0])
    duration2 = float(time2[-1] - time2[0])
    required_overlap = overlap_ratio * min(duration1, duration2)
    lower = float(time2[0] - time1[-1] + required_overlap)
    upper = float(time2[-1] - time1[0] - required_overlap)
    if lower > upper:
        raise ValueError("给定覆盖比例下不存在可行时间偏差")
    return lower, upper


def _make_interpolator(
    time: np.ndarray,
    position: np.ndarray,
    method: InterpolationMethod,
) -> Callable[[np.ndarray], np.ndarray]:
    if method == "pchip":
        return PchipInterpolator(time, position, axis=0, extrapolate=False)
    if method == "linear":
        return interp1d(
            time,
            position,
            axis=0,
            assume_sorted=True,
            bounds_error=False,
            fill_value=np.nan,
        )
    if method == "cubic":
        return CubicSpline(time, position, axis=0, bc_type="natural", extrapolate=False)
    raise ValueError(f"不支持的插值方法: {method}")


def _position_scale(p1: np.ndarray, p2: np.ndarray) -> float:
    all_positions = np.vstack((p1, p2))
    ranges = np.ptp(all_positions, axis=0)
    scale = float(np.linalg.norm(ranges))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("轨迹空间尺度必须大于0")
    return scale


def _make_position_loss(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
    overlap_ratio: float,
    interpolation: InterpolationMethod,
) -> Callable[[float], float]:
    interp1 = _make_interpolator(t1, p1, interpolation)
    interp2 = _make_interpolator(t2, p2, interpolation)
    scale = _position_scale(p1, p2)
    required_overlap = overlap_ratio * min(float(np.ptp(t1)), float(np.ptp(t2)))

    def loss(delta_s: float) -> float:
        common_start = max(float(t1[0]), float(t2[0] - delta_s))
        common_end = min(float(t1[-1]), float(t2[-1] - delta_s))
        if common_end - common_start < required_overlap - 1e-10:
            return float("inf")

        mask1 = (t1 >= common_start) & (t1 <= common_end)
        corrected2 = t2 - delta_s
        mask2 = (corrected2 >= common_start) & (corrected2 <= common_end)
        if not mask1.any() or not mask2.any():
            return float("inf")

        residual12 = p1[mask1] - np.asarray(interp2(t1[mask1] + delta_s))
        residual21 = p2[mask2] - np.asarray(interp1(t2[mask2] - delta_s))
        if not np.isfinite(residual12).all() or not np.isfinite(residual21).all():
            return float("inf")

        loss12 = float(np.mean(np.sum(residual12**2, axis=1)))
        loss21 = float(np.mean(np.sum(residual21**2, axis=1)))
        return (loss12 + loss21) / (2.0 * scale**2)

    return loss


def _scan_grid(lower: float, upper: float, step: float) -> np.ndarray:
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("coarse_step_s必须为正数")
    count = int(np.floor((upper - lower) / step))
    grid = lower + step * np.arange(count + 1, dtype=np.float64)
    if upper - grid[-1] > max(1e-12, step * 1e-10):
        grid = np.append(grid, upper)
    else:
        grid[-1] = upper
    return grid


def _local_minimum_indices(losses: np.ndarray) -> list[int]:
    finite_indices = np.flatnonzero(np.isfinite(losses))
    minima: list[int] = []
    for index in finite_indices:
        left = losses[index - 1] if index > 0 else float("inf")
        right = losses[index + 1] if index + 1 < len(losses) else float("inf")
        if losses[index] <= left and losses[index] <= right:
            minima.append(int(index))
    if not minima and len(finite_indices):
        minima.append(int(finite_indices[np.argmin(losses[finite_indices])]))
    return minima


def estimate_time_offset(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
    *,
    overlap_ratio: float = 0.8,
    coarse_step_s: float = 0.1,
    top_k: int = 5,
    interpolation: InterpolationMethod = "pchip",
    xatol_s: float = 1e-10,
) -> AlignmentEstimate:
    """以全局粗扫和多候选Brent有界优化估计固定时间偏差。"""

    time1, position1, time2, position2 = _validated_inputs(t1, p1, t2, p2)
    if top_k < 1:
        raise ValueError("top_k必须至少为1")
    if xatol_s <= 0.0:
        raise ValueError("xatol_s必须为正数")

    lower, upper = compute_feasible_delta_interval(time1, time2, overlap_ratio)
    objective = _make_position_loss(
        time1,
        position1,
        time2,
        position2,
        overlap_ratio,
        interpolation,
    )
    grid = _scan_grid(lower, upper, coarse_step_s)
    losses = np.asarray([objective(float(delta)) for delta in grid], dtype=np.float64)
    if not np.isfinite(losses).any():
        raise RuntimeError("可行区间内没有有限目标函数值")

    local_indices = _local_minimum_indices(losses)
    ranked_indices = sorted(local_indices, key=lambda index: losses[index])[:top_k]
    refined: list[dict[str, float | bool | str]] = []
    for index in ranked_indices:
        bracket_left = float(grid[max(0, index - 1)])
        bracket_right = float(grid[min(len(grid) - 1, index + 1)])
        trial_points: list[tuple[float, float, bool, str]] = [
            (bracket_left, objective(bracket_left), True, "区间端点"),
            (bracket_right, objective(bracket_right), True, "区间端点"),
        ]
        if bracket_right > bracket_left:
            result = minimize_scalar(
                objective,
                bounds=(bracket_left, bracket_right),
                method="bounded",
                options={"xatol": xatol_s, "maxiter": 1000},
            )
            trial_points.append((float(result.x), float(result.fun), bool(result.success), str(result.message)))
        best_trial = min(
            (trial for trial in trial_points if np.isfinite(trial[1])),
            key=lambda trial: trial[1],
        )
        refined.append(
            {
                "delta_s": best_trial[0],
                "loss": best_trial[1],
                "success": best_trial[2],
                "message": best_trial[3],
                "coarse_delta_s": float(grid[index]),
                "coarse_loss": float(losses[index]),
                "bracket_left_s": bracket_left,
                "bracket_right_s": bracket_right,
            }
        )

    candidates = pd.DataFrame(refined).sort_values(["loss", "delta_s"], ignore_index=True)
    best = candidates.iloc[0]
    delta_s = float(best["delta_s"])
    common_start = max(float(time1[0]), float(time2[0] - delta_s))
    common_end = min(float(time1[-1]), float(time2[-1] - delta_s))
    overlap = max(0.0, common_end - common_start)
    overlap_fraction = overlap / min(float(np.ptp(time1)), float(np.ptp(time2)))
    scan = pd.DataFrame({"delta_s": grid, "position_loss": losses})
    return AlignmentEstimate(
        delta_s=delta_s,
        loss=float(best["loss"]),
        success=bool(best["success"]) and np.isfinite(float(best["loss"])),
        message=str(best["message"]),
        feasible_interval_s=(lower, upper),
        overlap_interval_s=(common_start, common_end),
        overlap_ratio=float(overlap_fraction),
        scan=scan,
        candidates=candidates,
    )


def _merge_aligned_nodes(
    time: np.ndarray,
    position: np.ndarray,
    *,
    time_atol_s: float,
    position_atol_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time, kind="stable")
    sorted_time = time[order]
    sorted_position = position[order]
    merged_time: list[float] = []
    merged_position: list[np.ndarray] = []
    start = 0
    while start < len(sorted_time):
        end = start + 1
        while end < len(sorted_time) and sorted_time[end] - sorted_time[end - 1] <= time_atol_s:
            end += 1
        group_position = sorted_position[start:end]
        if len(group_position) > 1:
            pairwise = group_position[:, None, :] - group_position[None, :, :]
            max_distance = float(np.max(np.linalg.norm(pairwise, axis=2)))
            if max_distance > position_atol_m:
                raise ValueError(
                    "对齐后的近同时刻节点存在坐标冲突: "
                    f"time={float(np.mean(sorted_time[start:end])):.12g}s, "
                    f"max_distance={max_distance:.6g}m"
                )
        merged_time.append(float(np.mean(sorted_time[start:end])))
        merged_position.append(np.mean(group_position, axis=0))
        start = end

    result_time = np.asarray(merged_time, dtype=np.float64)
    result_position = np.asarray(merged_position, dtype=np.float64)
    if np.any(np.diff(result_time) <= 0.0):
        raise RuntimeError("节点合并后时间未严格递增")
    return result_time, result_position


def _matches_original_time(grid: np.ndarray, observations: np.ndarray, tolerance: float) -> np.ndarray:
    indices = np.searchsorted(observations, grid)
    right = np.clip(indices, 0, len(observations) - 1)
    left = np.clip(indices - 1, 0, len(observations) - 1)
    return np.minimum(np.abs(grid - observations[left]), np.abs(grid - observations[right])) <= tolerance


def reconstruct_10hz_trajectory(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
    *,
    delta_s: float,
    time_atol_s: float = 1e-8,
    position_atol_m: float = 1e-6,
) -> pd.DataFrame:
    """合并校正节点，并在两路观测时间并集内生成10 Hz轨迹。"""

    time1, position1, time2, position2 = _validated_inputs(t1, p1, t2, p2)
    if not np.isfinite(delta_s):
        raise ValueError("delta_s必须为有限数")
    if time_atol_s < 0.0 or position_atol_m < 0.0:
        raise ValueError("时间和位置容差不得为负")

    corrected2 = time2 - delta_s
    all_time = np.concatenate((time1, corrected2))
    all_position = np.vstack((position1, position2))
    node_time, node_position = _merge_aligned_nodes(
        all_time,
        all_position,
        time_atol_s=time_atol_s,
        position_atol_m=position_atol_m,
    )
    trajectory = PchipInterpolator(node_time, node_position, axis=0, extrapolate=False)

    union_start = min(float(time1[0]), float(corrected2[0]))
    union_end = max(float(time1[-1]), float(corrected2[-1]))
    first_tick = int(np.ceil((union_start - time_atol_s) * 10.0))
    last_tick = int(np.floor((union_end + time_atol_s) * 10.0))
    grid = np.arange(first_tick, last_tick + 1, dtype=np.int64).astype(np.float64) / 10.0

    in1 = (grid >= time1[0] - time_atol_s) & (grid <= time1[-1] + time_atol_s)
    in2 = (grid >= corrected2[0] - time_atol_s) & (grid <= corrected2[-1] + time_atol_s)
    observed_union = in1 | in2
    grid = grid[observed_union]
    in1 = in1[observed_union]
    in2 = in2[observed_union]
    evaluation_grid = np.clip(grid, node_time[0], node_time[-1])
    values = np.asarray(trajectory(evaluation_grid), dtype=np.float64)
    if not np.isfinite(values).all():
        raise RuntimeError("10 Hz网格产生了非有限插值结果")

    source_zone = np.select(
        (in1 & in2, in1 & ~in2, ~in1 & in2),
        ("双源融合", "方式1单源", "方式2单源"),
        default="无观测",
    )
    original_time = _matches_original_time(grid, time1, time_atol_s) | _matches_original_time(
        grid,
        corrected2,
        time_atol_s,
    )
    result = pd.DataFrame(
        {
            "time_s": grid,
            "x_m": values[:, 0],
            "y_m": values[:, 1],
            "source_zone": source_zone,
            "is_original_observation": original_time,
        }
    )
    if len(result) > 1 and not np.allclose(np.diff(result["time_s"]), 0.1, atol=1e-12, rtol=0.0):
        raise RuntimeError("连续观测并集内的10 Hz时间步长校验失败")
    return result


def _alignment_residuals(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
    delta_s: float,
    interpolation: InterpolationMethod,
) -> pd.DataFrame:
    interp1 = _make_interpolator(t1, p1, interpolation)
    interp2 = _make_interpolator(t2, p2, interpolation)
    common_start = max(float(t1[0]), float(t2[0] - delta_s))
    common_end = min(float(t1[-1]), float(t2[-1] - delta_s))

    mask1 = (t1 >= common_start) & (t1 <= common_end)
    corrected2 = t2 - delta_s
    mask2 = (corrected2 >= common_start) & (corrected2 <= common_end)
    error12 = p1[mask1] - np.asarray(interp2(t1[mask1] + delta_s))
    error21 = p2[mask2] - np.asarray(interp1(t2[mask2] - delta_s))

    forward = pd.DataFrame(
        {
            "direction": "1_to_2",
            "time_s": t1[mask1],
            "error_x_m": error12[:, 0],
            "error_y_m": error12[:, 1],
            "error_norm_m": np.linalg.norm(error12, axis=1),
        }
    )
    reverse = pd.DataFrame(
        {
            "direction": "2_to_1",
            "time_s": corrected2[mask2],
            "error_x_m": error21[:, 0],
            "error_y_m": error21[:, 1],
            "error_norm_m": np.linalg.norm(error21, axis=1),
        }
    )
    return pd.concat((forward, reverse), ignore_index=True)


def _segment_offset_diagnostics(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
    global_delta_s: float,
    *,
    segment_count: int,
    interpolation: InterpolationMethod,
    search_half_width_s: float,
    xatol_s: float,
) -> pd.DataFrame:
    if segment_count < 2:
        raise ValueError("segment_count必须至少为2")
    interp1 = _make_interpolator(t1, p1, interpolation)
    interp2 = _make_interpolator(t2, p2, interpolation)
    scale = _position_scale(p1, p2)
    common_start = max(float(t1[0]), float(t2[0] - global_delta_s))
    common_end = min(float(t1[-1]), float(t2[-1] - global_delta_s))
    edges = np.linspace(common_start, common_end, segment_count + 1)

    rows: list[dict[str, float | int | bool]] = []
    for segment_index, (left, right) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        include_right = segment_index == segment_count

        def objective(delta_s: float) -> float:
            corrected2 = t2 - delta_s
            mask1 = (t1 >= left) & ((t1 <= right) if include_right else (t1 < right))
            mask1 &= (t1 + delta_s >= t2[0]) & (t1 + delta_s <= t2[-1])
            mask2 = (corrected2 >= left) & (
                (corrected2 <= right) if include_right else (corrected2 < right)
            )
            mask2 &= (corrected2 >= t1[0]) & (corrected2 <= t1[-1])
            if np.count_nonzero(mask1) < 2 or np.count_nonzero(mask2) < 2:
                return float("inf")
            error12 = p1[mask1] - np.asarray(interp2(t1[mask1] + delta_s))
            error21 = p2[mask2] - np.asarray(interp1(t2[mask2] - delta_s))
            return (
                float(np.mean(np.sum(error12**2, axis=1)))
                + float(np.mean(np.sum(error21**2, axis=1)))
            ) / (2.0 * scale**2)

        lower = global_delta_s - search_half_width_s
        upper = global_delta_s + search_half_width_s
        result = minimize_scalar(
            objective,
            bounds=(lower, upper),
            method="bounded",
            options={"xatol": xatol_s, "maxiter": 1000},
        )
        trials = [
            (float(result.x), float(result.fun), bool(result.success)),
            (lower, objective(lower), True),
            (upper, objective(upper), True),
        ]
        delta_s, loss, success = min(
            (trial for trial in trials if np.isfinite(trial[1])),
            key=lambda trial: trial[1],
        )
        rows.append(
            {
                "segment": segment_index,
                "start_s": float(left),
                "end_s": float(right),
                "midpoint_s": float((left + right) / 2.0),
                "delta_s": delta_s,
                "position_loss": loss,
                "success": success,
            }
        )
    return pd.DataFrame(rows)


def analyze_problem1(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
    *,
    overlap_ratio: float = 0.8,
    coarse_step_s: float = 0.1,
    top_k: int = 5,
    sensitivity_methods: Sequence[InterpolationMethod] = ("pchip", "linear", "cubic"),
    segment_count: int = 5,
    xatol_s: float = 1e-10,
    time_atol_s: float = 1e-8,
    position_atol_m: float = 1e-6,
) -> Problem1Analysis:
    """执行问题一主模型并生成唯一性、稳定性及插值敏感性诊断。"""

    time1, position1, time2, position2 = _validated_inputs(t1, p1, t2, p2)
    methods = tuple(sensitivity_methods)
    if not methods or methods[0] != "pchip" or len(set(methods)) != len(methods):
        raise ValueError("sensitivity_methods必须以pchip开头且不得重复")

    estimates: dict[str, AlignmentEstimate] = {}
    sensitivity_rows: list[dict[str, float | bool | str]] = []
    for method in methods:
        estimate = estimate_time_offset(
            time1,
            position1,
            time2,
            position2,
            overlap_ratio=overlap_ratio,
            coarse_step_s=coarse_step_s,
            top_k=top_k,
            interpolation=method,
            xatol_s=xatol_s,
        )
        estimates[method] = estimate
        sensitivity_rows.append(
            {
                "interpolation": method,
                "delta_s": estimate.delta_s,
                "position_loss": estimate.loss,
                "overlap_ratio": estimate.overlap_ratio,
                "success": estimate.success,
            }
        )

    primary = estimates["pchip"]
    if not primary.success:
        raise RuntimeError(f"PCHIP时间偏差优化失败: {primary.message}")
    residuals = _alignment_residuals(
        time1,
        position1,
        time2,
        position2,
        primary.delta_s,
        "pchip",
    )
    segments = _segment_offset_diagnostics(
        time1,
        position1,
        time2,
        position2,
        primary.delta_s,
        segment_count=segment_count,
        interpolation="pchip",
        search_half_width_s=max(0.5, 2.0 * coarse_step_s),
        xatol_s=xatol_s,
    )
    trajectory = reconstruct_10hz_trajectory(
        time1,
        position1,
        time2,
        position2,
        delta_s=primary.delta_s,
        time_atol_s=time_atol_s,
        position_atol_m=position_atol_m,
    )

    errors = residuals[["error_x_m", "error_y_m"]].to_numpy(dtype=np.float64)
    error_norm = residuals["error_norm_m"].to_numpy(dtype=np.float64)
    second_ratio: float | None = None
    if len(primary.candidates) >= 2:
        best_loss = float(primary.candidates.loc[0, "loss"])
        second_loss = float(primary.candidates.loc[1, "loss"])
        second_ratio = second_loss / best_loss if best_loss > 0.0 else None
    segment_delta = segments["delta_s"].to_numpy(dtype=np.float64)
    if len(segments) >= 2:
        trend_slope = float(
            np.polyfit(segments["midpoint_s"].to_numpy(dtype=np.float64), segment_delta, 1)[0]
        )
    else:
        trend_slope = 0.0
    source_counts = trajectory["source_zone"].value_counts().to_dict()
    metrics: dict[str, Any] = {
        "delta_2_minus_1_s": primary.delta_s,
        "delta_1_minus_2_s": -primary.delta_s,
        "position_loss": primary.loss,
        "feasible_delta_min_s": primary.feasible_interval_s[0],
        "feasible_delta_max_s": primary.feasible_interval_s[1],
        "overlap_start_s": primary.overlap_interval_s[0],
        "overlap_end_s": primary.overlap_interval_s[1],
        "overlap_ratio": primary.overlap_ratio,
        "rmse_xy_m": float(np.sqrt(np.mean(np.sum(errors**2, axis=1)))),
        "mae_x_m": float(np.mean(np.abs(errors[:, 0]))),
        "mae_y_m": float(np.mean(np.abs(errors[:, 1]))),
        "max_error_m": float(np.max(error_norm)),
        "second_to_best_loss_ratio": second_ratio,
        "segment_delta_mean_s": float(np.mean(segment_delta)),
        "segment_delta_std_s": float(np.std(segment_delta, ddof=0)),
        "segment_delta_range_s": float(np.ptp(segment_delta)),
        "segment_delta_trend_s_per_s": trend_slope,
        "trajectory_start_s": float(trajectory["time_s"].iloc[0]),
        "trajectory_end_s": float(trajectory["time_s"].iloc[-1]),
        "trajectory_rows": int(len(trajectory)),
        "source_zone_counts": {str(key): int(value) for key, value in source_counts.items()},
    }
    return Problem1Analysis(
        alignment=primary,
        sensitivity=pd.DataFrame(sensitivity_rows),
        segment_stability=segments,
        residuals=residuals,
        trajectory_10hz=trajectory,
        metrics=metrics,
    )


def _write_problem1_figures(analysis: Problem1Analysis, figures_dir: Path) -> dict[str, Path]:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from output_localization import configure_chinese_matplotlib

    figures_dir.mkdir(parents=True, exist_ok=True)
    configure_chinese_matplotlib()
    paths: dict[str, Path] = {}

    scan = analysis.alignment.scan
    finite = np.isfinite(scan["position_loss"].to_numpy(dtype=np.float64))
    figure, axis = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
    axis.semilogy(
        scan.loc[finite, "delta_s"],
        np.maximum(scan.loc[finite, "position_loss"], np.finfo(np.float64).tiny),
        color="#2563EB",
        linewidth=1.0,
    )
    axis.axvline(
        analysis.alignment.delta_s,
        color="#DC2626",
        linestyle="--",
        linewidth=1.2,
        label=f"最优偏差 {analysis.alignment.delta_s:.4f} 秒",
    )
    axis.set_xlabel("方式2相对方式1的时间偏差/秒")
    axis.set_ylabel("无量纲双向位置损失")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    scan_path = figures_dir / "problem1_offset_objective.pdf"
    figure.savefig(scan_path, bbox_inches="tight")
    plt.close(figure)
    paths["figure_objective"] = scan_path

    trajectory = analysis.trajectory_10hz
    colors = {"方式1单源": "#F59E0B", "双源融合": "#2563EB", "方式2单源": "#10B981"}
    figure, axis = plt.subplots(figsize=(7.2, 6.0), constrained_layout=True)
    for zone in ("方式1单源", "双源融合", "方式2单源"):
        subset = trajectory.loc[trajectory["source_zone"] == zone]
        if not subset.empty:
            axis.plot(
                subset["x_m"],
                subset["y_m"],
                color=colors[zone],
                linewidth=1.2,
                label=zone,
            )
    axis.set_xlabel("横坐标/米")
    axis.set_ylabel("纵坐标/米")
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    trajectory_path = figures_dir / "problem1_10hz_trajectory.pdf"
    figure.savefig(trajectory_path, bbox_inches="tight")
    plt.close(figure)
    paths["figure_trajectory"] = trajectory_path
    return paths


def write_problem1_outputs(
    analysis: Problem1Analysis,
    output_dir: str | Path,
    *,
    figures_dir: str | Path | None = None,
    make_figures: bool = True,
) -> dict[str, Path]:
    """保存可复现的数值结果、诊断表、轨迹表和论文用PDF图。"""

    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": destination / "alignment_summary.json",
        "scan": destination / "offset_scan.csv",
        "candidates": destination / "offset_candidates.csv",
        "sensitivity": destination / "interpolation_sensitivity.csv",
        "segments": destination / "segment_stability.csv",
        "residuals": destination / "alignment_residuals.csv",
        "trajectory_csv": destination / "trajectory_10hz.csv",
        "trajectory_xlsx": destination / "trajectory_10hz.xlsx",
        "run_log": destination / "problem1.log",
    }
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "model": "双向PCHIP位置对齐与统一节点10Hz重建",
        "delta_definition": "delta=t2-t1；方式2校正时间=t2-delta",
        "metrics": analysis.metrics,
    }
    paths["summary"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    from output_localization import localize_table

    localize_table(analysis.alignment.scan).to_csv(paths["scan"], index=False, encoding="utf-8-sig")
    localize_table(analysis.alignment.candidates).to_csv(paths["candidates"], index=False, encoding="utf-8-sig")
    localize_table(analysis.sensitivity).to_csv(paths["sensitivity"], index=False, encoding="utf-8-sig")
    localize_table(analysis.segment_stability).to_csv(paths["segments"], index=False, encoding="utf-8-sig")
    localize_table(analysis.residuals).to_csv(paths["residuals"], index=False, encoding="utf-8-sig")
    trajectory_cn = localize_table(analysis.trajectory_10hz)
    trajectory_cn.to_csv(paths["trajectory_csv"], index=False, encoding="utf-8-sig")
    trajectory_cn.to_excel(paths["trajectory_xlsx"], index=False)
    log_lines = [
        f"生成时间: {summary['generated_at']}",
        f"Python: {sys.version.split()[0]}",
        "状态: PASS",
        f"方式2相对方式1时间偏差: {analysis.alignment.delta_s:.10f} s",
        f"双向位置RMSE: {analysis.metrics['rmse_xy_m']:.10e} m",
        f"10 Hz轨迹点数: {analysis.metrics['trajectory_rows']}",
        f"来源分区: {analysis.metrics['source_zone_counts']}",
    ]
    paths["run_log"].write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    if make_figures:
        figure_destination = (
            Path(figures_dir).resolve() if figures_dir is not None else destination / "figures"
        )
        paths.update(_write_problem1_figures(analysis, figure_destination))
    return paths


def _argument_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="求解问题一的固定时间偏差并生成完整10 Hz融合轨迹")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=project_root / "source",
        help="附件目录，程序会递归查找附件1—4",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "code" / "outputs" / "problem1",
        help="数值结果输出目录",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=project_root / "figures" / "problem1",
        help="PDF图表输出目录",
    )
    parser.add_argument("--overlap-ratio", type=float, default=0.8, help="最小公共覆盖比例")
    parser.add_argument("--coarse-step", type=float, default=0.1, help="全局粗搜步长/s")
    parser.add_argument("--top-k", type=int, default=5, help="精化的局部极小值候选数")
    parser.add_argument("--segments", type=int, default=5, help="固定偏差稳定性分段数")
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="不生成PDF图表",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _argument_parser().parse_args(argv)
    try:
        from preprocess import build_default_config, load_all_datasets

        preprocess_config = build_default_config(source_dir=args.source_dir)
        bundle = load_all_datasets(preprocess_config)
        failed = [report for report in bundle.reports if report.status == "FAIL"]
        if failed:
            names = ", ".join(f"{report.source}/{report.sheet}" for report in failed)
            raise ValueError(f"公共数据质量检查失败: {names}")

        frame1 = bundle.trajectories[("附件1.xlsx", "方式1(4Hz)")]
        frame2 = bundle.trajectories[("附件1.xlsx", "方式2(5Hz)")]
        time1 = frame1["time_s"].to_numpy(dtype=np.float64)
        position1 = frame1[["x_m", "y_m"]].to_numpy(dtype=np.float64)
        time2 = frame2["time_s"].to_numpy(dtype=np.float64)
        position2 = frame2[["x_m", "y_m"]].to_numpy(dtype=np.float64)
        analysis = analyze_problem1(
            time1,
            position1,
            time2,
            position2,
            overlap_ratio=args.overlap_ratio,
            coarse_step_s=args.coarse_step,
            top_k=args.top_k,
            segment_count=args.segments,
        )
        paths = write_problem1_outputs(
            analysis,
            args.output_dir,
            figures_dir=args.figures_dir,
            make_figures=not args.no_figures,
        )
    except (FileNotFoundError, OSError, KeyError) as error:
        print(f"输入或输出错误: {error}", file=sys.stderr)
        return 2
    except (ValueError, RuntimeError) as error:
        print(f"问题一求解失败: {error}", file=sys.stderr)
        return 1

    print(f"方式2相对方式1时间偏差: {analysis.alignment.delta_s:.6f} s")
    print(f"反向口径（方式1相对方式2）: {-analysis.alignment.delta_s:.6f} s")
    print(f"双向位置RMSE: {analysis.metrics['rmse_xy_m']:.6e} m")
    print(f"10 Hz轨迹点数: {analysis.metrics['trajectory_rows']}")
    for label, count in analysis.metrics["source_zone_counts"].items():
        print(f"{label}: {count}")
    print(f"结果目录: {Path(args.output_dir).resolve()}")
    print(f"生成文件数: {len(paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
