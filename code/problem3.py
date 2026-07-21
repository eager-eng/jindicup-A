"""问题三：系统偏差分级诊断与诊断驱动的异步 KF-RTS 融合。

符号约定：delta=t2-t1，方式2校正时间 tau2=t2-delta；相对空间偏差
b=z2-z1，方式2校正坐标 z2c=z2-b。方式1仅作为相对参考系，结果不表示
其绝对无偏。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from problem2 import (
    AlignmentResult,
    FusionResult,
    _bidirectional_residuals,
    _irls_bias_and_loss,
    _mad_scale,
    _overlap_interval,
    _scan_grid,
    calibrate_process_intensity,
    compute_feasible_delta_interval,
    estimate_measurement_covariance,
    fuse_asynchronous_trajectory,
    robust_smooth_trajectory,
)


@dataclass(frozen=True)
class HypothesisFit:
    model: str
    delta_s: float
    bias_m: np.ndarray
    profile_loss: float
    overlap_ratio: float
    feasible_interval_s: tuple[float, float]
    robust_scale_m: np.ndarray
    scan: pd.DataFrame
    candidates: pd.DataFrame
    residuals: pd.DataFrame


@dataclass(frozen=True)
class BootstrapResult:
    samples: pd.DataFrame
    block_length1: int
    block_length2: int
    bias_center_m: np.ndarray
    bias_covariance_m2: np.ndarray
    threshold: float
    origin_distance2: float
    origin_in_region: bool


@dataclass(frozen=True)
class DriftResult:
    block_summary: pd.DataFrame
    cusum: pd.DataFrame
    max_standardized_cusum: float
    constant_bias_supported: bool


@dataclass(frozen=True)
class Problem3Analysis:
    baseline: HypothesisFit
    h0: HypothesisFit
    h1: HypothesisFit
    bootstrap: BootstrapResult
    drift: DriftResult
    selected_model: str
    fusion: FusionResult
    trajectory_total: pd.DataFrame
    bootstrap_state_times_s: np.ndarray
    bootstrap_state_scenarios: np.ndarray
    bootstrap_state_position_covariances: np.ndarray
    oob_state_scenarios: np.ndarray
    oob_state_position_covariances: np.ndarray
    measurement_covariance1: np.ndarray
    measurement_covariance2: np.ndarray
    metrics: dict[str, Any]


def _validate_pair(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    output: list[np.ndarray] = []
    for source, (time, position) in enumerate(((t1, p1), (t2, p2)), start=1):
        time_array = np.asarray(time, dtype=np.float64)
        position_array = np.asarray(position, dtype=np.float64)
        if time_array.ndim != 1 or len(time_array) < 8:
            raise ValueError(f"方式{source}时间必须为一维且至少包含8个点")
        if position_array.shape != (len(time_array), 2):
            raise ValueError(f"方式{source}位置形状必须为({len(time_array)}, 2)")
        if not np.isfinite(time_array).all() or not np.isfinite(position_array).all():
            raise ValueError(f"方式{source}包含NaN或无穷值")
        if np.any(np.diff(time_array) <= 0.0):
            raise ValueError(f"方式{source}时间必须严格递增")
        output.extend((time_array, position_array))
    return output[0], output[1], output[2], output[3]


def native_smoothing_residuals(
    time_s: np.ndarray,
    position_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """返回鲁棒平滑拟合值及原生异步时刻残差，禁止精确插值残差。"""

    time = np.asarray(time_s, dtype=np.float64)
    position = np.asarray(position_m, dtype=np.float64)
    spline, _, _ = robust_smooth_trajectory(time, position)
    fitted = np.asarray(spline(time), dtype=np.float64)
    residuals = position - fitted
    if float(np.max(np.std(residuals, axis=0))) < 1e-12:
        raise ValueError("平滑残差退化为零，无法执行Bootstrap")
    return fitted, residuals


def _huber_loss(distance: np.ndarray, c: float) -> np.ndarray:
    return np.where(distance <= c, 0.5 * distance**2, c * distance - 0.5 * c**2)


def _profile_value(
    model: str,
    d12: np.ndarray,
    d21: np.ndarray,
    scale: np.ndarray,
    huber_c: float,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    if len(d12) == 0 or len(d21) == 0:
        return np.zeros(2), float("inf"), np.empty(0), np.empty(0)
    if model == "H1":
        return _irls_bias_and_loss(d12, d21, scale, huber_c)
    if model == "baseline":
        bias = 0.5 * (np.mean(d12, axis=0) + np.mean(d21, axis=0))
        loss = 0.25 * (
            float(np.mean(np.sum((d12 - bias) ** 2, axis=1)))
            + float(np.mean(np.sum((d21 - bias) ** 2, axis=1)))
        )
        return bias, loss, np.ones(len(d12)), np.ones(len(d21))
    if model != "H0":
        raise ValueError("model必须为baseline、H0或H1")
    bias = np.zeros(2)
    distance12 = np.linalg.norm(d12 / scale, axis=1)
    distance21 = np.linalg.norm(d21 / scale, axis=1)
    loss = 0.5 * float(np.mean(_huber_loss(distance12, huber_c)))
    loss += 0.5 * float(np.mean(_huber_loss(distance21, huber_c)))
    weight12 = np.minimum(1.0, huber_c / np.maximum(distance12, 1e-12))
    weight21 = np.minimum(1.0, huber_c / np.maximum(distance21, 1e-12))
    return bias, loss, weight12, weight21


def fit_alignment_model(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
    *,
    model: str,
    overlap_ratio: float = 0.8,
    coarse_step_s: float = 0.1,
    delta_bounds_s: tuple[float, float] | None = None,
    huber_c: float = 2.45,
    top_k: int = 5,
) -> HypothesisFit:
    """在完整可行域上独立优化 baseline、H0 或 H1。"""

    time1, position1, time2, position2 = _validate_pair(t1, p1, t2, p2)
    feasible = compute_feasible_delta_interval(time1, time2, overlap_ratio)
    if delta_bounds_s is not None:
        feasible = (
            max(feasible[0], float(delta_bounds_s[0])),
            min(feasible[1], float(delta_bounds_s[1])),
        )
    if feasible[0] >= feasible[1]:
        raise ValueError("时间偏差指定范围与覆盖率可行域没有交集")
    spline1, _, _ = robust_smooth_trajectory(time1, position1)
    spline2, _, _ = robust_smooth_trajectory(time2, position2)
    grid = _scan_grid(feasible[0], feasible[1], coarse_step_s)

    pilot_loss: list[float] = []
    for delta in grid:
        _, d12, _, d21 = _bidirectional_residuals(time1, time2, spline1, spline2, float(delta))
        center = np.median(np.vstack((d12, d21)), axis=0)
        pilot_loss.append(
            0.5 * float(np.mean(np.sum((d12 - center) ** 2, axis=1)))
            + 0.5 * float(np.mean(np.sum((d21 - center) ** 2, axis=1)))
        )
    pilot_delta = float(grid[int(np.argmin(pilot_loss))])
    _, pilot12, _, pilot21 = _bidirectional_residuals(
        time1, time2, spline1, spline2, pilot_delta
    )
    scale = _mad_scale(np.vstack((pilot12, pilot21)), minimum=1e-4)

    def profile(delta: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        _, _, ratio = _overlap_interval(time1, time2, float(delta))
        if ratio < overlap_ratio - 1e-10:
            return np.zeros(2), float("inf"), np.empty(0), np.empty(0)
        _, d12, _, d21 = _bidirectional_residuals(
            time1, time2, spline1, spline2, float(delta)
        )
        return _profile_value(model, d12, d21, scale, huber_c)

    rows: list[dict[str, float]] = []
    losses: list[float] = []
    for delta in grid:
        bias, loss, _, _ = profile(float(delta))
        _, _, ratio = _overlap_interval(time1, time2, float(delta))
        rows.append(
            {
                "delta_s": float(delta),
                "profile_loss": loss,
                "bias_x_m": float(bias[0]),
                "bias_y_m": float(bias[1]),
                "overlap_ratio": ratio,
            }
        )
        losses.append(loss)
    scan = pd.DataFrame(rows)
    local_indices = [
        index
        for index in range(1, len(grid) - 1)
        if losses[index] <= losses[index - 1] and losses[index] <= losses[index + 1]
    ]
    if not local_indices:
        local_indices = [int(np.argmin(losses))]
    selected = sorted(local_indices, key=lambda index: losses[index])[: max(1, top_k)]
    candidate_rows: list[dict[str, Any]] = []
    for index in selected:
        left = float(grid[max(index - 1, 0)])
        right = float(grid[min(index + 1, len(grid) - 1)])
        if right - left <= 1e-12:
            refined = float(grid[index])
            success = True
        else:
            optimum = minimize_scalar(
                lambda value: profile(float(value))[1],
                bounds=(left, right),
                method="bounded",
                options={"xatol": 1e-7, "maxiter": 80},
            )
            refined = float(optimum.x)
            success = bool(optimum.success)
        bias, loss, _, _ = profile(refined)
        candidate_rows.append(
            {
                "delta_s": refined,
                "profile_loss": loss,
                "bias_x_m": float(bias[0]),
                "bias_y_m": float(bias[1]),
                "success": success,
            }
        )
    candidates = pd.DataFrame(candidate_rows).sort_values("profile_loss").reset_index(drop=True)
    best = candidates.iloc[0]
    delta_hat = float(best["delta_s"])
    bias_hat, loss_hat, weight12, weight21 = profile(delta_hat)
    time12, d12, time21, d21 = _bidirectional_residuals(
        time1, time2, spline1, spline2, delta_hat
    )
    residuals = pd.concat(
        [
            pd.DataFrame(
                {
                    "time_s": time12,
                    "direction": "1_to_2",
                    "dx_m": d12[:, 0],
                    "dy_m": d12[:, 1],
                    "centered_dx_m": d12[:, 0] - bias_hat[0],
                    "centered_dy_m": d12[:, 1] - bias_hat[1],
                    "robust_weight": weight12,
                }
            ),
            pd.DataFrame(
                {
                    "time_s": time21,
                    "direction": "2_to_1",
                    "dx_m": d21[:, 0],
                    "dy_m": d21[:, 1],
                    "centered_dx_m": d21[:, 0] - bias_hat[0],
                    "centered_dy_m": d21[:, 1] - bias_hat[1],
                    "robust_weight": weight21,
                }
            ),
        ],
        ignore_index=True,
    )
    _, _, achieved_overlap = _overlap_interval(time1, time2, delta_hat)
    return HypothesisFit(
        model=model,
        delta_s=delta_hat,
        bias_m=np.asarray(bias_hat, dtype=np.float64),
        profile_loss=float(loss_hat),
        overlap_ratio=float(achieved_overlap),
        feasible_interval_s=feasible,
        robust_scale_m=np.asarray(scale, dtype=np.float64),
        scan=scan,
        candidates=candidates,
        residuals=residuals,
    )


def moving_block_resample(
    residuals: np.ndarray,
    *,
    block_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """按完整连续块重采样，并截断至原序列长度。"""

    values = np.asarray(residuals, dtype=np.float64)
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("residuals必须为至少两行的二维数组")
    length = int(block_length)
    if not 1 <= length <= len(values):
        raise ValueError("block_length超出有效范围")
    starts = np.arange(0, len(values) - length + 1)
    blocks: list[np.ndarray] = []
    while sum(len(block) for block in blocks) < len(values):
        start = int(rng.choice(starts))
        blocks.append(values[start : start + length])
    return np.vstack(blocks)[: len(values)].copy()


def estimate_block_length(residuals: np.ndarray, *, threshold: float = 0.1) -> int:
    values = np.asarray(residuals, dtype=np.float64)
    maximum = max(2, min(len(values) // 5, 100))
    centered = values - np.mean(values, axis=0)
    denominators = np.sum(centered**2, axis=0)
    for lag in range(2, maximum + 1):
        numerator = np.sum(centered[:-lag] * centered[lag:], axis=0)
        acf = numerator / np.maximum(denominators, 1e-12)
        if np.all(np.abs(acf) < threshold):
            return max(4, lag)
    return maximum


def empirical_mahalanobis_region(
    samples: np.ndarray,
    *,
    level: float = 0.95,
) -> dict[str, Any]:
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 5:
        raise ValueError("二维经验置信域至少需要5个Bootstrap样本")
    if not 0.5 < level < 1.0:
        raise ValueError("level必须位于(0.5, 1)")
    center = np.mean(values, axis=0)
    covariance = np.cov(values, rowvar=False, ddof=1)
    ridge = max(float(np.trace(covariance)) * 1e-10, 1e-12)
    covariance = 0.5 * (covariance + covariance.T) + ridge * np.eye(2)
    inverse = np.linalg.inv(covariance)
    centered = values - center
    distances = np.einsum("ni,ij,nj->n", centered, inverse, centered)
    threshold = float(np.quantile(distances, level, method="linear"))
    origin_distance = float(center @ inverse @ center)
    return {
        "center": center,
        "covariance": covariance,
        "threshold": threshold,
        "origin_distance2": origin_distance,
        "origin_in_region": bool(origin_distance <= threshold),
    }


def bootstrap_alignment(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
    h1_fit: HypothesisFit,
    *,
    samples: int,
    seed: int,
    block_length1: int | None = None,
    block_length2: int | None = None,
    overlap_ratio: float = 0.8,
    coarse_step_s: float = 0.5,
    huber_c: float = 2.45,
) -> BootstrapResult:
    if samples < 5:
        raise ValueError("Bootstrap样本数至少为5")
    fitted1, residual1 = native_smoothing_residuals(t1, p1)
    fitted2, residual2 = native_smoothing_residuals(t2, p2)
    length1 = block_length1 or estimate_block_length(residual1)
    length2 = block_length2 or estimate_block_length(residual2)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for replicate in range(samples):
        resample_seed = int(rng.integers(0, np.iinfo(np.int64).max, endpoint=False))
        replicate_rng = np.random.default_rng(resample_seed)
        p1_star = fitted1 + moving_block_resample(
            residual1, block_length=length1, rng=replicate_rng
        )
        p2_star = fitted2 + moving_block_resample(
            residual2, block_length=length2, rng=replicate_rng
        )
        try:
            h0_star = fit_alignment_model(
                t1,
                p1_star,
                t2,
                p2_star,
                model="H0",
                overlap_ratio=overlap_ratio,
                coarse_step_s=coarse_step_s,
                delta_bounds_s=h1_fit.feasible_interval_s,
                huber_c=huber_c,
                top_k=3,
            )
            h1_star = fit_alignment_model(
                t1,
                p1_star,
                t2,
                p2_star,
                model="H1",
                overlap_ratio=overlap_ratio,
                coarse_step_s=coarse_step_s,
                delta_bounds_s=h1_fit.feasible_interval_s,
                huber_c=huber_c,
                top_k=3,
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        rows.append(
            {
                "replicate": replicate,
                "resample_seed": resample_seed,
                "delta_h0_s": h0_star.delta_s,
                "delta_h1_s": h1_star.delta_s,
                "bias_x_m": h1_star.bias_m[0],
                "bias_y_m": h1_star.bias_m[1],
                "loss_h0": h0_star.profile_loss,
                "loss_h1": h1_star.profile_loss,
            }
        )
    table = pd.DataFrame(rows)
    if len(table) < max(5, int(0.8 * samples)):
        raise RuntimeError("Bootstrap有效重采样次数不足80%")
    region = empirical_mahalanobis_region(table[["bias_x_m", "bias_y_m"]].to_numpy())
    return BootstrapResult(
        samples=table,
        block_length1=length1,
        block_length2=length2,
        bias_center_m=region["center"],
        bias_covariance_m2=region["covariance"],
        threshold=region["threshold"],
        origin_distance2=region["origin_distance2"],
        origin_in_region=region["origin_in_region"],
    )


def diagnose_constant_bias(residuals: pd.DataFrame, *, blocks: int = 10) -> DriftResult:
    ordered = residuals.sort_values("time_s").reset_index(drop=True)
    centered = ordered[["centered_dx_m", "centered_dy_m"]].to_numpy(dtype=np.float64)
    chunks = [chunk for chunk in np.array_split(np.arange(len(ordered)), blocks) if len(chunk)]
    rows: list[dict[str, float]] = []
    for number, indices in enumerate(chunks, start=1):
        rows.append(
            {
                "block": number,
                "time_mid_s": float(np.mean(ordered.loc[indices, "time_s"])),
                "mean_dx_m": float(np.mean(centered[indices, 0])),
                "mean_dy_m": float(np.mean(centered[indices, 1])),
                "count": len(indices),
            }
        )
    scale = np.maximum(_mad_scale(centered), 1e-6)
    standardized = centered / scale
    cumulative = np.cumsum(standardized - np.mean(standardized, axis=0), axis=0)
    normalized = cumulative / np.sqrt(max(len(centered), 1))
    maximum = float(np.max(np.abs(normalized)))
    cusum = pd.DataFrame(
        {
            "time_s": ordered["time_s"],
            "cusum_x": normalized[:, 0],
            "cusum_y": normalized[:, 1],
        }
    )
    return DriftResult(
        block_summary=pd.DataFrame(rows),
        cusum=cusum,
        max_standardized_cusum=maximum,
        constant_bias_supported=bool(maximum <= 2.0),
    )


def _as_alignment_result(fit: HypothesisFit) -> AlignmentResult:
    return AlignmentResult(
        delta_s=fit.delta_s,
        bias_m=fit.bias_m,
        profile_loss=fit.profile_loss,
        overlap_ratio=fit.overlap_ratio,
        feasible_interval_s=fit.feasible_interval_s,
        robust_scale_m=fit.robust_scale_m,
        scan=fit.scan,
        candidates=fit.candidates,
        residuals=fit.residuals,
    )


def _interpolate_columns(frame: pd.DataFrame, times: np.ndarray, columns: list[str]) -> np.ndarray:
    source_time = frame["time_s"].to_numpy(dtype=np.float64)
    return np.column_stack(
        [np.interp(times, source_time, frame[column].to_numpy(dtype=np.float64)) for column in columns]
    )


def _total_covariance_trajectory(
    base: FusionResult,
    bootstrap: BootstrapResult,
    selected_model: str,
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    *,
    fusion_samples: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    result = base.trajectory_10hz.copy()
    result = result.rename(
        columns={
            "position_cov_xx_m2": "conditional_position_cov_xx_m2",
            "position_cov_xy_m2": "conditional_position_cov_xy_m2",
            "position_cov_yy_m2": "conditional_position_cov_yy_m2",
            "position_std_x_m": "conditional_position_std_x_m",
            "position_std_y_m": "conditional_position_std_y_m",
        }
    )
    times = result["time_s"].to_numpy(dtype=np.float64)
    fitted1, residual1 = native_smoothing_residuals(t1, p1)
    fitted2, residual2 = native_smoothing_residuals(t2, p2)
    state_samples: list[np.ndarray] = []
    covariance_samples: list[np.ndarray] = []
    subset = bootstrap.samples.head(max(0, fusion_samples))
    for row in subset.itertuples(index=False):
        replicate_rng = np.random.default_rng(int(row.resample_seed))
        p1_star = fitted1 + moving_block_resample(
            residual1, block_length=bootstrap.block_length1, rng=replicate_rng
        )
        p2_star = fitted2 + moving_block_resample(
            residual2, block_length=bootstrap.block_length2, rng=replicate_rng
        )
        delta = float(row.delta_h0_s if selected_model == "H0" else row.delta_h1_s)
        bias = np.zeros(2) if selected_model == "H0" else np.array([row.bias_x_m, row.bias_y_m])
        try:
            sample_fusion = fuse_asynchronous_trajectory(
                t1,
                p1_star,
                t2 - delta,
                p2_star - bias,
                measurement_covariance1=r1,
                measurement_covariance2=r2,
                process_intensity=base.process_intensity,
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        sample_frame = sample_fusion.trajectory_10hz
        valid = (times >= sample_frame["time_s"].iloc[0]) & (times <= sample_frame["time_s"].iloc[-1])
        states = np.full((len(times), 6), np.nan)
        covariances = np.full((len(times), 3), np.nan)
        states[valid] = _interpolate_columns(
            sample_frame,
            times[valid],
            ["x_m", "y_m", "vx_mps", "vy_mps", "ax_mps2", "ay_mps2"],
        )
        covariances[valid] = _interpolate_columns(
            sample_frame,
            times[valid],
            ["position_cov_xx_m2", "position_cov_xy_m2", "position_cov_yy_m2"],
        )
        state_samples.append(states)
        covariance_samples.append(covariances)

    if state_samples:
        state_cube = np.asarray(state_samples, dtype=np.float64)
        covariance_cube = np.asarray(covariance_samples, dtype=np.float64)
        # 不对任何 Bootstrap 场景做时域外推。不同重采样得到的时间偏差会令
        # 统一时间轴两端相差少量节点，因此只保留所有场景共同有定义的严格交集。
        common_valid = np.all(np.isfinite(state_cube), axis=(0, 2)) & np.all(
            np.isfinite(covariance_cube), axis=(0, 2)
        )
        if not np.any(common_valid):
            raise RuntimeError("Bootstrap 状态场景不存在共同的有限时间区间")
        result = result.loc[common_valid].reset_index(drop=True)
        times = times[common_valid]
        state_cube = state_cube[:, common_valid, :]
        covariance_cube = covariance_cube[:, common_valid, :]

    conditional = result[
        [
            "conditional_position_cov_xx_m2",
            "conditional_position_cov_xy_m2",
            "conditional_position_cov_yy_m2",
        ]
    ].to_numpy(dtype=np.float64)
    total = conditional.copy()
    effective = np.zeros(len(times), dtype=int)
    if state_samples:
        for index in range(len(times)):
            valid = np.isfinite(state_cube[:, index, 0])
            effective[index] = int(np.sum(valid))
            if effective[index] < 2:
                continue
            within = np.nanmean(covariance_cube[valid, index], axis=0)
            between = np.cov(state_cube[valid, index, :2].T, ddof=1)
            total[index] = [
                within[0] + between[0, 0],
                within[1] + between[0, 1],
                within[2] + between[1, 1],
            ]
    result["total_position_cov_xx_m2"] = np.maximum(total[:, 0], 0.0)
    result["total_position_cov_xy_m2"] = total[:, 1]
    result["total_position_cov_yy_m2"] = np.maximum(total[:, 2], 0.0)
    result["total_position_std_x_m"] = np.sqrt(result["total_position_cov_xx_m2"])
    result["total_position_std_y_m"] = np.sqrt(result["total_position_cov_yy_m2"])
    result["parameter_bootstrap_effective_n"] = effective
    if not state_samples:
        return (
            result,
            times,
            np.empty((0, len(times), 6), dtype=np.float32),
            np.empty((0, len(times), 3), dtype=np.float32),
        )
    return (
        result,
        times,
        np.asarray(state_cube, dtype=np.float32),
        np.asarray(covariance_cube, dtype=np.float32),
    )


def analyze_problem3(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
    *,
    overlap_ratio: float = 0.8,
    coarse_step_s: float = 0.1,
    delta_bounds_s: tuple[float, float] | None = None,
    huber_c: float = 2.45,
    bootstrap_samples: int = 1000,
    bootstrap_coarse_step_s: float = 0.5,
    fusion_bootstrap_samples: int | None = None,
    oob_samples: int = 0,
    block_length1: int | None = None,
    block_length2: int | None = None,
    seed: int = 20260720,
    q_bounds: tuple[float, float] = (1e-10, 1e2),
) -> Problem3Analysis:
    time1, position1, time2, position2 = _validate_pair(t1, p1, t2, p2)
    common = dict(
        overlap_ratio=overlap_ratio,
        coarse_step_s=coarse_step_s,
        delta_bounds_s=delta_bounds_s,
        huber_c=huber_c,
        top_k=5,
    )
    baseline = fit_alignment_model(time1, position1, time2, position2, model="baseline", **common)
    h0 = fit_alignment_model(time1, position1, time2, position2, model="H0", **common)
    h1 = fit_alignment_model(time1, position1, time2, position2, model="H1", **common)
    bootstrap = bootstrap_alignment(
        time1,
        position1,
        time2,
        position2,
        h1,
        samples=bootstrap_samples,
        seed=seed,
        block_length1=block_length1,
        block_length2=block_length2,
        overlap_ratio=overlap_ratio,
        coarse_step_s=bootstrap_coarse_step_s,
        huber_c=huber_c,
    )
    if oob_samples < 0:
        raise ValueError("袋外Bootstrap次数不能为负数")
    oob_bootstrap = (
        bootstrap_alignment(
            time1,
            position1,
            time2,
            position2,
            h1,
            samples=oob_samples,
            seed=seed + 1_000_003,
            block_length1=block_length1,
            block_length2=block_length2,
            overlap_ratio=overlap_ratio,
            coarse_step_s=bootstrap_coarse_step_s,
            huber_c=huber_c,
        )
        if oob_samples > 0
        else None
    )
    drift = diagnose_constant_bias(h1.residuals)
    selected_model = "H0" if bootstrap.origin_in_region else "H1"
    h2_triggered = selected_model == "H1" and not drift.constant_bias_supported
    # H2 only enters the candidate set here. Without additional marginal-likelihood and
    # blocked-CV evidence, the code conservatively retains H1 instead of overfitting drift.
    selected = h0 if selected_model == "H0" else h1
    corrected_time2 = time2 - selected.delta_s
    corrected_position2 = position2 - selected.bias_m
    r1 = estimate_measurement_covariance(position1)
    r2 = estimate_measurement_covariance(corrected_position2)
    q = calibrate_process_intensity(
        time1,
        position1,
        corrected_time2,
        corrected_position2,
        r1,
        r2,
        q_bounds=q_bounds,
    )
    fusion = fuse_asynchronous_trajectory(
        time1,
        position1,
        corrected_time2,
        corrected_position2,
        measurement_covariance1=r1,
        measurement_covariance2=r2,
        process_intensity=q,
    )
    scenario_limit = len(bootstrap.samples) if fusion_bootstrap_samples is None else min(
        fusion_bootstrap_samples, len(bootstrap.samples)
    )
    total, scenario_times, state_scenarios, state_covariances = _total_covariance_trajectory(
        fusion,
        bootstrap,
        selected_model,
        time1,
        position1,
        time2,
        position2,
        r1,
        r2,
        fusion_samples=scenario_limit,
    )
    if oob_bootstrap is not None:
        _, oob_times, oob_state_scenarios, oob_state_covariances = _total_covariance_trajectory(
            fusion,
            oob_bootstrap,
            selected_model,
            time1,
            position1,
            time2,
            position2,
            r1,
            r2,
            fusion_samples=len(oob_bootstrap.samples),
        )
        if not np.array_equal(scenario_times, oob_times):
            # 主样本与独立袋外样本的极端时间偏差可能令严格共同区间相差
            # 一两个 10 Hz 节点；再次取二者交集，仍坚持不做任何时域外推。
            common_times = np.intersect1d(scenario_times, oob_times)
            if common_times.size == 0:
                raise RuntimeError("Bootstrap主场景与袋外场景不存在共同时间区间")
            primary_indices = np.searchsorted(scenario_times, common_times)
            oob_indices = np.searchsorted(oob_times, common_times)
            total = total.iloc[primary_indices].reset_index(drop=True)
            state_scenarios = state_scenarios[:, primary_indices, :]
            state_covariances = state_covariances[:, primary_indices, :]
            oob_state_scenarios = oob_state_scenarios[:, oob_indices, :]
            oob_state_covariances = oob_state_covariances[:, oob_indices, :]
            scenario_times = common_times
    else:
        oob_state_scenarios = np.empty((0, len(scenario_times), 6), dtype=np.float32)
        oob_state_covariances = np.empty((0, len(scenario_times), 3), dtype=np.float32)
    h1_residual = h1.residuals[["centered_dx_m", "centered_dy_m"]].to_numpy()
    metrics: dict[str, Any] = {
        "selected_model": selected_model,
        "h2_drift_candidate": h2_triggered,
        "sign_convention": "delta=t2-t1; tau2=t2-delta; corrected_position2=z2-b",
        "bootstrap_requested": bootstrap_samples,
        "bootstrap_valid": len(bootstrap.samples),
        "fusion_bootstrap_used": len(state_scenarios),
        "oob_bootstrap_requested": oob_samples,
        "oob_bootstrap_valid": len(oob_state_scenarios),
        "alignment_rmse_m": float(np.sqrt(np.mean(np.sum(h1_residual**2, axis=1)))),
        "huber_downweight_fraction": float(np.mean(h1.residuals["robust_weight"] < 0.999999)),
        # The total-covariance trajectory is restricted to the common finite
        # support of every primary and OOB bootstrap scenario.  Report the
        # source counts on that delivered time axis, not on the slightly wider
        # conditional KF-RTS trajectory.
        "source_zone_counts": total["source_zone"].value_counts().to_dict(),
        "trajectory_10hz_points": int(len(total)),
        "trajectory_start_s": float(total["time_s"].iloc[0]),
        "trajectory_end_s": float(total["time_s"].iloc[-1]),
        "state_scenarios_all_finite": bool(
            np.isfinite(state_scenarios).all()
            and np.isfinite(state_covariances).all()
            and np.isfinite(oob_state_scenarios).all()
            and np.isfinite(oob_state_covariances).all()
        ),
        "conditional_covariance_scope": "conditional_on_selected_delta_bias_q_R1_R2",
        "total_covariance_scope": "mean_conditional_plus_bootstrap_between_estimate_covariance",
    }
    return Problem3Analysis(
        baseline=baseline,
        h0=h0,
        h1=h1,
        bootstrap=bootstrap,
        drift=drift,
        selected_model=selected_model,
        fusion=fusion,
        trajectory_total=total,
        bootstrap_state_times_s=scenario_times,
        bootstrap_state_scenarios=state_scenarios,
        bootstrap_state_position_covariances=state_covariances,
        oob_state_scenarios=oob_state_scenarios,
        oob_state_position_covariances=oob_state_covariances,
        measurement_covariance1=r1,
        measurement_covariance2=r2,
        metrics=metrics,
    )


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"无法序列化类型: {type(value).__name__}")


def _write_figures(analysis: Problem3Analysis, figures_dir: Path) -> dict[str, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    from output_localization import configure_chinese_matplotlib, translate_label

    configure_chinese_matplotlib()

    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    axis.plot(analysis.h0.scan["delta_s"], analysis.h0.scan["profile_loss"], label=translate_label("H0"), lw=1.1)
    axis.plot(analysis.h1.scan["delta_s"], analysis.h1.scan["profile_loss"], label=translate_label("H1"), lw=1.1)
    axis.axvline(analysis.h0.delta_s, color="#377eb8", ls="--", lw=0.9)
    axis.axvline(analysis.h1.delta_s, color="#e41a1c", ls="--", lw=0.9)
    axis.set_xlabel(translate_label("Time offset / s"))
    axis.set_ylabel(translate_label("Profile loss"))
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    paths["profile_figure"] = figures_dir / "problem3_competing_profiles.pdf"
    figure.savefig(paths["profile_figure"], bbox_inches="tight")
    plt.close(figure)

    samples = analysis.bootstrap.samples[["bias_x_m", "bias_y_m"]].to_numpy()
    center = analysis.bootstrap.bias_center_m
    covariance = analysis.bootstrap.bias_covariance_m2
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    width, height = 2.0 * np.sqrt(np.maximum(eigenvalues, 0.0) * analysis.bootstrap.threshold)
    angle = float(np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])))
    figure, axis = plt.subplots(figsize=(5.8, 5.2))
    axis.scatter(samples[:, 0], samples[:, 1], s=8, alpha=0.35, color="#4c78a8")
    axis.add_patch(Ellipse(center, width, height, angle=angle, fill=False, lw=1.4, color="#e45756"))
    axis.scatter([0.0], [0.0], marker="x", s=60, color="black", label=translate_label("Origin"))
    axis.scatter([center[0]], [center[1]], marker="+", s=70, color="#e45756", label=translate_label("Bootstrap center"))
    axis.set_xlabel(translate_label("Relative bias X / m"))
    axis.set_ylabel(translate_label("Relative bias Y / m"))
    axis.set_aspect("equal", adjustable="datalim")
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    paths["bootstrap_figure"] = figures_dir / "problem3_bias_confidence_region.pdf"
    figure.savefig(paths["bootstrap_figure"], bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.0, 4.2))
    axis.plot(analysis.drift.cusum["time_s"], analysis.drift.cusum["cusum_x"], label=translate_label("X"))
    axis.plot(analysis.drift.cusum["time_s"], analysis.drift.cusum["cusum_y"], label=translate_label("Y"))
    axis.axhline(2.0, color="black", ls="--", lw=0.8)
    axis.axhline(-2.0, color="black", ls="--", lw=0.8)
    axis.set_xlabel(translate_label("Time / s"))
    axis.set_ylabel(translate_label("Standardized CUSUM"))
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    paths["drift_figure"] = figures_dir / "problem3_bias_stability.pdf"
    figure.savefig(paths["drift_figure"], bbox_inches="tight")
    plt.close(figure)

    trajectory = analysis.trajectory_total
    figure, axis = plt.subplots(figsize=(7.0, 5.2))
    axis.plot(trajectory["x_m"], trajectory["y_m"], color="#c23b22", lw=1.1)
    axis.set_xlabel(translate_label("X / m"))
    axis.set_ylabel(translate_label("Y / m"))
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    paths["trajectory_figure"] = figures_dir / "problem3_10hz_trajectory.pdf"
    figure.savefig(paths["trajectory_figure"], bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.0, 4.2))
    conditional = np.sqrt(
        trajectory["conditional_position_cov_xx_m2"]
        + trajectory["conditional_position_cov_yy_m2"]
    )
    total = np.sqrt(
        trajectory["total_position_cov_xx_m2"] + trajectory["total_position_cov_yy_m2"]
    )
    axis.plot(trajectory["time_s"], conditional, label=translate_label("Conditional"), lw=1.0)
    axis.plot(trajectory["time_s"], total, label=translate_label("Total"), lw=1.0)
    axis.set_xlabel(translate_label("Time / s"))
    axis.set_ylabel(translate_label("Position uncertainty / m"))
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    paths["uncertainty_figure"] = figures_dir / "problem3_uncertainty.pdf"
    figure.savefig(paths["uncertainty_figure"], bbox_inches="tight")
    plt.close(figure)
    return paths


def write_problem3_outputs(
    analysis: Problem3Analysis,
    output_dir: str | Path,
    *,
    figures_dir: str | Path | None = None,
    make_figures: bool = True,
) -> dict[str, Path]:
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    paths = {
        "trajectory_csv": destination / "trajectory_10hz_total_covariance.csv",
        "trajectory_xlsx": destination / "trajectory_10hz_total_covariance.xlsx",
        "bootstrap_samples": destination / "bootstrap_alignment_samples.csv",
        "h0_scan": destination / "h0_profile_scan.csv",
        "h1_scan": destination / "h1_profile_scan.csv",
        "h1_residuals": destination / "h1_alignment_residuals.csv",
        "drift_blocks": destination / "bias_drift_blocks.csv",
        "innovations": destination / "innovations.csv",
        "summary": destination / "problem3_summary.json",
        "run_log": destination / "problem3.log",
        "bootstrap_state_scenarios": destination / "bootstrap_state_scenarios.npz",
        "oob_state_scenarios": destination / "bootstrap_state_scenarios_oob.npz",
    }
    from output_localization import localize_table

    trajectory_cn = localize_table(analysis.trajectory_total)
    trajectory_cn.to_csv(paths["trajectory_csv"], index=False, encoding="utf-8-sig")
    trajectory_cn.to_excel(paths["trajectory_xlsx"], index=False)
    localize_table(analysis.bootstrap.samples).to_csv(paths["bootstrap_samples"], index=False, encoding="utf-8-sig")
    localize_table(analysis.h0.scan).to_csv(paths["h0_scan"], index=False, encoding="utf-8-sig")
    localize_table(analysis.h1.scan).to_csv(paths["h1_scan"], index=False, encoding="utf-8-sig")
    localize_table(analysis.h1.residuals).to_csv(paths["h1_residuals"], index=False, encoding="utf-8-sig")
    localize_table(analysis.drift.block_summary).to_csv(paths["drift_blocks"], index=False, encoding="utf-8-sig")
    localize_table(analysis.fusion.innovations).to_csv(paths["innovations"], index=False, encoding="utf-8-sig")
    np.savez_compressed(
        paths["bootstrap_state_scenarios"],
        time_s=analysis.bootstrap_state_times_s,
        states=analysis.bootstrap_state_scenarios,
        position_covariances=analysis.bootstrap_state_position_covariances,
    )
    np.savez_compressed(
        paths["oob_state_scenarios"],
        time_s=analysis.bootstrap_state_times_s,
        states=analysis.oob_state_scenarios,
        position_covariances=analysis.oob_state_position_covariances,
    )
    summary = {
        "selected_model": analysis.selected_model,
        "sign_convention": analysis.metrics["sign_convention"],
        "baseline": {"delta_s": analysis.baseline.delta_s, "bias_m": analysis.baseline.bias_m, "loss": analysis.baseline.profile_loss},
        "H0": {"delta_s": analysis.h0.delta_s, "bias_m": analysis.h0.bias_m, "loss": analysis.h0.profile_loss},
        "H1": {"delta_s": analysis.h1.delta_s, "bias_m": analysis.h1.bias_m, "loss": analysis.h1.profile_loss},
        "bootstrap": {
            "valid_samples": len(analysis.bootstrap.samples),
            "block_length1": analysis.bootstrap.block_length1,
            "block_length2": analysis.bootstrap.block_length2,
            "bias_center_m": analysis.bootstrap.bias_center_m,
            "bias_covariance_m2": analysis.bootstrap.bias_covariance_m2,
            "threshold": analysis.bootstrap.threshold,
            "origin_distance2": analysis.bootstrap.origin_distance2,
            "origin_in_region": analysis.bootstrap.origin_in_region,
            "state_scenario_count": len(analysis.bootstrap_state_scenarios),
            "oob_state_scenario_count": len(analysis.oob_state_scenarios),
            "state_dimension": 6,
            "state_scenario_file": paths["bootstrap_state_scenarios"].name,
            "oob_state_scenario_file": paths["oob_state_scenarios"].name,
        },
        "drift": {
            "max_standardized_cusum": analysis.drift.max_standardized_cusum,
            "constant_bias_supported": analysis.drift.constant_bias_supported,
        },
        "measurement_covariance1": analysis.measurement_covariance1,
        "measurement_covariance2": analysis.measurement_covariance2,
        "process_intensity": analysis.fusion.process_intensity,
        "metrics": analysis.metrics,
    }
    paths["summary"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_value) + "\n",
        encoding="utf-8",
    )
    paths["run_log"].write_text(
        "\n".join(
            [
                f"运行时间: {datetime.now().isoformat(timespec='seconds')}",
                f"Python: {platform.python_version()}",
                f"平台: {platform.platform()}",
                f"诊断模型: {analysis.selected_model}",
                f"H0时差: {analysis.h0.delta_s:.9f} s",
                f"H1时差: {analysis.h1.delta_s:.9f} s",
                f"H1空间偏差: {analysis.h1.bias_m.tolist()} m",
                f"Bootstrap有效次数: {len(analysis.bootstrap.samples)}",
                f"原点是否位于95%经验置信域: {analysis.bootstrap.origin_in_region}",
                f"10 Hz点数: {len(analysis.trajectory_total)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    if make_figures:
        figure_destination = Path(figures_dir).resolve() if figures_dir else destination / "figures"
        paths.update(_write_figures(analysis, figure_destination))
    return paths


def _argument_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="问题三系统偏差诊断与异步KF-RTS融合")
    parser.add_argument("--source-dir", type=Path, default=root / "source")
    parser.add_argument("--output-dir", type=Path, default=root / "code" / "outputs" / "problem3")
    parser.add_argument("--figures-dir", type=Path, default=root / "figures" / "problem3")
    parser.add_argument("--overlap-ratio", type=float, default=0.8)
    parser.add_argument("--coarse-step", type=float, default=0.1)
    parser.add_argument("--bootstrap-coarse-step", type=float, default=0.5)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--fusion-bootstrap-samples", type=int)
    parser.add_argument("--oob-samples", type=int, default=200)
    parser.add_argument("--block-length1", type=int)
    parser.add_argument("--block-length2", type=int)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--q-min", type=float, default=1e-10)
    parser.add_argument("--q-max", type=float, default=1e2)
    parser.add_argument("--no-figures", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _argument_parser().parse_args(argv)
    try:
        from preprocess import build_default_config, load_all_datasets

        bundle = load_all_datasets(build_default_config(source_dir=args.source_dir))
        failed = [report for report in bundle.reports if report.status == "FAIL"]
        if failed:
            raise ValueError("公共数据质量检查失败")
        frame1 = bundle.trajectories[("附件3.xlsx", "方式1(4Hz)")]
        frame2 = bundle.trajectories[("附件3.xlsx", "方式2(5Hz)")]
        analysis = analyze_problem3(
            frame1["time_s"].to_numpy(dtype=np.float64),
            frame1[["x_m", "y_m"]].to_numpy(dtype=np.float64),
            frame2["time_s"].to_numpy(dtype=np.float64),
            frame2[["x_m", "y_m"]].to_numpy(dtype=np.float64),
            overlap_ratio=args.overlap_ratio,
            coarse_step_s=args.coarse_step,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_coarse_step_s=args.bootstrap_coarse_step,
            fusion_bootstrap_samples=args.fusion_bootstrap_samples,
            oob_samples=args.oob_samples,
            block_length1=args.block_length1,
            block_length2=args.block_length2,
            seed=args.seed,
            q_bounds=(args.q_min, args.q_max),
        )
        paths = write_problem3_outputs(
            analysis,
            args.output_dir,
            figures_dir=args.figures_dir,
            make_figures=not args.no_figures,
        )
    except (FileNotFoundError, OSError, KeyError) as error:
        print(f"输入或输出错误: {error}", file=sys.stderr)
        return 2
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        print(f"问题三求解失败: {error}", file=sys.stderr)
        return 1
    print(f"诊断结论: {analysis.selected_model}")
    print(f"H0时间偏差: {analysis.h0.delta_s:.6f} s")
    print(
        "H1时间/空间偏差: "
        f"{analysis.h1.delta_s:.6f} s, ({analysis.h1.bias_m[0]:.6f}, {analysis.h1.bias_m[1]:.6f}) m"
    )
    print(f"原点位于95%经验置信域: {analysis.bootstrap.origin_in_region}")
    print(f"输出目录: {paths['summary'].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
