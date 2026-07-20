"""问题二：鲁棒剖面时空辨识与异步 KF-RTS 轨迹融合。

符号约定为 ``delta = t2 - t1``，方式2校正到方式1时间轴时使用
``tau2 = t2 - delta``，空间校正使用 ``z2_corrected = z2 - bias``。
鲁棒平滑曲线只参与静态参数辨识；最终状态由校正后的原始观测经
不规则事件轴 Kalman 滤波和 RTS 平滑得到。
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
from scipy.interpolate import UnivariateSpline
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class EventNode:
    """统一事件轴上的一个时刻及其全部事件。"""

    time_s: float
    source1_indices: tuple[int, ...]
    source2_indices: tuple[int, ...]
    is_query10: bool


@dataclass(frozen=True)
class AlignmentResult:
    """时间偏差和二维空间偏差的鲁棒剖面估计。"""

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
class FusionResult:
    """异步 KF-RTS 的10 Hz结果和诊断。"""

    trajectory_10hz: pd.DataFrame
    innovations: pd.DataFrame
    process_intensity: float
    innovation_nll: float
    min_filtered_covariance_eigenvalue: float
    min_smoothed_covariance_eigenvalue: float


@dataclass(frozen=True)
class Problem2Analysis:
    """问题二全部数值结果。"""

    alignment: AlignmentResult
    fusion: FusionResult
    measurement_covariance1: np.ndarray
    measurement_covariance2: np.ndarray
    metrics: dict[str, Any]


class _TrajectorySpline:
    def __init__(self, splines: tuple[UnivariateSpline, UnivariateSpline]) -> None:
        self._splines = splines

    def __call__(self, time_s: np.ndarray | float) -> np.ndarray:
        values = np.asarray(time_s, dtype=np.float64)
        columns = [spline(values) for spline in self._splines]
        return np.stack(columns, axis=-1)


def _validate_inputs(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    times: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    for index, (time, position) in enumerate(((t1, p1), (t2, p2)), start=1):
        time_array = np.asarray(time, dtype=np.float64)
        position_array = np.asarray(position, dtype=np.float64)
        if time_array.ndim != 1 or len(time_array) < 4:
            raise ValueError(f"方式{index}时间必须是一维且至少有4个点")
        if position_array.shape != (len(time_array), 2):
            raise ValueError(f"方式{index}位置必须为({len(time_array)}, 2)")
        if not np.isfinite(time_array).all() or not np.isfinite(position_array).all():
            raise ValueError(f"方式{index}包含NaN或无穷值")
        if np.any(np.diff(time_array) <= 0.0):
            raise ValueError(f"方式{index}时间必须严格递增")
        times.append(time_array)
        positions.append(position_array)
    return times[0], positions[0], times[1], positions[1]


def compute_feasible_delta_interval(
    t1: np.ndarray,
    t2: np.ndarray,
    overlap_ratio: float = 0.8,
) -> tuple[float, float]:
    """解析计算满足最小覆盖比例的 ``delta=t2-t1`` 区间。"""

    time1 = np.asarray(t1, dtype=np.float64)
    time2 = np.asarray(t2, dtype=np.float64)
    if not 0.0 < overlap_ratio <= 1.0:
        raise ValueError("overlap_ratio必须位于(0, 1]内")
    duration1 = float(time1[-1] - time1[0])
    duration2 = float(time2[-1] - time2[0])
    required = overlap_ratio * min(duration1, duration2)
    lower = float(time2[0] - time1[-1] + required)
    upper = float(time2[-1] - time1[0] - required)
    if lower > upper:
        raise ValueError("给定覆盖比例下不存在可行时间偏差")
    return lower, upper


def _mad_scale(values: np.ndarray, minimum: float = 1e-6) -> np.ndarray:
    median = np.median(values, axis=0)
    scale = 1.4826 * np.median(np.abs(values - median), axis=0)
    return np.maximum(np.asarray(scale, dtype=np.float64), minimum)


def robust_smooth_trajectory(
    time_s: np.ndarray,
    position_m: np.ndarray,
    *,
    iterations: int = 5,
    huber_c: float = 1.5,
) -> tuple[_TrajectorySpline, np.ndarray, np.ndarray]:
    """用三次平滑样条和IRLS获得无相位延迟的连续识别曲线。"""

    time = np.asarray(time_s, dtype=np.float64)
    position = np.asarray(position_m, dtype=np.float64)
    second_difference = np.diff(position, n=2, axis=0)
    noise_scale = np.maximum(_mad_scale(second_difference) / np.sqrt(6.0), 1e-4)
    fitted: list[UnivariateSpline] = []
    final_weights = np.ones_like(position)
    for axis in range(2):
        weights = np.ones(len(time), dtype=np.float64)
        spline: UnivariateSpline | None = None
        for _ in range(iterations):
            normalized_weights = np.sqrt(weights) / noise_scale[axis]
            spline = UnivariateSpline(
                time,
                position[:, axis],
                w=normalized_weights,
                k=3,
                s=float(len(time)),
                ext=2,
            )
            residual = position[:, axis] - spline(time)
            residual_scale = max(float(_mad_scale(residual[:, None])[0]), noise_scale[axis])
            standardized = np.abs(residual) / residual_scale
            updated = np.minimum(1.0, huber_c / np.maximum(standardized, 1e-12))
            if np.max(np.abs(updated - weights)) < 1e-3:
                weights = updated
                break
            weights = updated
        if spline is None:
            raise RuntimeError("鲁棒样条拟合失败")
        fitted.append(spline)
        final_weights[:, axis] = weights
    return _TrajectorySpline((fitted[0], fitted[1])), noise_scale, final_weights


def _overlap_interval(t1: np.ndarray, t2: np.ndarray, delta_s: float) -> tuple[float, float, float]:
    start = max(float(t1[0]), float(t2[0] - delta_s))
    end = min(float(t1[-1]), float(t2[-1] - delta_s))
    length = max(0.0, end - start)
    denominator = min(float(t1[-1] - t1[0]), float(t2[-1] - t2[0]))
    return start, end, length / denominator


def _bidirectional_residuals(
    t1: np.ndarray,
    t2: np.ndarray,
    spline1: _TrajectorySpline,
    spline2: _TrajectorySpline,
    delta_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    start, end, _ = _overlap_interval(t1, t2, delta_s)
    mask1 = (t1 >= start) & (t1 <= end)
    corrected2 = t2 - delta_s
    mask2 = (corrected2 >= start) & (corrected2 <= end)
    times1 = t1[mask1]
    times2 = t2[mask2]
    residual12 = spline2(times1 + delta_s) - spline1(times1)
    residual21 = spline2(times2) - spline1(times2 - delta_s)
    return times1, residual12, times2 - delta_s, residual21


def _irls_bias_and_loss(
    residual12: np.ndarray,
    residual21: np.ndarray,
    scale_m: np.ndarray,
    huber_c: float,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    if len(residual12) == 0 or len(residual21) == 0:
        return np.zeros(2), float("inf"), np.empty(0), np.empty(0)
    residuals = np.vstack((residual12, residual21))
    direction_weight = np.concatenate(
        (
            np.full(len(residual12), 1.0 / (2.0 * len(residual12))),
            np.full(len(residual21), 1.0 / (2.0 * len(residual21))),
        )
    )
    bias = np.median(residuals, axis=0)
    huber_weight = np.ones(len(residuals))
    for _ in range(50):
        standardized = (residuals - bias) / scale_m
        distance = np.linalg.norm(standardized, axis=1)
        huber_weight = np.minimum(1.0, huber_c / np.maximum(distance, 1e-12))
        total_weight = direction_weight * huber_weight
        updated = np.average(residuals, axis=0, weights=total_weight)
        if np.linalg.norm(updated - bias) < 1e-6:
            bias = updated
            break
        bias = updated
    distance = np.linalg.norm((residuals - bias) / scale_m, axis=1)
    rho = np.where(
        distance <= huber_c,
        0.5 * distance**2,
        huber_c * distance - 0.5 * huber_c**2,
    )
    loss = float(np.sum(direction_weight * rho))
    return bias, loss, huber_weight[: len(residual12)], huber_weight[len(residual12) :]


def _scan_grid(lower: float, upper: float, step: float) -> np.ndarray:
    if step <= 0.0:
        raise ValueError("coarse_step_s必须大于0")
    count = int(np.floor((upper - lower) / step))
    grid = lower + step * np.arange(count + 1, dtype=np.float64)
    if grid[-1] < upper - 1e-12:
        grid = np.append(grid, upper)
    return grid


def estimate_spatiotemporal_offset(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
    *,
    overlap_ratio: float = 0.8,
    coarse_step_s: float = 0.1,
    delta_bounds_s: tuple[float, float] | None = None,
    huber_c: float = 2.45,
    top_k: int = 5,
) -> AlignmentResult:
    """执行固定尺度的二维Huber剖面辨识和多候选Brent精化。"""

    time1, position1, time2, position2 = _validate_inputs(t1, p1, t2, p2)
    feasible = compute_feasible_delta_interval(time1, time2, overlap_ratio)
    if delta_bounds_s is not None:
        feasible = (max(feasible[0], delta_bounds_s[0]), min(feasible[1], delta_bounds_s[1]))
        if feasible[0] >= feasible[1]:
            raise ValueError("指定的时间偏差范围与覆盖率可行域没有交集")

    spline1, _, _ = robust_smooth_trajectory(time1, position1)
    spline2, _, _ = robust_smooth_trajectory(time2, position2)
    grid = _scan_grid(feasible[0], feasible[1], coarse_step_s)

    pilot_losses: list[float] = []
    for delta in grid:
        _, d12, _, d21 = _bidirectional_residuals(time1, time2, spline1, spline2, delta)
        center = np.median(np.vstack((d12, d21)), axis=0)
        pilot_losses.append(
            0.5 * float(np.mean(np.sum((d12 - center) ** 2, axis=1)))
            + 0.5 * float(np.mean(np.sum((d21 - center) ** 2, axis=1)))
        )
    pilot_delta = float(grid[int(np.argmin(pilot_losses))])
    _, pilot12, _, pilot21 = _bidirectional_residuals(
        time1, time2, spline1, spline2, pilot_delta
    )
    robust_scale = _mad_scale(np.vstack((pilot12, pilot21)), minimum=1e-4)

    def profile(delta_s: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        _, _, ratio = _overlap_interval(time1, time2, delta_s)
        if ratio < overlap_ratio - 1e-10:
            return np.zeros(2), float("inf"), np.empty(0), np.empty(0)
        _, d12, _, d21 = _bidirectional_residuals(time1, time2, spline1, spline2, delta_s)
        return _irls_bias_and_loss(d12, d21, robust_scale, huber_c)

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
        left = float(grid[max(0, index - 1)])
        right = float(grid[min(len(grid) - 1, index + 1)])
        if right - left <= 1e-12:
            refined_delta = float(grid[index])
            success = True
            message = "边界候选"
        else:
            result = minimize_scalar(
                lambda value: profile(float(value))[1],
                bounds=(left, right),
                method="bounded",
                options={"xatol": 1e-8},
            )
            refined_delta = float(result.x)
            success = bool(result.success)
            message = str(result.message)
        bias, loss, _, _ = profile(refined_delta)
        candidate_rows.append(
            {
                "delta_s": refined_delta,
                "profile_loss": loss,
                "bias_x_m": float(bias[0]),
                "bias_y_m": float(bias[1]),
                "success": success,
                "message": message,
            }
        )
    candidates = pd.DataFrame(candidate_rows).sort_values("profile_loss").reset_index(drop=True)
    best = candidates.iloc[0]
    delta_hat = float(best["delta_s"])
    bias_hat, best_loss, weight12, weight21 = profile(delta_hat)
    times12, d12, times21, d21 = _bidirectional_residuals(
        time1, time2, spline1, spline2, delta_hat
    )
    residuals = pd.concat(
        (
            pd.DataFrame(
                {
                    "reference_time_s": times12,
                    "direction": "1_to_2",
                    "residual_x_m": d12[:, 0] - bias_hat[0],
                    "residual_y_m": d12[:, 1] - bias_hat[1],
                    "huber_weight": weight12,
                }
            ),
            pd.DataFrame(
                {
                    "reference_time_s": times21,
                    "direction": "2_to_1",
                    "residual_x_m": d21[:, 0] - bias_hat[0],
                    "residual_y_m": d21[:, 1] - bias_hat[1],
                    "huber_weight": weight21,
                }
            ),
        ),
        ignore_index=True,
    )
    _, _, final_overlap = _overlap_interval(time1, time2, delta_hat)
    return AlignmentResult(
        delta_s=delta_hat,
        bias_m=bias_hat,
        profile_loss=best_loss,
        overlap_ratio=final_overlap,
        feasible_interval_s=feasible,
        robust_scale_m=robust_scale,
        scan=scan,
        candidates=candidates,
        residuals=residuals,
    )


def build_event_timeline(
    t1: np.ndarray,
    corrected_t2: np.ndarray,
    query10: np.ndarray,
    *,
    tolerance_s: float = 1e-8,
) -> list[EventNode]:
    """合并异步观测和查询点，同时保留近同时刻的全部来源。"""

    raw: list[tuple[float, int, int]] = []
    raw.extend((float(time), 1, index) for index, time in enumerate(t1))
    raw.extend((float(time), 2, index) for index, time in enumerate(corrected_t2))
    raw.extend((float(time), 10, index) for index, time in enumerate(query10))
    raw.sort(key=lambda item: item[0])
    groups: list[list[tuple[float, int, int]]] = []
    for item in raw:
        if not groups or item[0] - groups[-1][0][0] > tolerance_s:
            groups.append([item])
        else:
            groups[-1].append(item)
    timeline: list[EventNode] = []
    for group in groups:
        query_times = [item[0] for item in group if item[1] == 10]
        canonical_time = query_times[0] if query_times else group[0][0]
        timeline.append(
            EventNode(
                time_s=float(canonical_time),
                source1_indices=tuple(item[2] for item in group if item[1] == 1),
                source2_indices=tuple(item[2] for item in group if item[1] == 2),
                is_query10=bool(query_times),
            )
        )
    return timeline


def white_jerk_matrices(step_s: float, process_intensity: float) -> tuple[np.ndarray, np.ndarray]:
    """返回状态顺序[x,y,vx,vy,ax,ay]下的F(h)和Q(h)。"""

    if step_s < 0.0 or process_intensity <= 0.0:
        raise ValueError("时间步长必须非负且过程噪声强度必须为正")
    identity2 = np.eye(2)
    transition = np.block(
        [
            [identity2, step_s * identity2, 0.5 * step_s**2 * identity2],
            [np.zeros((2, 2)), identity2, step_s * identity2],
            [np.zeros((2, 2)), np.zeros((2, 2)), identity2],
        ]
    )
    scalar = np.array(
        [
            [step_s**5 / 20.0, step_s**4 / 8.0, step_s**3 / 6.0],
            [step_s**4 / 8.0, step_s**3 / 3.0, step_s**2 / 2.0],
            [step_s**3 / 6.0, step_s**2 / 2.0, step_s],
        ]
    )
    covariance = process_intensity * np.kron(scalar, identity2)
    return transition, covariance


def estimate_measurement_covariance(position_m: np.ndarray) -> np.ndarray:
    """由二阶差分MAD初始化二维对角观测协方差。"""

    position = np.asarray(position_m, dtype=np.float64)
    second_difference = np.diff(position, n=2, axis=0)
    sigma = np.maximum(_mad_scale(second_difference) / np.sqrt(6.0), 1e-4)
    return np.diag(sigma**2)


def _initial_state_and_covariance(
    timeline: list[EventNode],
    p1: np.ndarray,
    p2: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    samples: list[tuple[float, np.ndarray]] = []
    for event in timeline:
        samples.extend((event.time_s, p1[index]) for index in event.source1_indices)
        samples.extend((event.time_s, p2[index]) for index in event.source2_indices)
        if len(samples) >= 12:
            break
    if len(samples) < 3:
        raise ValueError("初始化运动状态所需的早期观测不足")
    start = timeline[0].time_s
    local_time = np.array([sample[0] - start for sample in samples])
    values = np.vstack([sample[1] for sample in samples])
    state = np.zeros(6)
    for axis in range(2):
        degree = min(2, len(np.unique(local_time)) - 1)
        coefficients = np.polyfit(local_time, values[:, axis], degree)
        polynomial = np.poly1d(coefficients)
        state[axis] = float(polynomial(0.0))
        state[axis + 2] = float(np.polyder(polynomial, 1)(0.0)) if degree >= 1 else 0.0
        state[axis + 4] = float(np.polyder(polynomial, 2)(0.0)) if degree >= 2 else 0.0
    position_variance = max(float(np.max(np.diag(r1))), float(np.max(np.diag(r2))), 1e-4)
    covariance = np.diag(
        [position_variance, position_variance, 10.0, 10.0, 100.0, 100.0]
    )
    return state, covariance


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)


def fuse_asynchronous_trajectory(
    t1: np.ndarray,
    p1: np.ndarray,
    corrected_t2: np.ndarray,
    corrected_p2: np.ndarray,
    *,
    measurement_covariance1: np.ndarray,
    measurement_covariance2: np.ndarray,
    process_intensity: float,
    event_tolerance_s: float = 1e-8,
) -> FusionResult:
    """在观测并集内执行异步KF和RTS，并直接抽取10 Hz状态。"""

    time1, position1, time2, position2 = _validate_inputs(t1, p1, corrected_t2, corrected_p2)
    covariance1 = np.asarray(measurement_covariance1, dtype=np.float64)
    covariance2 = np.asarray(measurement_covariance2, dtype=np.float64)
    for name, covariance in (("R1", covariance1), ("R2", covariance2)):
        if covariance.shape != (2, 2) or np.linalg.eigvalsh(covariance).min() <= 0.0:
            raise ValueError(f"{name}必须是二维正定矩阵")
    if process_intensity <= 0.0:
        raise ValueError("process_intensity必须大于0")

    start = min(float(time1[0]), float(time2[0]))
    end = max(float(time1[-1]), float(time2[-1]))
    query_count = int(np.floor((end - start) * 10.0 + 1e-9))
    query10 = start + np.arange(query_count + 1, dtype=np.float64) / 10.0
    timeline = build_event_timeline(
        time1, time2, query10, tolerance_s=event_tolerance_s
    )
    state, covariance = _initial_state_and_covariance(
        timeline, position1, position2, covariance1, covariance2
    )
    observation_base = np.block([np.eye(2), np.zeros((2, 4))])

    filtered_states: list[np.ndarray] = []
    filtered_covariances: list[np.ndarray] = []
    predicted_states: list[np.ndarray] = []
    predicted_covariances: list[np.ndarray] = []
    transitions: list[np.ndarray] = []
    innovation_rows: list[dict[str, Any]] = []
    innovation_nll = 0.0
    min_filtered_eigenvalue = float("inf")

    previous_time = timeline[0].time_s
    for event_index, event in enumerate(timeline):
        step = 0.0 if event_index == 0 else event.time_s - previous_time
        if step < -event_tolerance_s:
            raise RuntimeError("事件时间轴不是严格递增的")
        transition, process_covariance = white_jerk_matrices(max(step, 0.0), process_intensity)
        predicted_state = transition @ state
        predicted_covariance = _symmetrize(
            transition @ covariance @ transition.T + process_covariance
        )

        observations: list[np.ndarray] = []
        observation_covariances: list[np.ndarray] = []
        source_labels: list[str] = []
        for index in event.source1_indices:
            observations.append(position1[index])
            observation_covariances.append(covariance1)
            source_labels.append("source_1")
        for index in event.source2_indices:
            observations.append(position2[index])
            observation_covariances.append(covariance2)
            source_labels.append("source_2")

        if observations:
            observation = np.concatenate(observations)
            observation_matrix = np.vstack([observation_base] * len(observations))
            observation_covariance = np.zeros((2 * len(observations), 2 * len(observations)))
            for block, block_covariance in enumerate(observation_covariances):
                slc = slice(2 * block, 2 * block + 2)
                observation_covariance[slc, slc] = block_covariance
            innovation = observation - observation_matrix @ predicted_state
            innovation_covariance = _symmetrize(
                observation_matrix @ predicted_covariance @ observation_matrix.T
                + observation_covariance
            )
            gain = np.linalg.solve(
                innovation_covariance,
                observation_matrix @ predicted_covariance,
            ).T
            state = predicted_state + gain @ innovation
            identity_minus = np.eye(6) - gain @ observation_matrix
            covariance = _symmetrize(
                identity_minus @ predicted_covariance @ identity_minus.T
                + gain @ observation_covariance @ gain.T
            )
            sign, logdet = np.linalg.slogdet(innovation_covariance)
            if sign <= 0:
                raise RuntimeError("创新协方差不是正定矩阵")
            mahalanobis2 = float(
                innovation @ np.linalg.solve(innovation_covariance, innovation)
            )
            innovation_nll += logdet + mahalanobis2
            innovation_rows.append(
                {
                    "time_s": event.time_s,
                    "sources": "+".join(source_labels),
                    "dimension": len(innovation),
                    "mahalanobis2": mahalanobis2,
                    "logdet_s": float(logdet),
                    "innovation_x_first_m": float(innovation[0]),
                    "innovation_y_first_m": float(innovation[1]),
                }
            )
        else:
            state, covariance = predicted_state, predicted_covariance

        predicted_states.append(predicted_state.copy())
        predicted_covariances.append(predicted_covariance.copy())
        filtered_states.append(state.copy())
        filtered_covariances.append(covariance.copy())
        transitions.append(transition.copy())
        min_filtered_eigenvalue = min(
            min_filtered_eigenvalue, float(np.linalg.eigvalsh(covariance).min())
        )
        previous_time = event.time_s

    smoothed_states = np.asarray(filtered_states).copy()
    smoothed_covariances = np.asarray(filtered_covariances).copy()
    for index in range(len(timeline) - 2, -1, -1):
        smoother_gain = np.linalg.solve(
            predicted_covariances[index + 1],
            transitions[index + 1] @ filtered_covariances[index],
        ).T
        smoothed_states[index] = filtered_states[index] + smoother_gain @ (
            smoothed_states[index + 1] - predicted_states[index + 1]
        )
        smoothed_covariances[index] = _symmetrize(
            filtered_covariances[index]
            + smoother_gain
            @ (smoothed_covariances[index + 1] - predicted_covariances[index + 1])
            @ smoother_gain.T
        )

    query_rows: list[dict[str, Any]] = []
    min_smoothed_eigenvalue = float("inf")
    for index, event in enumerate(timeline):
        eigenvalue = float(np.linalg.eigvalsh(smoothed_covariances[index]).min())
        min_smoothed_eigenvalue = min(min_smoothed_eigenvalue, eigenvalue)
        if not event.is_query10:
            continue
        in_source1 = time1[0] - event_tolerance_s <= event.time_s <= time1[-1] + event_tolerance_s
        in_source2 = time2[0] - event_tolerance_s <= event.time_s <= time2[-1] + event_tolerance_s
        if in_source1 and in_source2:
            zone = "dual_source_fusion"
        elif in_source1:
            zone = "source_1_only"
        elif in_source2:
            zone = "source_2_only"
        else:
            zone = "prediction_gap"
        current_state = smoothed_states[index]
        current_covariance = smoothed_covariances[index]
        query_rows.append(
            {
                "time_s": event.time_s,
                "x_m": current_state[0],
                "y_m": current_state[1],
                "vx_mps": current_state[2],
                "vy_mps": current_state[3],
                "ax_mps2": current_state[4],
                "ay_mps2": current_state[5],
                "position_cov_xx_m2": current_covariance[0, 0],
                "position_cov_xy_m2": current_covariance[0, 1],
                "position_cov_yy_m2": current_covariance[1, 1],
                "position_std_x_m": np.sqrt(max(current_covariance[0, 0], 0.0)),
                "position_std_y_m": np.sqrt(max(current_covariance[1, 1], 0.0)),
                "source_zone": zone,
            }
        )
    trajectory = pd.DataFrame(query_rows)
    return FusionResult(
        trajectory_10hz=trajectory,
        innovations=pd.DataFrame(innovation_rows),
        process_intensity=float(process_intensity),
        innovation_nll=float(innovation_nll),
        min_filtered_covariance_eigenvalue=min_filtered_eigenvalue,
        min_smoothed_covariance_eigenvalue=min_smoothed_eigenvalue,
    )


def calibrate_process_intensity(
    t1: np.ndarray,
    p1: np.ndarray,
    corrected_t2: np.ndarray,
    corrected_p2: np.ndarray,
    covariance1: np.ndarray,
    covariance2: np.ndarray,
    *,
    q_bounds: tuple[float, float] = (1e-10, 1e2),
) -> float:
    """在固定R结构下用创新负对数似然有界标定白jerk强度。"""

    if q_bounds[0] <= 0.0 or q_bounds[0] >= q_bounds[1]:
        raise ValueError("q_bounds必须是严格递增的正区间")

    def objective(log_q: float) -> float:
        result = fuse_asynchronous_trajectory(
            t1,
            p1,
            corrected_t2,
            corrected_p2,
            measurement_covariance1=covariance1,
            measurement_covariance2=covariance2,
            process_intensity=float(np.exp(log_q)),
        )
        return result.innovation_nll

    optimum = minimize_scalar(
        objective,
        bounds=(float(np.log(q_bounds[0])), float(np.log(q_bounds[1]))),
        method="bounded",
        options={"xatol": 2e-2, "maxiter": 30},
    )
    if not optimum.success:
        raise RuntimeError(f"过程噪声强度标定失败: {optimum.message}")
    return float(np.exp(optimum.x))


def analyze_problem2(
    t1: np.ndarray,
    p1: np.ndarray,
    t2: np.ndarray,
    p2: np.ndarray,
    *,
    overlap_ratio: float = 0.8,
    coarse_step_s: float = 0.1,
    huber_c: float = 2.45,
    top_k: int = 5,
    q_bounds: tuple[float, float] = (1e-10, 1e2),
) -> Problem2Analysis:
    """运行问题二的静态参数辨识、参数标定和异步状态融合。"""

    alignment = estimate_spatiotemporal_offset(
        t1,
        p1,
        t2,
        p2,
        overlap_ratio=overlap_ratio,
        coarse_step_s=coarse_step_s,
        huber_c=huber_c,
        top_k=top_k,
    )
    corrected_t2 = np.asarray(t2, dtype=np.float64) - alignment.delta_s
    corrected_p2 = np.asarray(p2, dtype=np.float64) - alignment.bias_m
    covariance1 = estimate_measurement_covariance(p1)
    covariance2 = estimate_measurement_covariance(corrected_p2)
    process_intensity = calibrate_process_intensity(
        np.asarray(t1),
        np.asarray(p1),
        corrected_t2,
        corrected_p2,
        covariance1,
        covariance2,
        q_bounds=q_bounds,
    )
    fusion = fuse_asynchronous_trajectory(
        np.asarray(t1),
        np.asarray(p1),
        corrected_t2,
        corrected_p2,
        measurement_covariance1=covariance1,
        measurement_covariance2=covariance2,
        process_intensity=process_intensity,
    )
    residual = alignment.residuals[["residual_x_m", "residual_y_m"]].to_numpy()
    metrics = {
        "delta_2_minus_1_s": alignment.delta_s,
        "delta_1_minus_2_s": -alignment.delta_s,
        "bias_2_minus_1_x_m": float(alignment.bias_m[0]),
        "bias_2_minus_1_y_m": float(alignment.bias_m[1]),
        "bias_norm_m": float(np.linalg.norm(alignment.bias_m)),
        "profile_loss": alignment.profile_loss,
        "overlap_ratio": alignment.overlap_ratio,
        "alignment_rmse_m": float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
        "downweighted_fraction": float(np.mean(alignment.residuals["huber_weight"] < 0.999)),
        "process_intensity_q": process_intensity,
        "trajectory_rows": len(fusion.trajectory_10hz),
        "source_zone_counts": fusion.trajectory_10hz["source_zone"].value_counts().to_dict(),
        "min_filtered_covariance_eigenvalue": fusion.min_filtered_covariance_eigenvalue,
        "min_smoothed_covariance_eigenvalue": fusion.min_smoothed_covariance_eigenvalue,
    }
    return Problem2Analysis(
        alignment=alignment,
        fusion=fusion,
        measurement_covariance1=covariance1,
        measurement_covariance2=covariance2,
        metrics=metrics,
    )


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"无法序列化类型: {type(value)!r}")


def _write_figures(analysis: Problem2Analysis, figures_dir: Path) -> dict[str, Path]:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from output_localization import configure_chinese_matplotlib, translate_label

    configure_chinese_matplotlib()

    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    figure, axis = plt.subplots(figsize=(7.0, 4.0))
    axis.plot(
        analysis.alignment.scan["delta_s"],
        analysis.alignment.scan["profile_loss"],
        color="#1665ad",
        linewidth=1.1,
    )
    axis.axvline(analysis.alignment.delta_s, color="#c23b22", linestyle="--", linewidth=1.0)
    axis.set_xlabel(translate_label("Time offset δ / s"))
    axis.set_ylabel(translate_label("Robust profile loss"))
    axis.grid(alpha=0.25)
    figure.tight_layout()
    paths["profile_figure"] = figures_dir / "problem2_profile_objective.pdf"
    figure.savefig(paths["profile_figure"], bbox_inches="tight")
    plt.close(figure)

    trajectory = analysis.fusion.trajectory_10hz
    figure, axis = plt.subplots(figsize=(7.0, 5.0))
    axis.plot(trajectory["x_m"], trajectory["y_m"], color="#c23b22", linewidth=1.2)
    axis.set_xlabel(translate_label("X / m"))
    axis.set_ylabel(translate_label("Y / m"))
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    paths["trajectory_figure"] = figures_dir / "problem2_10hz_trajectory.pdf"
    figure.savefig(paths["trajectory_figure"], bbox_inches="tight")
    plt.close(figure)
    return paths


def write_problem2_outputs(
    analysis: Problem2Analysis,
    output_dir: str | Path,
    *,
    figures_dir: str | Path | None = None,
    make_figures: bool = True,
) -> dict[str, Path]:
    """写出可追溯的数值结果、Excel轨迹、日志和论文用PDF图。"""

    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    paths = {
        "trajectory_csv": destination / "trajectory_10hz.csv",
        "trajectory_xlsx": destination / "trajectory_10hz.xlsx",
        "profile_scan": destination / "profile_scan.csv",
        "profile_candidates": destination / "profile_candidates.csv",
        "alignment_residuals": destination / "alignment_residuals.csv",
        "innovations": destination / "innovations.csv",
        "summary": destination / "problem2_summary.json",
        "run_log": destination / "problem2.log",
    }
    from output_localization import localize_table

    trajectory_cn = localize_table(analysis.fusion.trajectory_10hz)
    trajectory_cn.to_csv(paths["trajectory_csv"], index=False, encoding="utf-8-sig")
    trajectory_cn.to_excel(paths["trajectory_xlsx"], index=False)
    localize_table(analysis.alignment.scan).to_csv(paths["profile_scan"], index=False, encoding="utf-8-sig")
    localize_table(analysis.alignment.candidates).to_csv(paths["profile_candidates"], index=False, encoding="utf-8-sig")
    localize_table(analysis.alignment.residuals).to_csv(paths["alignment_residuals"], index=False, encoding="utf-8-sig")
    localize_table(analysis.fusion.innovations).to_csv(paths["innovations"], index=False, encoding="utf-8-sig")
    summary = {
        "sign_convention": "delta=t2-t1; tau2=t2-delta; corrected_position2=z2-bias",
        "metrics": analysis.metrics,
        "feasible_interval_s": analysis.alignment.feasible_interval_s,
        "robust_scale_m": analysis.alignment.robust_scale_m,
        "measurement_covariance1": analysis.measurement_covariance1,
        "measurement_covariance2": analysis.measurement_covariance2,
        "posterior_covariance_scope": "conditional_on_estimated_delta_bias_q_R1_R2",
    }
    paths["summary"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_value) + "\n",
        encoding="utf-8",
    )
    log_lines = [
        f"运行时间: {datetime.now().isoformat(timespec='seconds')}",
        f"Python: {platform.python_version()}",
        f"平台: {platform.platform()}",
        f"时间偏差(delta=t2-t1): {analysis.alignment.delta_s:.9f} s",
        f"空间偏差: {analysis.alignment.bias_m.tolist()} m",
        f"覆盖比例: {analysis.alignment.overlap_ratio:.9f}",
        f"过程噪声强度q: {analysis.fusion.process_intensity:.9g}",
        f"10 Hz轨迹点数: {len(analysis.fusion.trajectory_10hz)}",
        f"来源分区: {analysis.metrics['source_zone_counts']}",
    ]
    paths["run_log"].write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    if make_figures:
        figure_destination = (
            Path(figures_dir).resolve() if figures_dir is not None else destination / "figures"
        )
        paths.update(_write_figures(analysis, figure_destination))
    return paths


def _argument_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="求解问题二的时空偏差并生成10 Hz KF-RTS融合轨迹")
    parser.add_argument("--source-dir", type=Path, default=project_root / "source")
    parser.add_argument(
        "--output-dir", type=Path, default=project_root / "code" / "outputs" / "problem2"
    )
    parser.add_argument(
        "--figures-dir", type=Path, default=project_root / "figures" / "problem2"
    )
    parser.add_argument("--overlap-ratio", type=float, default=0.8)
    parser.add_argument("--coarse-step", type=float, default=0.1)
    parser.add_argument("--huber-c", type=float, default=2.45)
    parser.add_argument("--top-k", type=int, default=5)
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
            raise ValueError(
                "公共数据质量检查失败: "
                + ", ".join(f"{item.source}/{item.sheet}" for item in failed)
            )
        frame1 = bundle.trajectories[("附件2.xlsx", "方式1(4Hz)")]
        frame2 = bundle.trajectories[("附件2.xlsx", "方式2(5Hz)")]
        analysis = analyze_problem2(
            frame1["time_s"].to_numpy(dtype=np.float64),
            frame1[["x_m", "y_m"]].to_numpy(dtype=np.float64),
            frame2["time_s"].to_numpy(dtype=np.float64),
            frame2[["x_m", "y_m"]].to_numpy(dtype=np.float64),
            overlap_ratio=args.overlap_ratio,
            coarse_step_s=args.coarse_step,
            huber_c=args.huber_c,
            top_k=args.top_k,
            q_bounds=(args.q_min, args.q_max),
        )
        paths = write_problem2_outputs(
            analysis,
            args.output_dir,
            figures_dir=args.figures_dir,
            make_figures=not args.no_figures,
        )
    except (FileNotFoundError, OSError, KeyError) as error:
        print(f"输入或输出错误: {error}", file=sys.stderr)
        return 2
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        print(f"问题二求解失败: {error}", file=sys.stderr)
        return 1

    print(f"方式2相对方式1时间偏差: {analysis.alignment.delta_s:.6f} s")
    print(
        "方式2相对方式1空间偏差: "
        f"({analysis.alignment.bias_m[0]:.6f}, {analysis.alignment.bias_m[1]:.6f}) m"
    )
    print(f"过程噪声强度q: {analysis.fusion.process_intensity:.6g}")
    print(f"10 Hz轨迹点数: {len(analysis.fusion.trajectory_10hz)}")
    print("输出文件:")
    for name, path in paths.items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
