from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from problem2 import (  # noqa: E402
    build_event_timeline,
    calibrate_process_intensity,
    estimate_spatiotemporal_offset,
    fuse_asynchronous_trajectory,
    Problem2Analysis,
    write_problem2_outputs,
    white_jerk_matrices,
)


def _trajectory(time: np.ndarray) -> np.ndarray:
    return np.column_stack(
        (
            0.08 * time**2 + 2.0 * np.sin(time / 3.0),
            0.04 * time**2 + 1.5 * np.cos(time / 4.0),
        )
    )


class Problem2ModelTests(unittest.TestCase):
    def test_pdf_figures_can_be_written_without_a_gui_backend(self) -> None:
        t1 = np.arange(0.0, 4.0 + 1e-12, 0.25)
        t2 = np.arange(0.0, 4.0 + 1e-12, 0.20)
        p1 = _trajectory(t1)
        p2 = _trajectory(t2)
        alignment = estimate_spatiotemporal_offset(
            t1,
            p1,
            t2,
            p2,
            delta_bounds_s=(-0.5, 0.5),
        )
        fusion = fuse_asynchronous_trajectory(
            t1,
            p1,
            t2,
            p2,
            measurement_covariance1=np.diag([0.01, 0.01]),
            measurement_covariance2=np.diag([0.01, 0.01]),
            process_intensity=0.1,
        )
        analysis = Problem2Analysis(
            alignment=alignment,
            fusion=fusion,
            measurement_covariance1=np.diag([0.01, 0.01]),
            measurement_covariance2=np.diag([0.01, 0.01]),
            metrics={"source_zone_counts": {"dual_source_fusion": len(fusion.trajectory_10hz)}},
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = write_problem2_outputs(
                analysis,
                root / "outputs",
                figures_dir=root / "figures",
            )
            self.assertTrue(paths["profile_figure"].is_file())
            self.assertTrue(paths["trajectory_figure"].is_file())

    def test_default_q_calibration_does_not_truncate_low_motion_solution(self) -> None:
        t1 = np.arange(0.0, 3.0 + 1e-12, 0.25)
        t2 = np.arange(0.0, 3.0 + 1e-12, 0.20)
        p1 = _trajectory(t1)
        p2 = _trajectory(t2)

        q_hat = calibrate_process_intensity(
            t1,
            p1,
            t2,
            p2,
            np.diag([0.01, 0.01]),
            np.diag([0.01, 0.01]),
        )

        self.assertLess(q_hat, 1e-5)
        self.assertGreater(q_hat, 1e-10)

    def test_robust_profile_recovers_known_time_and_space_offsets(self) -> None:
        rng = np.random.default_rng(20260720)
        delta_true = 2.4
        bias_true = np.array([1.25, -0.75])
        t1 = np.arange(0.0, 30.0 + 1e-12, 0.25)
        physical_t2 = np.arange(1.0, 31.0 + 1e-12, 0.20)
        t2 = physical_t2 + delta_true
        p1 = _trajectory(t1) + rng.normal(0.0, 0.03, (len(t1), 2))
        p2 = _trajectory(physical_t2) + bias_true + rng.normal(0.0, 0.04, (len(t2), 2))
        p2[len(p2) // 3] += np.array([2.5, -2.0])

        result = estimate_spatiotemporal_offset(
            t1,
            p1,
            t2,
            p2,
            overlap_ratio=0.8,
            coarse_step_s=0.1,
            delta_bounds_s=(1.0, 4.0),
        )

        self.assertLess(abs(result.delta_s - delta_true), 0.12)
        self.assertLess(np.linalg.norm(result.bias_m - bias_true), 0.15)
        self.assertGreaterEqual(result.overlap_ratio, 0.8)
        self.assertTrue(np.isfinite(result.profile_loss))
        self.assertGreaterEqual(len(result.scan), 20)

    def test_white_jerk_matrices_are_symmetric_and_positive_semidefinite(self) -> None:
        transition, process_covariance = white_jerk_matrices(0.137, 0.8)

        self.assertEqual(transition.shape, (6, 6))
        self.assertEqual(process_covariance.shape, (6, 6))
        self.assertTrue(np.allclose(process_covariance, process_covariance.T, atol=1e-13))
        self.assertGreater(np.linalg.eigvalsh(process_covariance).min(), -1e-12)
        self.assertTrue(np.allclose(transition[:2, 2:4], 0.137 * np.eye(2)))

    def test_event_timeline_keeps_simultaneous_sources_and_query_nodes(self) -> None:
        timeline = build_event_timeline(
            np.array([0.0, 0.2]),
            np.array([0.0, 0.25]),
            np.array([0.0, 0.1, 0.2]),
            tolerance_s=1e-9,
        )

        first = timeline[0]
        self.assertEqual(first.source1_indices, (0,))
        self.assertEqual(first.source2_indices, (0,))
        self.assertTrue(first.is_query10)
        self.assertTrue(np.all(np.diff([event.time_s for event in timeline]) > 0.0))

    def test_asynchronous_rts_outputs_exact_10hz_states_and_psd_covariances(self) -> None:
        t1 = np.arange(0.0, 4.0 + 1e-12, 0.25)
        t2 = np.arange(0.0, 4.0 + 1e-12, 0.20)
        p1 = _trajectory(t1)
        p2 = _trajectory(t2)

        result = fuse_asynchronous_trajectory(
            t1,
            p1,
            t2,
            p2,
            measurement_covariance1=np.diag([0.01, 0.01]),
            measurement_covariance2=np.diag([0.01, 0.01]),
            process_intensity=0.1,
        )

        self.assertEqual(len(result.trajectory_10hz), 41)
        self.assertTrue(
            np.allclose(np.diff(result.trajectory_10hz["time_s"]), 0.1, atol=1e-12)
        )
        state_columns = ["x_m", "y_m", "vx_mps", "vy_mps", "ax_mps2", "ay_mps2"]
        self.assertTrue(
            np.isfinite(result.trajectory_10hz[state_columns].to_numpy()).all()
        )
        self.assertGreater(result.min_smoothed_covariance_eigenvalue, -1e-9)
        self.assertEqual(set(result.trajectory_10hz["source_zone"]), {"dual_source_fusion"})


if __name__ == "__main__":
    unittest.main()
