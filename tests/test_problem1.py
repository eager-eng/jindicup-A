from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = PROJECT_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from problem1 import (  # noqa: E402
    analyze_problem1,
    compute_feasible_delta_interval,
    estimate_time_offset,
    reconstruct_10hz_trajectory,
    write_problem1_outputs,
)


def _linear_position(physical_time: np.ndarray) -> np.ndarray:
    return np.column_stack((0.5 * physical_time + 2.0, -0.2 * physical_time + 1.0))


class Problem1ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.true_delta = 3.2
        self.t1 = np.arange(0.0, 10.0 + 1e-12, 0.25)
        self.physical_t2 = np.arange(1.0, 11.0 + 1e-12, 0.20)
        self.t2 = self.physical_t2 + self.true_delta
        self.p1 = _linear_position(self.t1)
        self.p2 = _linear_position(self.physical_t2)

    def test_feasible_interval_is_derived_from_overlap_constraint(self) -> None:
        lower, upper = compute_feasible_delta_interval(self.t1, self.t2, overlap_ratio=0.8)

        self.assertAlmostEqual(lower, 2.2, places=12)
        self.assertAlmostEqual(upper, 6.2, places=12)
        self.assertLess(lower, self.true_delta)
        self.assertGreater(upper, self.true_delta)

    def test_estimator_recovers_fixed_time_offset(self) -> None:
        result = estimate_time_offset(
            self.t1,
            self.p1,
            self.t2,
            self.p2,
            overlap_ratio=0.8,
            coarse_step_s=0.1,
            top_k=3,
            interpolation="pchip",
        )

        self.assertAlmostEqual(result.delta_s, self.true_delta, places=6)
        self.assertTrue(result.success)
        self.assertGreaterEqual(result.overlap_ratio, 0.8)
        self.assertGreaterEqual(len(result.candidates), 1)

    def test_reconstruction_uses_union_and_labels_source_zones(self) -> None:
        trajectory = reconstruct_10hz_trajectory(
            self.t1,
            self.p1,
            self.t2,
            self.p2,
            delta_s=self.true_delta,
        )

        self.assertEqual(trajectory.columns.tolist(), [
            "time_s",
            "x_m",
            "y_m",
            "source_zone",
            "is_original_observation",
        ])
        self.assertEqual(len(trajectory), 111)
        self.assertAlmostEqual(float(trajectory["time_s"].iloc[0]), 0.0)
        self.assertAlmostEqual(float(trajectory["time_s"].iloc[-1]), 11.0)
        np.testing.assert_allclose(np.diff(trajectory["time_s"]), 0.1, atol=1e-12, rtol=0.0)
        self.assertEqual(
            trajectory["source_zone"].value_counts().to_dict(),
            {"双源融合": 91, "方式1单源": 10, "方式2单源": 10},
        )

    def test_conflicting_near_duplicate_nodes_are_rejected(self) -> None:
        bad_p2 = self.p2.copy()
        coincident_index = int(np.where(np.isclose(self.physical_t2, 2.0))[0][0])
        bad_p2[coincident_index, 0] += 0.01

        with self.assertRaisesRegex(ValueError, "坐标冲突"):
            reconstruct_10hz_trajectory(
                self.t1,
                self.p1,
                self.t2,
                bad_p2,
                delta_s=self.true_delta,
                position_atol_m=1e-6,
            )

    def test_grid_endpoint_within_time_tolerance_is_not_treated_as_extrapolation(self) -> None:
        delta = 2.0
        local_t1 = np.array([0.0, 0.4, 0.8])
        physical_t2 = np.array([0.2, 0.6, 0.999999997])
        local_t2 = physical_t2 + delta
        trajectory = reconstruct_10hz_trajectory(
            local_t1,
            _linear_position(local_t1),
            local_t2,
            _linear_position(physical_t2),
            delta_s=delta,
            time_atol_s=1e-8,
        )

        self.assertAlmostEqual(float(trajectory["time_s"].iloc[-1]), 1.0)
        self.assertTrue(np.isfinite(trajectory[["x_m", "y_m"]].to_numpy()).all())

    def test_full_analysis_returns_diagnostics_and_complete_trajectory(self) -> None:
        analysis = analyze_problem1(
            self.t1,
            self.p1,
            self.t2,
            self.p2,
            overlap_ratio=0.8,
            coarse_step_s=0.1,
            sensitivity_methods=("pchip", "linear"),
            segment_count=5,
        )

        self.assertAlmostEqual(analysis.alignment.delta_s, self.true_delta, places=6)
        self.assertEqual(analysis.sensitivity["interpolation"].tolist(), ["pchip", "linear"])
        self.assertEqual(len(analysis.segment_stability), 5)
        self.assertEqual(len(analysis.trajectory_10hz), 111)
        self.assertLess(analysis.metrics["rmse_xy_m"], 1e-8)
        self.assertIn("second_to_best_loss_ratio", analysis.metrics)

    def test_output_writer_persists_reproducible_result_files(self) -> None:
        analysis = analyze_problem1(
            self.t1,
            self.p1,
            self.t2,
            self.p2,
            sensitivity_methods=("pchip", "linear"),
            segment_count=5,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            paths = write_problem1_outputs(analysis, Path(temporary_directory), make_figures=False)

            expected = {
                "summary",
                "scan",
                "candidates",
                "sensitivity",
                "segments",
                "residuals",
                "trajectory_csv",
                "trajectory_xlsx",
                "run_log",
            }
            self.assertEqual(set(paths), expected)
            self.assertTrue(all(path.is_file() for path in paths.values()))


if __name__ == "__main__":
    unittest.main()
