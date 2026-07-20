from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from problem3 import (  # noqa: E402
    empirical_mahalanobis_region,
    fit_alignment_model,
    moving_block_resample,
    native_smoothing_residuals,
    write_problem3_outputs,
)


def _trajectory(time: np.ndarray) -> np.ndarray:
    return np.column_stack(
        (
            0.03 * time**2 + 1.7 * np.sin(time / 2.7),
            0.02 * time**2 + 1.2 * np.cos(time / 3.4),
        )
    )


class Problem3ModelTests(unittest.TestCase):
    def test_native_smoothing_residuals_are_not_exact_interpolation_residuals(self) -> None:
        rng = np.random.default_rng(20260720)
        time = np.arange(0.0, 20.0, 0.25)
        position = _trajectory(time) + rng.normal(0.0, 0.08, (len(time), 2))

        fitted, residuals = native_smoothing_residuals(time, position)

        self.assertEqual(fitted.shape, position.shape)
        self.assertEqual(residuals.shape, position.shape)
        self.assertGreater(float(np.std(residuals)), 1e-3)
        self.assertTrue(np.allclose(position, fitted + residuals))

    def test_moving_block_resample_preserves_length_and_whole_blocks(self) -> None:
        residuals = np.column_stack((np.arange(17.0), -np.arange(17.0)))
        sample = moving_block_resample(
            residuals,
            block_length=4,
            rng=np.random.default_rng(9),
        )

        self.assertEqual(sample.shape, residuals.shape)
        for start in range(0, 16, 4):
            self.assertTrue(np.allclose(np.diff(sample[start : start + 4, 0]), 1.0))

    def test_h1_profile_recovers_known_time_and_spatial_offsets(self) -> None:
        rng = np.random.default_rng(18)
        delta_true = 1.7
        bias_true = np.array([0.8, -0.45])
        t1 = np.arange(0.0, 24.0, 0.25)
        physical_t2 = np.arange(0.8, 24.8, 0.20)
        t2 = physical_t2 + delta_true
        p1 = _trajectory(t1) + rng.normal(0.0, 0.025, (len(t1), 2))
        p2 = _trajectory(physical_t2) + bias_true + rng.normal(0.0, 0.03, (len(t2), 2))

        fit = fit_alignment_model(
            t1,
            p1,
            t2,
            p2,
            model="H1",
            delta_bounds_s=(0.8, 2.6),
            coarse_step_s=0.1,
        )

        self.assertLess(abs(fit.delta_s - delta_true), 0.12)
        self.assertLess(np.linalg.norm(fit.bias_m - bias_true), 0.14)
        self.assertGreaterEqual(fit.overlap_ratio, 0.8)

    def test_empirical_region_includes_centered_origin_and_excludes_shifted_origin(self) -> None:
        rng = np.random.default_rng(25)
        centered = rng.normal(0.0, [0.15, 0.10], (800, 2))
        shifted = centered + np.array([1.0, -0.7])

        centered_region = empirical_mahalanobis_region(centered, level=0.95)
        shifted_region = empirical_mahalanobis_region(shifted, level=0.95)

        self.assertTrue(centered_region["origin_in_region"])
        self.assertFalse(shifted_region["origin_in_region"])
        self.assertGreater(shifted_region["origin_distance2"], shifted_region["threshold"])

    def test_output_writer_creates_machine_readable_files_and_pdf_figures(self) -> None:
        rng = np.random.default_rng(31)
        t1 = np.arange(0.0, 8.0, 0.25)
        physical_t2 = np.arange(0.4, 8.4, 0.20)
        t2 = physical_t2 + 0.6
        p1 = _trajectory(t1) + rng.normal(0.0, 0.02, (len(t1), 2))
        p2 = _trajectory(physical_t2) + np.array([0.2, -0.1])
        p2 += rng.normal(0.0, 0.02, (len(t2), 2))

        from problem3 import analyze_problem3

        analysis = analyze_problem3(
            t1,
            p1,
            t2,
            p2,
            delta_bounds_s=(0.0, 1.2),
            bootstrap_samples=8,
            fusion_bootstrap_samples=2,
            seed=7,
            q_bounds=(1e-8, 1e-2),
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = write_problem3_outputs(
                analysis,
                root / "outputs",
                figures_dir=root / "figures",
            )

            self.assertTrue(paths["summary"].is_file())
            self.assertTrue(paths["trajectory_csv"].is_file())
            self.assertTrue(paths["bootstrap_figure"].is_file())
            self.assertTrue(paths["trajectory_figure"].is_file())


if __name__ == "__main__":
    unittest.main()
