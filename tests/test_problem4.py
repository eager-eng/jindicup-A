from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd


CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from problem4 import Candidate, Planner, cp_lower, load_problem3, replay_plan, time_cliques  # noqa: E402


def _candidate(index: int, start: int, end: int, target: str = "1") -> Candidate:
    return Candidate(
        idx=index,
        kind="S",
        target=target,
        target_x=10.0,
        target_y=0.0,
        start_idx=start,
        end_idx=end,
        start_s=float(start),
        end_s=float(end),
        successes=100,
        empirical=1.0,
        cp_lower=cp_lower(100, 100, 0.05),
        margin_q05=0.5,
    )


class Problem4ModelTests(unittest.TestCase):
    def test_problem3_scenario_interface_requires_matching_full_state_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            time = np.array([0.0, 0.1, 0.2])
            nominal = pd.DataFrame(np.column_stack((time, np.zeros((3, 15)))))
            nominal.to_csv(directory / "trajectory_10hz_total_covariance.csv", index=False)
            primary = np.zeros((5, 3, 6), dtype=np.float32)
            oob = np.ones((3, 3, 6), dtype=np.float32)
            np.savez_compressed(directory / "bootstrap_state_scenarios.npz", time_s=time, states=primary)
            np.savez_compressed(directory / "bootstrap_state_scenarios_oob.npz", time_s=time, states=oob)

            loaded_time, state, loaded_primary, loaded_oob = load_problem3(directory)

            self.assertTrue(np.array_equal(loaded_time, time))
            self.assertEqual(state.shape, (3, 6))
            self.assertTrue(np.array_equal(loaded_primary, primary))
            self.assertTrue(np.array_equal(loaded_oob, oob))

    def test_conflict_clique_is_enforced_by_milp(self) -> None:
        # 使用不同目标，排除“单目标执行上限”自身造成互斥，专门验证时间最大团约束。
        candidates = [_candidate(0, 0, 2, "1"), _candidate(1, 1, 3, "2")]
        cliques = time_cliques(candidates)
        planner = Planner(
            candidates,
            cliques,
            [],
            {"S": {"1": (10.0, 0.0), "2": (12.0, 0.0)}, "P": {}},
            5.0,
            0.0,
        )
        objective = np.zeros(planner.n)
        objective[:2] = -1.0

        result = planner.solve(objective)

        self.assertTrue(result.success)
        self.assertLessEqual(int(round(result.x[0] + result.x[1])), 1)

    def test_independent_replay_checks_physical_constraints(self) -> None:
        candidate = _candidate(0, 0, 1)
        scenarios = np.zeros((4, 2, 6), dtype=np.float32)
        scenarios[3, :, 2] = 3.0

        result = replay_plan([candidate], scenarios, dense_step=0.1, beta=0.05)

        self.assertEqual(result["场景数"], 4)
        self.assertEqual(result["联合通过数"], 3)
        self.assertAlmostEqual(result["经验联合通过率"], 0.75)


if __name__ == "__main__":
    unittest.main()
