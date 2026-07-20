from __future__ import annotations

from pathlib import Path
import sys
import unittest

import pandas as pd


CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from output_localization import localize_table, translate_label  # noqa: E402


class ChineseOutputLocalizationTests(unittest.TestCase):
    def test_table_columns_and_categorical_values_are_localized(self) -> None:
        source = pd.DataFrame(
            {
                "time_s": [0.0],
                "x_m": [1.0],
                "direction": ["1_to_2"],
                "source_zone": ["dual_source_fusion"],
                "interpolation": ["pchip"],
            }
        )

        localized = localize_table(source)

        self.assertEqual(
            localized.columns.tolist(),
            ["时间/秒", "横坐标/米", "对齐方向", "数据来源区域", "插值方法"],
        )
        self.assertEqual(localized.loc[0, "对齐方向"], "方式1至方式2")
        self.assertEqual(localized.loc[0, "数据来源区域"], "双源融合区")
        self.assertEqual(localized.loc[0, "插值方法"], "分段三次埃尔米特插值")

    def test_figure_labels_are_localized_without_changing_math_model_names(self) -> None:
        self.assertEqual(translate_label("Time offset / s"), "时间偏差/秒")
        self.assertEqual(translate_label("Bootstrap center"), "自助法样本中心")
        self.assertEqual(translate_label("H0"), "H0（无空间偏差）")


if __name__ == "__main__":
    unittest.main()
