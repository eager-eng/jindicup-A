"""问题一至问题三结果表与可视化的中文展示层。"""

from __future__ import annotations

from typing import Any

import pandas as pd


COLUMN_NAMES_CN: dict[str, str] = {
    "time_s": "时间/秒",
    "reference_time_s": "参考时间/秒",
    "start_s": "起始时间/秒",
    "end_s": "终止时间/秒",
    "midpoint_s": "中点时间/秒",
    "time_mid_s": "区块中点时间/秒",
    "delta_s": "时间偏差/秒",
    "delta_h0_s": "H0时间偏差/秒",
    "delta_h1_s": "H1时间偏差/秒",
    "coarse_delta_s": "粗搜索时间偏差/秒",
    "bracket_left_s": "精搜索左边界/秒",
    "bracket_right_s": "精搜索右边界/秒",
    "x_m": "横坐标/米",
    "y_m": "纵坐标/米",
    "vx_mps": "横向速度/(米/秒)",
    "vy_mps": "纵向速度/(米/秒)",
    "ax_mps2": "横向加速度/(米/秒²)",
    "ay_mps2": "纵向加速度/(米/秒²)",
    "position_cov_xx_m2": "位置协方差横横分量/米²",
    "position_cov_xy_m2": "位置协方差横纵分量/米²",
    "position_cov_yy_m2": "位置协方差纵纵分量/米²",
    "position_std_x_m": "横向位置标准差/米",
    "position_std_y_m": "纵向位置标准差/米",
    "conditional_position_cov_xx_m2": "条件位置协方差横横分量/米²",
    "conditional_position_cov_xy_m2": "条件位置协方差横纵分量/米²",
    "conditional_position_cov_yy_m2": "条件位置协方差纵纵分量/米²",
    "conditional_position_std_x_m": "条件横向位置标准差/米",
    "conditional_position_std_y_m": "条件纵向位置标准差/米",
    "total_position_cov_xx_m2": "总位置协方差横横分量/米²",
    "total_position_cov_xy_m2": "总位置协方差横纵分量/米²",
    "total_position_cov_yy_m2": "总位置协方差纵纵分量/米²",
    "total_position_std_x_m": "总横向位置标准差/米",
    "total_position_std_y_m": "总纵向位置标准差/米",
    "parameter_bootstrap_effective_n": "参数自助法有效次数",
    "position_loss": "位置损失",
    "profile_loss": "剖面损失",
    "loss": "损失",
    "coarse_loss": "粗搜索损失",
    "loss_h0": "H0损失",
    "loss_h1": "H1损失",
    "overlap_ratio": "公共时间覆盖率",
    "bias_x_m": "横向空间偏差/米",
    "bias_y_m": "纵向空间偏差/米",
    "error_x_m": "横向误差/米",
    "error_y_m": "纵向误差/米",
    "error_norm_m": "误差模长/米",
    "residual_x_m": "横向残差/米",
    "residual_y_m": "纵向残差/米",
    "dx_m": "横向配对差/米",
    "dy_m": "纵向配对差/米",
    "centered_dx_m": "中心化横向配对差/米",
    "centered_dy_m": "中心化纵向配对差/米",
    "mean_dx_m": "区块横向平均残差/米",
    "mean_dy_m": "区块纵向平均残差/米",
    "huber_weight": "鲁棒权重",
    "robust_weight": "鲁棒权重",
    "direction": "对齐方向",
    "source_zone": "数据来源区域",
    "sources": "观测来源",
    "interpolation": "插值方法",
    "is_original_observation": "是否为原始观测",
    "success": "是否成功",
    "message": "求解信息",
    "segment": "分段编号",
    "block": "区块编号",
    "replicate": "区块自助法重复编号",
    "count": "样本数",
    "dimension": "创新维数",
    "mahalanobis2": "马氏距离平方",
    "logdet_s": "创新协方差对数行列式",
    "innovation_x_first_m": "首个观测横向创新/米",
    "innovation_y_first_m": "首个观测纵向创新/米",
}


VALUE_NAMES_CN: dict[str, dict[Any, Any]] = {
    "message": {
        "Solution found.": "求解成功",
        "Optimization terminated successfully.": "优化成功结束",
    },
    "direction": {
        "1_to_2": "方式1至方式2",
        "2_to_1": "方式2至方式1",
    },
    "source_zone": {
        "source_1_only": "方式1单源区",
        "dual_source_fusion": "双源融合区",
        "source_2_only": "方式2单源区",
        "prediction_gap": "无观测预测区",
    },
    "sources": {
        "source_1": "方式1",
        "source_2": "方式2",
        "source_1+source_2": "方式1与方式2",
        "source_2+source_1": "方式2与方式1",
    },
    "interpolation": {
        "pchip": "分段三次埃尔米特插值",
        "linear": "线性插值",
        "cubic": "三次样条插值",
    },
}


FIGURE_LABELS_CN: dict[str, str] = {
    "Time offset / s": "时间偏差/秒",
    "Time offset δ / s": "时间偏差/秒",
    "Profile loss": "剖面损失",
    "Robust profile loss": "鲁棒剖面损失",
    "Relative bias X / m": "横向相对偏差/米",
    "Relative bias Y / m": "纵向相对偏差/米",
    "Origin": "原点",
    "Bootstrap center": "自助法样本中心",
    "Time / s": "时间/秒",
    "Standardized CUSUM": "标准化累积和统计量",
    "X / m": "横坐标/米",
    "Y / m": "纵坐标/米",
    "Conditional": "条件不确定性",
    "Total": "总不确定性",
    "Position uncertainty / m": "位置不确定性/米",
    "H0": "H0（无空间偏差）",
    "H1": "H1（固定空间偏差）",
    "X": "横向",
    "Y": "纵向",
}


def localize_table(frame: pd.DataFrame) -> pd.DataFrame:
    """复制数据表，并翻译列名和有限类别值；不改变内部计算DataFrame。"""

    localized = frame.copy()
    for column, mapping in VALUE_NAMES_CN.items():
        if column in localized.columns:
            localized[column] = localized[column].replace(mapping)
    return localized.rename(columns=COLUMN_NAMES_CN)


def translate_label(label: str) -> str:
    return FIGURE_LABELS_CN.get(label, label)


def configure_chinese_matplotlib() -> None:
    """配置Windows优先的中文字体与负号显示。"""

    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
