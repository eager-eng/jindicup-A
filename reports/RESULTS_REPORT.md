# 计算结果

## 运行环境

- Python 3.12.13
- numpy 2.4.6
- pandas 3.0.3
- openpyxl 3.1.5

## 数据读取与预处理

公共预处理程序只执行无损读取、字段标准化与质量审计，不进行去噪、插值、异常值删除、时间对齐或问题一求解。轨迹表内部字段统一为 `time_s, x_m, y_m`，目标表统一为 `target_id, x_m, y_m`；原始Excel保持不变。

| 附件 | 工作表 | 数据行 | 检查状态 |
| --- | --- | ---: | --- |
| 附件1.xlsx | 方式1(4Hz) | 3000 | PASS |
| 附件1.xlsx | 方式2(5Hz) | 4001 | PASS |
| 附件2.xlsx | 方式1(4Hz) | 3000 | PASS |
| 附件2.xlsx | 方式2(5Hz) | 3948 | PASS |
| 附件3.xlsx | 方式1(4Hz) | 1381 | PASS |
| 附件3.xlsx | 方式2(5Hz) | 1621 | PASS |
| 附件4.xlsx | 射击目标 | 18 | PASS |
| 附件4.xlsx | 拍照目标 | 18 | PASS |

8个工作表均未发现缺失值、无法转换的非数值文本、无穷值、重复行或重复关键键；6个轨迹工作表的时间均严格递增，采样周期与4 Hz/5 Hz配置一致。

## 约束与一致性校验

- CLI严格模式退出码为0，8个工作表均为 `PASS`。
- 运行前后对题面和4个Excel附件执行SHA-256比较，5个输入文件均未发生变化。
- 自动化测试覆盖中文路径、字段标准化、缺失字段、非数值、NaN/Inf、重复时间戳、时间乱序、错误周期、重复目标编号、严格/非严格退出码和真实附件行数。
- 本阶段没有实现任何平滑、插值、时间偏差估计或10 Hz重采样逻辑。

## 结果文件

- `code/outputs/preprocess/data_quality_summary.csv`：工作表级质量摘要。
- `code/outputs/preprocess/data_quality_details.json`：完整指标、告警、错误与问题行样例。
- `code/outputs/preprocess/preprocess.log`：运行环境和逐表状态日志。

## 可复现运行方式

在项目根目录执行：

```powershell
python code/preprocess.py
```

自定义输入与输出目录：

```powershell
python code/preprocess.py --source-dir source --output-dir code/outputs/preprocess
```

非严格模式仍保留 `FAIL` 状态和完整报告，但质量失败不产生非零退出码：

```powershell
python code/preprocess.py --no-strict
```

## 问题一结果

问题一正式程序使用双向无量纲位置损失估计固定时间偏差：先在80%覆盖约束给出的完整可行域内以0.1 s步长全局扫描，再对误差最小的5个局部候选分别采用Brent有界一维优化精化。取方式1为参考时间轴，偏差定义为同一物理状态下

\[
\Delta=t^{(2)}-t^{(1)},\qquad \tau^{(2)}=t^{(2)}-\Delta.
\]

使用 VS Code 当前配置的 Python 3.14.3 运行附件1，得到：

| 指标 | 结果 |
| --- | ---: |
| 方式2相对方式1时间偏差 | 198.4317000033 s |
| 方式1相对方式2时间偏差 | -198.4317000033 s |
| 偏差可行区间 | [97.8817, 448.0317] s |
| 公共时段 | [270.4000, 970.7500] s |
| 公共覆盖比例 | 93.4111% |
| 双向位置RMSE | 2.22805e-7 m |
| X方向MAE | 2.25295e-8 m |
| Y方向MAE | 2.09033e-8 m |
| 最大欧氏误差 | 5.17622e-6 m |
| 次优/最优损失比 | 2.99679e14 |

次优/最优损失比远大于1，表明位置目标函数具有唯一显著极小值，附件1不需要启动速度或曲率消歧项。因此问题一仍以基础位置对齐模型为主，运动指纹仅保留为后续问题或多解情形的增强接口。

### 插值敏感性

| 插值方法 | 时间偏差/s | 无量纲位置损失 |
| --- | ---: | ---: |
| PCHIP | 198.4317000033 | 4.66941e-16 |
| 线性插值 | 198.4317004525 | 3.45195e-13 |
| 自然三次样条 | 198.4317000028 | 2.55225e-17 |

三种方法所得偏差的最大差异小于5e-7 s，时间偏差结论不依赖单一插值器。

### 固定偏差稳定性

将公共时段等长分为5段分别估计偏差，分段均值为198.4316998844 s，标准差为6.01732e-7 s，极差为1.69482e-6 s，线性趋势斜率为2.69613e-9 s/s。相对于约700.35 s的公共观测时长，该变化处于数值插值量级，没有证据需要把固定偏差升级为仿射时钟漂移模型。

### 10 Hz轨迹重建

校正方式2时间后，将两路原始节点按时间排序并在容差内合并；近同时刻坐标若不一致则立即报错，不进行静默平均。统一节点采用PCHIP连续化，并仅在校正后两路观测时间并集内按整数时间刻度生成10 Hz轨迹。

| 来源区域 | 点数 |
| --- | ---: |
| 方式1单源 | 494 |
| 双源融合 | 7004 |
| 方式2单源 | 997 |
| 合计 | 8495 |

输出时间范围为[221.0, 1070.4] s，时间严格递增且相邻步长恒为0.1 s。CSV与Excel的8495行记录、数值列和来源标签完全一致，所有坐标均为有限值。

### 问题一结果文件

- `code/outputs/problem1/alignment_summary.json`：模型口径、运行环境与核心指标；
- `code/outputs/problem1/offset_scan.csv`：全局目标函数扫描数据；
- `code/outputs/problem1/offset_candidates.csv`：精化后的局部极小值候选；
- `code/outputs/problem1/interpolation_sensitivity.csv`：三种插值方法的偏差对比；
- `code/outputs/problem1/segment_stability.csv`：5段固定偏差诊断；
- `code/outputs/problem1/alignment_residuals.csv`：双向对齐残差；
- `code/outputs/problem1/trajectory_10hz.csv`与`trajectory_10hz.xlsx`：完整10 Hz轨迹；
- `figures/problem1/problem1_offset_objective.pdf`：时间偏差目标函数；
- `figures/problem1/problem1_10hz_trajectory.pdf`：按来源区域着色的10 Hz轨迹。

### 问题一复现方式

在项目根目录、VS Code集成终端或其他使用同一Python环境的终端执行：

```powershell
python code/problem1.py
```

程序默认递归读取`source/`中的附件，结果写入`code/outputs/problem1/`，图表写入`figures/problem1/`。可通过`--source-dir`、`--output-dir`、`--figures-dir`修改路径。
