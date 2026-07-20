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

## 问题二结果

问题二取定位方式1作为相对时空参考系，即约定方式1的时间偏差与空间偏差均为零。两路数据只能辨识相对偏差，不能在没有外部真实轨迹的条件下分别确定两台设备的绝对系统偏差。采用符号口径

\[
\delta=t^{(2)}-t^{(1)},\qquad
\boldsymbol\tau^{(2)}=\mathbf t^{(2)}-\delta,
\]

\[
\mathbf b=\mathbf z^{(2)}-\mathbf z^{(1)},\qquad
\mathbf z_c^{(2)}=\mathbf z^{(2)}-\mathbf b.
\]

正式程序先利用鲁棒三次平滑样条构造双向残差，在80%覆盖率约束给出的完整时差可行域内，以0.1 s步长执行二维Huber剖面全局扫描，并对前5个局部候选分别采用Brent有界优化精化。固定最优时间偏差和空间偏差后，对校正后的原始观测执行异步Kalman滤波与RTS平滑，直接抽取10 Hz位置、速度、加速度及条件后验协方差。

### 相对时间偏差与系统偏差

| 定位方式 | 相对时间偏差/s | X方向系统偏差/m | Y方向系统偏差/m | 说明 |
| --- | ---: | ---: | ---: | --- |
| 方式1（参考系） | 0 | 0 | 0 | 人为选定的相对基准，不代表其绝对无偏 |
| 方式2相对方式1 | 50.4729567393 | 3.4968279300 | -1.8427052559 | 方式2时间戳更晚，坐标需减去该偏差向量 |
| 方式1相对方式2 | -50.4729567393 | -3.4968279300 | 1.8427052559 | 上一行的反向口径 |

因此，同一物理状态在方式2上的时间戳比方式1晚约50.4730 s；将方式2对齐到方式1时，应执行

\[
\tau_j^{(2)}=t_j^{(2)}-50.4729567393.
\]

方式2相对方式1的固定二维系统偏差为

\[
\widehat{\mathbf b}
=
\begin{bmatrix}
3.4968279300\\
-1.8427052559
\end{bmatrix}\ \mathrm m,
\qquad
\|\widehat{\mathbf b}\|_2=3.9526406657\ \mathrm m.
\]

因此方式2坐标应按

\[
\mathbf z_{j,c}^{(2)}
=
\mathbf z_j^{(2)}
-
\begin{bmatrix}
3.4968279300\\
-1.8427052559
\end{bmatrix}
\]

进行校正，即X坐标减去3.4968279300 m，Y坐标减去负偏差，等价于增加1.8427052559 m。

### 参数辨识与融合诊断

| 指标 | 结果 |
| --- | ---: |
| 时差可行区间 | [-39.6290, 299.9210] s |
| 最优解公共覆盖比例 | 92.0176% |
| 最优Huber剖面损失 | 0.862613 |
| 次优剖面损失 | 92.302125 |
| 次优/最优损失比 | 约107.0 |
| 双向校正残差RMSE | 0.633196 m |
| Huber降权点比例 | 0.8696% |
| 白Jerk过程噪声强度 | 1.18845e-7 |
| 最小滤波协方差特征值 | 5.42904e-7 |
| 最小平滑协方差特征值 | 2.74647e-7 |

次优候选损失约为最优值的107倍，说明附件2的时差剖面目标存在唯一显著最优盆地。仅约0.87%的双向残差受到Huber降权，与数据预检中“没有大量孤立异常值”的判断一致。滤波及平滑协方差最小特征值均为正，状态估计过程保持数值半正定。

### 10 Hz融合轨迹

异步事件轴同时包含方式1原始观测时刻、校正后的方式2观测时刻和10 Hz查询时刻；仅查询节点执行预测而不伪造观测，前向滤波完成后利用RTS全局平滑。输出8493个10 Hz状态点，所有数值均为有限值，相邻时间间隔在浮点容差内恒为0.1 s。

| 来源区域 | 点数 |
| --- | ---: |
| 方式1单源 | 599 |
| 双源融合 | 6899 |
| 方式2单源 | 995 |
| 合计 | 8493 |

输出协方差是在给定已辨识的\(\widehat\delta,\widehat{\mathbf b},\widehat q,\widehat{\mathbf R}_1,\widehat{\mathbf R}_2\)条件下的状态后验协方差，不包含这些静态参数自身的估计不确定性。

### 问题二结果文件

- `code/outputs/problem2/problem2_summary.json`：符号口径、相对偏差、噪声参数和核心诊断；
- `code/outputs/problem2/profile_scan.csv`：完整可行域上的鲁棒剖面扫描；
- `code/outputs/problem2/profile_candidates.csv`：Brent精化后的局部候选；
- `code/outputs/problem2/alignment_residuals.csv`：双向残差及Huber权重；
- `code/outputs/problem2/innovations.csv`：异步滤波创新诊断；
- `code/outputs/problem2/trajectory_10hz.csv`与`trajectory_10hz.xlsx`：10 Hz位置、速度、加速度、位置协方差及来源标签；
- `figures/problem2/problem2_profile_objective.pdf`：时差—鲁棒剖面损失曲线；
- `figures/problem2/problem2_10hz_trajectory.pdf`：10 Hz RTS融合轨迹。

### 问题二复现方式

在项目根目录执行：

```powershell
python code/problem2.py
```

程序默认读取`source/`中的附件2，结果写入`code/outputs/problem2/`，PDF图表写入`figures/problem2/`。在不同Python环境中运行时，全域扫描和过程噪声标定可能需要几十秒；程序计算期间不应手动中断。

## 问题三结果

问题三继续选取定位方式1作为相对时空参考系。正式程序没有将问题二的空间偏差结论直接迁移到附件3，而是在附件3上分别独立优化无空间偏差假设 (H_0) 与固定空间偏差假设 (H_1)，再利用原生异步时刻残差的移动块 Bootstrap 构造二维联合置信域。符号约定仍为

\[
\delta=t^{(2)}-t^{(1)},\qquad
\tau^{(2)}=t^{(2)}-\delta,\qquad
\mathbf z_c^{(2)}=\mathbf z^{(2)}-\mathbf b.
\]

### 竞争模型估计与诊断结论

| 模型 | 时间偏差/s | X相对偏差/m | Y相对偏差/m | 目标函数值 |
| --- | ---: | ---: | ---: | ---: |
| 平方损失基准 | -367.914976 | -0.082817 | -0.204205 | 1.931377 |
| (H_0:\mathbf b=\mathbf0) | **-367.886868** | 0 | 0 | 1.284192 |
| (H_1:\mathbf b=\mathrm{const}\ne\mathbf0) | -367.888830 | -0.093316 | -0.197924 | 1.271688 |

H1的剖面损失虽略小于H0，但这只是增加两个空间偏差参数后的样本内改善，不能单独作为存在系统偏差的证据。100次确定性种子的移动块 Bootstrap 全部成功，其中方式1和方式2的自动块长分别为11和10个原始采样点。Bootstrap偏差中心为

\[
\overline{\mathbf b}^{*}
=
\begin{bmatrix}
-0.107193\\
-0.217959
\end{bmatrix}\ \mathrm m,
\]

经验马氏置信域的95%阈值为5.868739，原点马氏距离平方仅为1.026529，因此原点位于95%二维联合置信域内。两轴边际Bootstrap区间为：

| 参数 | 2.5% | 中位数 | 97.5% |
| --- | ---: | ---: | ---: |
| (b_x)/m | -0.471350 | -0.104099 | 0.291158 |
| (b_y)/m | -0.735299 | -0.243779 | 0.322882 |
| (\delta_{H_0})/s | -368.044167 | -367.892962 | -367.757918 |
| (\delta_{H_1})/s | -368.048289 | -367.894946 | -367.756137 |

由此不能拒绝 (H_0)。按照预先规定的简约原则，附件3最终采用“无显著相对空间系统偏差”模型，只校正方式2的时间轴：

\[
\boxed{\widehat\delta=-367.8868675362\ \mathrm s},\qquad
\boxed{\widehat{\mathbf b}=\mathbf0}.
\]

负号表示同一物理状态在方式2中的时间戳比方式1早约367.887 s；校正公式仍统一写成 (\tau_j^{(2)}=t_j^{(2)}-\widehat\delta)，即本数据上等价于给方式2时间戳增加367.886868 s。

在H1残差上进行的后续稳定性筛查得到最大标准化CUSUM为3.812636，提示“若强行接受固定偏差模型，则还需进一步检查偏差稳定性”。但由于联合置信域在上一层已经保留H0，H2慢变漂移分支不被触发，避免了在无显著空间偏差证据时继续增加漂移状态。

### 10 Hz融合轨迹与总协方差

按H0路由完成时间校正后，程序对两路原始异步观测执行白Jerk状态模型的KF-RTS平滑，过程噪声强度标定为0.0555720。输出3691个10 Hz状态点，时间范围为445.016868–814.016868 s，相邻步长在 (1.37\times10^{-13}\) s误差内恒为0.1 s；所有数值均为有限值。

| 来源区域 | 点数 |
| --- | ---: |
| 方式1单源 | 450 |
| 双源融合 | 3000 |
| 方式2单源 | 241 |
| 合计 | 3691 |

问题三没有停留在“给定辨识参数”的条件协方差。程序从100次参数Bootstrap中选取20次重新运行融合器，并按全概率协方差公式

\[
\mathbf P_{k,\mathrm{total}}
=\frac1B\sum_{r=1}^{B}\mathbf P_k^{s*(r)}
+\operatorname{Cov}_{*}(\widehat{\mathbf x}_k^{s*})
\]

叠加滤波状态误差与参数辨识传播误差。边界位置因部分Bootstrap轨迹覆盖范围不同，有效重复数为8–20；相应标签已逐点写入结果。二维总位置协方差最小特征值为0.230134，大于零。位置联合标准差的时间中位数由条件值0.694388 m增至总值0.719538 m，说明参数不确定性已被实际计入，而不是只在文字中声明。

### 问题三结果文件与图表

- `code/outputs/problem3/problem3_summary.json`：H0/H1估计、Bootstrap联合判别、漂移筛查及融合指标；
- `code/outputs/problem3/bootstrap_alignment_samples.csv`：100次时差与空间偏差重估样本；
- `code/outputs/problem3/h0_profile_scan.csv`、`h1_profile_scan.csv`：完整可行域竞争模型扫描；
- `code/outputs/problem3/h1_alignment_residuals.csv`、`bias_drift_blocks.csv`：鲁棒残差与偏差稳定性诊断；
- `code/outputs/problem3/trajectory_10hz_total_covariance.csv`与`.xlsx`：10 Hz状态、条件协方差、总协方差和有效Bootstrap数；
- `figures/problem3/problem3_competing_profiles.pdf`：H0/H1剖面损失对比；
- `figures/problem3/problem3_bias_confidence_region.pdf`：二维Bootstrap经验置信椭圆；
- `figures/problem3/problem3_bias_stability.pdf`：校正残差CUSUM诊断；
- `figures/problem3/problem3_10hz_trajectory.pdf`：10 Hz融合轨迹；
- `figures/problem3/problem3_uncertainty.pdf`：条件与总位置不确定性对比。

### 问题三复现方式

在项目根目录执行：

```powershell
python code/problem3.py --bootstrap-samples 100 --fusion-bootstrap-samples 20 --seed 20260720
```

本次100次MBB属于已成功复现的前导计算，用于程序验收和初步结论。正式论文定稿前建议将`--bootstrap-samples`提高至500–1000，并同步提高`--fusion-bootstrap-samples`，复核原点包含关系与总协方差稳定性；不应仅为节省运行时间而人为增大块长。
