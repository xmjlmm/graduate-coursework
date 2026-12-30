# 基于自蒸馏一致性模型的少步约束生成方法研究

本分支收录《机器学习》课程实验。实验考察两个问题：在相同网络调用次数下，逐步反馈能否改善约束生成的分布质量？当北京 PM2.5 出现连续缺口时，条件生成模型在点预测和区间估计中分别能提供什么信息？

## 快速复核

请使用 Python 3.8–3.11。以下命令以 Windows PowerShell 和 Python 3.11 为例。原实验使用 Windows 64 位、Python 3.8.6、NumPy 1.24.4、Matplotlib 3.7.5 和单线程 CPU。数据与 57 组权重已随仓库归档，无需 GPU。

```powershell
git clone --single-branch --branch "机器学习" https://github.com/xmjlmm/graduate-coursework.git ml-course
cd ml-course
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py check
```

在 Linux 或 macOS 中使用 python3 -m venv .venv 创建环境，将上面的解释器路径换为 `.venv/bin/python`。绘图默认使用微软雅黑，缺少字体时可直接查看归档图片。

| 入口（在已激活的环境中执行） | 计算内容 | 输出 |
| --- | --- | --- |
| `python run.py check` | 核查文件指纹、参数、梯度和约束，从已有结果汇总指标 | 终端打印表 3–8 |
| `python run.py evaluate` | 使用归档模型重新采样、预测、校准和绘图 | 新建 evaluate_ 开头的目录 |
| `python run.py train` | 仅从原始数据训练全部模型，再执行完整评估 | 新建 train_ 开头的目录 |

后两种方式将新结果与归档的 8 份 CSV 逐行比对，共 2,326 行。忽略运行时间 ms，绝对和相对容差均为 1e-8。不同数值库和硬件可能导致重新训练的结果出现偏差。保留原始副本，编辑已校验的文件会触发 File changed 提示。

## 从报告定位实验

| 位置 | 入口与数据 | 计算口径 |
| --- | --- | --- |
| 第 2、3 节 | [训练](src/train.py) · [采样](src/evaluate.py) | 从时刻 s 预测下一状态与终点，将终点校正偏差按权重反馈。K 段共调用网络 2K−1 次 |
| 表 3、4 | [二维任务](results/toy.csv) | 三种分布与三种约束交叉组合，按 7 次调用比较 |
| 表 5、6 | [单次](results/air.csv) · [重复生成](results/ensemble.csv) | 每条生成路径调用 7 次，重复实验汇总 32 条路径 |
| 第 4.5 节 | [向量补全](src/compare.py) · [测试误差](v2/metrics.csv) | 三个种子共 96 条轨迹，融合权重 0.3 |
| 表 7 | [逐时对照](src/weather_test.py) · [测试误差](v2/weather_metrics.csv) | 同步气象与时间特征，融合权重 0.9 |
| 表 8 | [区间校准](src/uncertainty.py) · [区间评分](v2/interval.csv) | 固定直接回归中心，比较三种区间尺度 |

[运行说明](运行说明.txt)列出各字段、文件和公式的对应关系。[数值汇总](论文结果汇总.txt)与[复测日志](复测日志/)可直接查阅。

## 结果与适用范围

- 二维任务中，自适应反馈将平均切片距离从 0.17983 降至 0.16265。单独的圆盘约束上距离略有增加。
- 线性插值、扩展特征融合、直接回归的平均 MAE 分别为 28.62、24.55、23.07 μg/m³。5 小时缺口中插值优于融合。扩展特征要求缺口期间仍能获得气象读数。
- 使用条件流尺度后，平均区间评分由 186.53 降至 157.47，逐小时覆盖率从 91.51% 降至 90.43%。该指标不能解释为整段同时覆盖概率。

![连续缺失 24 小时的两个测试窗口](v2/weather.png)

训练使用 2010–2012 年，2013 年用于选权与校准，2014 年用于测试。完整的 48 小时窗口分别为 6,638、152、152 个。人工遮挡中间 5、14、24、34 小时，四种长度等权。测试年份曾用于初期分析，扩展对照属于单站点探索性实验。

## 来源与实现说明

- [Chen, S. Beijing PM2.5，UCI](https://doi.org/10.24432/C5JS49)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。保留原始压缩包，分窗和遮挡在内存中完成。二维数据由代码生成。
- 方法参考 [Boffi 等的流映射自蒸馏](https://doi.org/10.52202/085713-1121) 和 [Narasimhan 等的约束后验采样](https://doi.org/10.52202/085713-3599)。本项目采用简化的 CPS 对照和自定义终点反馈规则。

