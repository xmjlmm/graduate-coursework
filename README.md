# 双组分拣机器人共享通道的最优调度与通信下界

**研究生课程 · 智能系统群体协同控制技术**　|　[返回课程索引](https://github.com/xmjlmm/graduate-coursework/tree/main)

两组分拣机器人共用一条通道，每个时隙最多服务一组。集中调度器知道两侧队长，分散执行时每组只能观察本地队列和对方发来的消息。项目研究两个问题：怎样用最少的通信实现集中最优调度，以及在有限样本下，策略的动作正确率能否反映实际运行成本。

![集中最优动作集与分散协议对照](figures/fig3.png)

## 运行仿真

建议使用 Python 3.12。克隆后在项目根目录运行以下命令。虚拟环境可自行选用。

```bash
git clone --single-branch --branch "智能系统群体协同控制技术" https://github.com/xmjlmm/graduate-coursework.git
cd graduate-coursework
python -m pip install -r requirements.txt
python experiment.py
python policy_analysis.py
python hetero.py
python separate.py
```

上述命令生成七份 CSV，会覆盖本地同名结果。数值实验仅依赖 NumPy。可直接查看[通道调度与策略分析笔记本](通道调度与策略分析.ipynb)中的对称负载实验；非对称实验由后两个脚本完成。

如需绘图，在安装宋体和 Times New Roman 的 Windows 环境运行 `python graphs.py`，生成的五幅图保存在 `figures/`。

## 报告与工程对照

| 报告位置 | 程序 | 实验内容与输出 |
| --- | --- | --- |
| 第2、3节 | [simulation.py](simulation.py) | 枚举9个状态、21个可行状态动作对，计算转移核、价值函数和动作差 |
| 第3、4节，表3、表4 | [policy_analysis.py](policy_analysis.py) | 策略成本分解、动作成本差与编码划分枚举；输出 [exact_values.csv](exact_values.csv) 和 [exact_gaps.csv](exact_gaps.csv) |
| 第4、5节，图4、图5及表5 | [experiment.py](experiment.py) | [负载扫描](load.csv)、[逐次试验](trials.csv)、[检查点汇总](summary.csv) |
| 第6节 | [hetero.py](hetero.py) → [separate.py](separate.py) | 用同一组随机数比较合并估计、Q学习和分组估计；输出 [hetero.csv](hetero.csv) 和 [separate.csv](separate.csv) |
| 图1至图5 | [graphs.py](graphs.py) | [示意图及实验曲线](figures/)，图4、图5读取扫描和汇总结果 |

单步运行顺序为 `experiment.py` → `policy_analysis.py` → `hetero.py` → `separate.py` → `graphs.py`。状态按甲、乙队长的字典序排列，动作0、1、2依次表示等待、甲通行、乙通行。读取策略字符串请保留前导零。[实验参数与数据说明](实验参数与数据说明.txt)列出数据字段、随机种子和误差容限。

## 实验设计与关键结果

每组最多缓存两单，先服务后到达，折扣因子为0.9，每丢一单罚6。每轮对21个状态动作对各独立采样一次。对称实验每档400次独立重复，记录12个训练检查点。表中每格为**全部九个状态均选中最优动作的次数 / 从空队列出发的平均超额折扣成本**，训练预算为一万轮。

| 两组单时隙到达概率 | Q学习直接贪心 | 分散协议 | 估计共同到达率后规划 |
| --- | ---: | ---: | ---: |
| 0.45 | 180 / 0.02007 | 296 / 0.01179 | 400 / 0.00000 |
| 0.50 | 111 / 0.05834 | 210 / 0.08320 | 400 / 0.00000 |

在0.50负载下，有113次直接贪心策略只在从空队列不可达的状态误判。分散协议一旦误判，会同时改变两个对称状态的动作，因此全状态最优次数增加并不保证初态成本降低。

非对称实验保持总到达率为0.90，将两组概率设为0.30和0.60。400次试验中，合并估计、直接贪心和分组估计分别有0、42和397次全状态最优。分组估计保留了同一组跨状态共享信息的优势，同时允许组别差异。该实验采用集中执行，未将对称协议外推至非对称情形。

通信下界限于单轮同步、无差错、确定性无记忆编码及允许在并列最优动作中任选的设定。结果来自理论计算与随机仿真，未使用仓库实测数据。OpenAI Codex 参与模型与代码设计、仿真实验和文稿整理。
