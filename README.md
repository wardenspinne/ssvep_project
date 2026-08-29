# SSVEP 脑-机接口分类项目

基于标准 CCA / FBCCA 的 SSVEP（稳态视觉诱发电位）脑电分类项目，覆盖完整离线分析流程：预处理 → 分类 → 多被试评估 → 时间窗/ITR 分析 → 频谱可视化，并附带 `.mat` → 标准 EDF 转换与 MNE 读取验证管线。

## 功能特性

- **标准 CCA 分类**：无监督、零训练，与参考谐波信号做典型相关，直接可用
- **FBCCA**：滤波组 CCA（5 子带加权融合，`w(k)=k^(-1.25)+0.25`）
- **完整预处理**：带通滤波 7–90 Hz + CAR 重参考 + 逐 trial 标准化
- **多被试评估**：10 被试逐人准确率 + 平均 ± 标准差，混淆矩阵
- **时间窗分析 + ITR**：寻找准确率-速度权衡的最优决策时间
- **频谱可视化**：各通道 SSVEP 频谱图（时域平均 + FFT）、通道响应热图
- **EDF/MNE 管线**：`.mat` → 标准 EDF 转换，MNE 读取 + 事件切分 + 往返验证

## 数据说明

原始数据为 MATLAB `.mat` 文件，每被试一个文件（`s1.mat` ~ `s10.mat`），包含变量 `eeg`，维度 `(目标编号, 通道, 采样点, 试验次数) = (12, 8, 1114, 15)`。

- 采样率 **256 Hz**，每 trial **4.35 s**，刺激起点在第 39 个采样点
- 刺激频率 **9.25–14.75 Hz**，共 12 个，间隔 0.5 Hz
- 每被试 180 个 trial（12 类 × 15 次）

> ⚠️ 数据为第三方研究用途数据，不随仓库分发（见 `.gitignore`）。请自行获取后放入 `data/` 目录。
> 数据集出处：https://github.com/mnakanishi/12JFPM_SSVEP/tree/master/data

## 安装

```bash
pip install -r requirements.txt
```

依赖：`numpy`、`scipy`、`scikit-learn`、`matplotlib`、`mne`、`edfio`

## 使用方法

所有命令在项目根目录执行。

| 命令 | 功能 | 预期输出 |
|---|---|---|
| `python main.py` | 单被试 (s1) 完整流程演示 + 混淆矩阵 | 准确率 ~72.8% |
| `python scr/evaluate_all.py` | 10 被试标准 CCA 评估 | 平均 ~93.5% ± 11.1% |
| `python scr/compare_fbcca.py` | CCA vs FBCCA 对比 | `cca_vs_fbcca.csv` |
| `python scr/time_window_analysis.py` | 时间窗-准确率 + ITR 曲线 | 峰值 ~74 bits/min @1.5s |
| `python scr/convert_mat_to_edf.py` | `.mat` → 标准 EDF（10 被试） | `edf_data/s1~s10.edf` |
| `python scr/mne_read_edf.py` | MNE 读 EDF + 分类验证 | 平均 ~93.6% |
| `python scr/plot_ssvep_spectrum.py` | 各通道 SSVEP 频谱图 | `results/ssvep_spectrum_s6.png` |
| `python scr/ablation_harmonics.py` | 消融实验: 谐波数 H 对准确率的影响 | `results/ablation_harmonics.png` |
| `python -m pytest tests -v` | 运行核心算法单元测试 | 4 passed |

## 结果摘要（10 被试，256 Hz，4.35 s 窗口）

| 方法 | 平均准确率 |
|---|---|
| 标准 CCA | **93.50% ± 11.14%** |
| FBCCA（5 子带） | 92.28% ± 12.04% |
| CCA（EDF/MNE 管线） | 93.61% ± 11.18% |

- **时间窗**：准确率随窗口增长（0.5 s: 15.8% → 4.0 s: 94.2%），ITR 在 **1.5 s 达到峰值 74.2 bits/min**
- **个体差异显著**：s4/s6/s9 达 100%，s1/s2 约 70–73%
- **FBCCA 未提升**：本数据刺激频率低（9.25–14.75 Hz），高次谐波能量弱，高频子带主要贡献噪声（详见 `scr/compare_fbcca.py` 结果）

## 项目结构

```
.
├── main.py                 # 核心预处理 + CCA/FBCCA 实现（函数化）
├── scr/
│   ├── evaluate_all.py          # 10 被试标准 CCA 评估
│   ├── compare_fbcca.py         # CCA vs FBCCA 对比
│   ├── time_window_analysis.py  # 时间窗-准确率 + ITR
│   ├── convert_mat_to_edf.py    # .mat → 标准 EDF
│   ├── mne_read_edf.py          # MNE 读取 + 往返验证
│   ├── plot_ssvep_spectrum.py   # 各通道 SSVEP 频谱图
│   └── sanity_check_fbcca.py    # 合成数据算法验证
├── tests/
│   ├── conftest.py              # pytest 路径配置
│   └── test_ssvep.py            # 核心算法单元测试
├── data/                   # 原始 .mat（不入库，自行获取）
├── edf_data/               # 转换的 EDF（不入库，可重新生成）
├── results/                # 图表/表格输出（不入库）
├── requirements.txt
├── LICENSE
└── README.md
```

## 参考方法

- Lin Z., Zhang C., Wu W., Gao X. Frequency recognition based on canonical correlation analysis for SSVEP-based BCIs. *IEEE Trans. Biomed. Eng.*, 2006.
- Chen X., Wang Y., Nakanishi M., Gao X., Jung T.-P., Gao S. High-speed spelling with a hybrid asynchronous brain-computer interface. *J. Neural Eng.*, 2015. (FBCCA)

## 许可证

[MIT License](LICENSE)
