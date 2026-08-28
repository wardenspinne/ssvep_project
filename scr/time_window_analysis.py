# -*- coding: utf-8 -*-
"""
时间窗长度对 CCA 准确率和 ITR 的影响 (10 被试平均)。
输出: time_window_analysis.png (准确率曲线 + ITR 曲线), time_window_analysis.csv

注: ITR 决策时间 T 取窗口长度本身（实际在线系统通常还需加上视线切换时间 ~0.5s）。
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import (Freqs, Fs, Harmonics, preprocess, build_reference,
                  cca_rhos_batch, ref_whitening)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUT_PNG = os.path.join(RESULTS_DIR, 'time_window_analysis.png')
OUT_CSV = os.path.join(RESULTS_DIR, 'time_window_analysis.csv')
os.makedirs(RESULTS_DIR, exist_ok=True)

N_CLASSES = len(Freqs)
window_secs = np.arange(0.5, 4.01, 0.5)        # 0.5 ~ 4.0 s（数据最长 4.2s）
subject_names = [f's{i}' for i in range(1, 11)]


def itr(P, T, N=N_CLASSES):
    """信息传输率 (bits/min)。P=0 或 P=1 时按极限处理，避免 0*log(0) 的 nan。"""
    if P <= 1 / N:
        return 0.0
    P = min(P, 1 - 1e-9)                       # 避免 log2(0) → -inf
    return (60 / T) * (np.log2(N) + P * np.log2(P) + (1 - P) * np.log2((1 - P) / (N - 1)))


# 所有被试只预处理一次，之后按窗口截断
data = {}
for name in subject_names:
    X, y = preprocess(os.path.join(DATA_DIR, name + '.mat'))
    data[name] = (X, y)

accs = np.zeros((len(window_secs), len(subject_names)))
itrs = np.zeros_like(accs)

for w_idx, sec in enumerate(window_secs):
    n_samples = int(sec * Fs)
    for s_idx, name in enumerate(subject_names):
        X, y = data[name]
        Xw = X[:, :, :n_samples]
        refs = [build_reference(f, Fs, n_samples, Harmonics) for f in Freqs]
        pre = ref_whitening(refs)                    # 参考白化量只算一次，trial 间复用
        y_pred = [int(np.argmax(cca_rhos_batch(Xw[i], refs, pre))) for i in range(len(Xw))]
        acc = accuracy_score(y, y_pred)
        accs[w_idx, s_idx] = acc
        itrs[w_idx, s_idx] = itr(acc, sec)
    print(f"窗口 {sec:.1f}s ({n_samples:4d} 点): 平均准确率 {accs[w_idx].mean():.2%}"
          f", 平均 ITR {itrs[w_idx].mean():.1f} bits/min")

mean_acc = accs.mean(axis=1)
std_acc = accs.std(axis=1)
mean_itr = itrs.mean(axis=1)

# ---- 保存 CSV ----
with open(OUT_CSV, 'w', encoding='utf-8') as f:
    f.write("window_sec,mean_acc,std_acc,mean_itr_bpm\n")
    for w_idx, sec in enumerate(window_secs):
        f.write(f"{sec:.1f},{mean_acc[w_idx]:.4f},{std_acc[w_idx]:.4f},{mean_itr[w_idx]:.3f}\n")
print(f"\n已保存: {OUT_CSV}")

# ---- 双曲线图 ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

ax = axes[0]
ax.errorbar(window_secs, mean_acc * 100, yerr=std_acc * 100, capsize=4,
            marker='o', color='#4C72B0', label='mean ± std')
ax.set_xlabel('时间窗长度 (s)')
ax.set_ylabel('准确率 (%)')
ax.set_title('CCA 准确率 vs 时间窗 (10 被试)')
ax.grid(alpha=0.3)
ax.legend()

ax = axes[1]
ax.plot(window_secs, mean_itr, marker='s', color='#DD8452')
best_i = int(np.argmax(mean_itr))
ax.scatter([window_secs[best_i]], [mean_itr[best_i]], color='red', zorder=5,
           label=f'峰值 {mean_itr[best_i]:.1f} bits/min @ {window_secs[best_i]:.1f}s')
ax.set_xlabel('时间窗长度 (s)')
ax.set_ylabel('ITR (bits/min)')
ax.set_title('信息传输率 ITR vs 时间窗 (10 被试)')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
plt.close(fig)
print(f"已保存: {OUT_PNG}")
