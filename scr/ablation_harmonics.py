# -*- coding: utf-8 -*-
"""
消融实验: 参考信号谐波数 H 对 CCA 分类准确率的影响 (H = 1~10, 10 被试)

实验动机: 参考信号用 H 次谐波的正弦/余弦构成, H 决定"捕获多少谐波能量"。
预期曲线: 准确率先随 H 上升 (谐波提供判别信息), 在 H≈5 达到平台;
之后高次谐波超过带通上限 (最高频率 14.75 Hz 的谐波在 H=6 之后 >90 Hz
被滤除, 参考信号只剩噪声), 准确率不再提升甚至略降。

输出: results/ablation_harmonics.png + results/ablation_harmonics.csv
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import Freqs, Fs, preprocess, build_reference, cca_rhos_batch, ref_whitening

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
os.makedirs(RESULTS_DIR, exist_ok=True)

H_RANGE = range(1, 11)                       # 谐波数 1~10
BANDPASS_HIGH = 90                           # 与 main.py 的带通上限一致
subject_names = [f's{i}' for i in range(1, 11)]

# 所有被试只预处理一次
data = {}
for name in subject_names:
    X, y = preprocess(os.path.join(DATA_DIR, name + '.mat'))
    data[name] = (X, y)

acc_matrix = np.zeros((len(H_RANGE), len(subject_names)))
for hi, H in enumerate(H_RANGE):
    for si, name in enumerate(subject_names):
        X, y = data[name]
        refs = [build_reference(f, Fs, X.shape[2], H) for f in Freqs]
        pre = ref_whitening(refs)                    # 参考白化量只算一次
        y_pred = np.array([int(np.argmax(cca_rhos_batch(X[i], refs, pre)))
                           for i in range(len(X))])
        acc_matrix[hi, si] = accuracy_score(y, y_pred)
    print(f"H={H:2d}: 平均 {acc_matrix[hi].mean():.2%} ± {acc_matrix[hi].std():.2%}"
          f" | s1={acc_matrix[hi, 0]:.2%} s2={acc_matrix[hi, 1]:.2%}")

mean_acc = acc_matrix.mean(axis=1)
std_acc = acc_matrix.std(axis=1)
best_H = H_RANGE[int(np.argmax(mean_acc))]

# ---- 保存 CSV ----
out_csv = os.path.join(RESULTS_DIR, 'ablation_harmonics.csv')
with open(out_csv, 'w', encoding='utf-8') as f:
    f.write("harmonics,mean_acc,std_acc,s1,s2\n")
    for hi, H in enumerate(H_RANGE):
        f.write(f"{H},{mean_acc[hi]:.4f},{std_acc[hi]:.4f},"
                f"{acc_matrix[hi, 0]:.4f},{acc_matrix[hi, 1]:.4f}\n")
print(f"\n已保存: {out_csv}")

# ---- 绘图 ----
fig, ax = plt.subplots(figsize=(9.5, 5.5))
xs = list(H_RANGE)
ax.errorbar(xs, mean_acc * 100, yerr=std_acc * 100, capsize=4,
            marker='o', color='#4C72B0', label='平均准确率 (10 被试)')
# 低信噪比被试单独看: 谐波对"难被试"的影响
ax.plot(xs, acc_matrix[:, 0] * 100, marker='s', ls='--', lw=1.2,
        color='#C44E52', alpha=0.8, label='s1 (低信噪比)')
ax.plot(xs, acc_matrix[:, 1] * 100, marker='s', ls='--', lw=1.2,
        color='#DD8452', alpha=0.8, label='s2 (低信噪比)')
ax.axvline(5, color='red', ls=':', lw=1.2, label='当前默认 H=5')
ax.set_xticks(xs)
ax.set_xlabel('谐波数 H')
ax.set_ylabel('准确率 (%)')
ax.set_title('消融实验: 谐波数对 CCA 分类准确率的影响')
ax.grid(alpha=0.3)
# 标注带通截断: 最高频率 14.75 Hz 的谐波超过 90 Hz 被滤除
h_max_visible = int(np.floor(BANDPASS_HIGH / Freqs.max()))
ax.axvspan(h_max_visible + 0.5, H_RANGE[-1] + 0.5, color='orange', alpha=0.15)
ax.text(h_max_visible + 1.2, ax.get_ylim()[0] + 6,
        f'H > {h_max_visible} 时\n高次谐波超 {BANDPASS_HIGH} Hz\n被带通滤除',
        fontsize=9, color='#B8860B')
ax.legend(loc='lower right', fontsize=9)
out_png = os.path.join(RESULTS_DIR, 'ablation_harmonics.png')
plt.savefig(out_png, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"已保存: {out_png}")
print(f"\n最优谐波数: H={best_H} (准确率 {mean_acc[np.argmax(mean_acc)]:.2%})")
