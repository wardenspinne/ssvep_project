# -*- coding: utf-8 -*-
"""
对比标准 CCA 与 FBCCA 在全部 10 个被试上的准确率。
输出: 控制台对比表 + 分组柱状图 (cca_vs_fbcca.png) + CSV (cca_vs_fbcca.csv)
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import (Freqs, Fs, Harmonics, preprocess, build_reference,
                  evaluate_cca, evaluate_fbcca)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUT_CSV = os.path.join(RESULTS_DIR, 'cca_vs_fbcca.csv')
OUT_PNG = os.path.join(RESULTS_DIR, 'cca_vs_fbcca.png')
os.makedirs(RESULTS_DIR, exist_ok=True)

subject_names = [f's{i}' for i in range(1, 11)]
acc_cca, acc_fbcca = [], []

for name in subject_names:
    path = os.path.join(DATA_DIR, name + '.mat')
    print(f"\n[加载] {name}")
    X, y = preprocess(path)
    ref_signals = [build_reference(f, Fs, X.shape[2], Harmonics) for f in Freqs]
    a1, _ = evaluate_cca(X, y, ref_signals, subject_name=name)
    a2, _ = evaluate_fbcca(X, y, ref_signals, subject_name=name)
    acc_cca.append(a1)
    acc_fbcca.append(a2)

acc_cca = np.array(acc_cca)
acc_fbcca = np.array(acc_fbcca)

# ---- 汇总 ----
print("\n" + "=" * 46)
print("CCA vs FBCCA 结果对比")
print("=" * 46)
print(f"{'被试':<6}{'CCA':>12}{'FBCCA':>12}{'差值':>10}")
for name, a, b in zip(subject_names, acc_cca, acc_fbcca):
    print(f"{name:<6}{a:>11.2%}{b:>11.2%}{b - a:>+9.2%}")
print(f"{'平均':<6}{acc_cca.mean():>11.2%}{acc_fbcca.mean():>11.2%}"
      f"{acc_fbcca.mean() - acc_cca.mean():>+9.2%}")
print(f"标准差: CCA {acc_cca.std():.2%} | FBCCA {acc_fbcca.std():.2%}")

# ---- 保存 CSV ----
with open(OUT_CSV, 'w', encoding='utf-8') as f:
    f.write("subject,cca,fbcca\n")
    for name, a, b in zip(subject_names, acc_cca, acc_fbcca):
        f.write(f"{name},{a:.4f},{b:.4f}\n")
    f.write(f"mean,{acc_cca.mean():.4f},{acc_fbcca.mean():.4f}\n")
print(f"\n已保存: {OUT_CSV}")

# ---- 分组柱状图 ----
x = np.arange(len(subject_names))
w = 0.38
fig, ax = plt.subplots(figsize=(10, 5.5))
b1 = ax.bar(x - w / 2, acc_cca * 100, w, label='CCA', color='#4C72B0', alpha=0.85)
b2 = ax.bar(x + w / 2, acc_fbcca * 100, w, label='FBCCA', color='#DD8452', alpha=0.85)
ax.axhline(acc_cca.mean() * 100, color='#4C72B0', linestyle='--')
ax.axhline(acc_fbcca.mean() * 100, color='#DD8452', linestyle='--')
ax.set_xticks(x)
ax.set_xticklabels(subject_names)
ax.set_ylim(0, 110)
ax.set_ylabel('准确率 (%)')
ax.set_title('标准 CCA vs FBCCA 准确率对比 (10 被试)')
ax.legend()
for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
            f'{bar.get_height():.0f}', ha='center', fontsize=7)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
plt.close(fig)
print(f"已保存: {OUT_PNG}")
