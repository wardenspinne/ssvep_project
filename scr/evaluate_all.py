# -*- coding: utf-8 -*-
"""
在全部 10 个被试上评估标准 CCA。
输出: 控制台表格 + 柱状图 (acc_per_subject.png) + CSV (all_subjects_cca.csv)
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import Freqs, Fs, Harmonics, preprocess, build_reference, evaluate_cca

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUT_CSV = os.path.join(RESULTS_DIR, 'all_subjects_cca.csv')
OUT_PNG = os.path.join(RESULTS_DIR, 'acc_per_subject.png')
os.makedirs(RESULTS_DIR, exist_ok=True)

subject_names = [f's{i}' for i in range(1, 11)]
accs = []

for name in subject_names:
    path = os.path.join(DATA_DIR, name + '.mat')
    print(f"\n[加载] {name}")
    X, y = preprocess(path)
    ref_signals = [build_reference(f, Fs, X.shape[2], Harmonics) for f in Freqs]
    acc, _ = evaluate_cca(X, y, ref_signals, subject_name=name)
    accs.append(acc)

accs = np.array(accs)
mean_acc, std_acc = accs.mean(), accs.std()

# ---- 汇总 ----
print("\n" + "=" * 42)
print("10 被试标准 CCA 结果汇总")
print("=" * 42)
for name, a in zip(subject_names, accs):
    print(f"  {name}: {a:.2%}")
print(f"  平均: {mean_acc:.2%} ± {std_acc:.2%}")

# ---- 保存 CSV ----
with open(OUT_CSV, 'w', encoding='utf-8') as f:
    f.write("subject,accuracy\n")
    for name, a in zip(subject_names, accs):
        f.write(f"{name},{a:.4f}\n")
    f.write(f"mean,{mean_acc:.4f}\n")
    f.write(f"std,{std_acc:.4f}\n")
print(f"\n已保存: {OUT_CSV}")

# ---- 柱状图 ----
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(subject_names, accs * 100, color='#4C72B0', alpha=0.85)
ax.axhline(mean_acc * 100, color='r', linestyle='--', label=f'平均 {mean_acc:.2%}')
ax.set_ylim(0, 105)
ax.set_ylabel('准确率 (%)')
ax.set_title('10 被试标准 CCA 分类准确率')
ax.legend()
for b, a in zip(bars, accs):
    ax.text(b.get_x() + b.get_width() / 2, a * 100 + 1.5,
            f'{a:.1%}', ha='center', fontsize=8)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
plt.close(fig)
print(f"已保存: {OUT_PNG}")
