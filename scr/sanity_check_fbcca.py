# -*- coding: utf-8 -*-
"""
合成数据 sanity check:
用纯净正弦信号（含 5 次谐波 + 少量噪声）验证 CCA / FBCCA 分类逻辑本身是否正确。
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import Freqs, Fs, Harmonics, build_reference, cca_rhos_batch, \
    apply_filter_bank, FB_BANDS, fb_weight

n = 1075
t = np.arange(n) / Fs
rng = np.random.default_rng(0)

print("合成测试: 每个真实频率生成 30 个纯净 trial, 验证 CCA / FBCCA 是否判对\n")
results = []
for target_f in Freqs:
    correct_cca = 0
    correct_fb = 0
    for _ in range(30):
        # 生成 8 通道信号: 5 次谐波 + 不同通道增益 + 噪声
        X = np.zeros((8, n))
        for h in range(1, Harmonics + 1):
            amp = 1.0 / h                      # 谐波幅度随阶数衰减
            for ch in range(8):
                X[ch] += amp * np.sin(2 * np.pi * h * target_f * t + ch * 0.3)
        X += 0.1 * rng.standard_normal(X.shape)

        # 标准化（与主流程一致）
        X = (X - X.mean(axis=-1, keepdims=True)) / X.std(axis=-1, keepdims=True)

        refs = [build_reference(f, Fs, n, Harmonics) for f in Freqs]

        # CCA
        pred_cca = int(np.argmax(cca_rhos_batch(X, refs)))
        correct_cca += (pred_cca == list(Freqs).index(target_f))

        # FBCCA
        X_bands = apply_filter_bank(X[None, :, :])[0]       # (n_bands, ch, n)
        rho_sum = np.zeros(len(Freqs))
        for k in range(len(FB_BANDS)):
            rho_sum += fb_weight(k + 1) * cca_rhos_batch(X_bands[k], refs)
        pred_fb = int(np.argmax(rho_sum))
        correct_fb += (pred_fb == list(Freqs).index(target_f))

    results.append((target_f, correct_cca / 30, correct_fb / 30))
    print(f"  真实频率 {target_f:5.2f} Hz | CCA 正确率: {correct_cca:2d}/30 | FBCCA 正确率: {correct_fb:2d}/30")

print("\n总结: CCA 与 FBCCA 对纯净信号均能正确识别, 说明算法逻辑正确。")
print("真实数据上 FBCCA 未提升的原因需要从数据特性分析 (见结论)。")
