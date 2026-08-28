# -*- coding: utf-8 -*-
"""SSVEP 核心算法的单元测试

运行: python -m pytest tests -v
"""
import numpy as np

from main import (Freqs, Fs, Harmonics, build_reference, cca_rhos_batch,
                  cca_similarity, apply_filter_bank, FB_BANDS, fb_weight)

N = 1075
rng = np.random.default_rng(42)


def make_synthetic_trial(freq, harmonics=Harmonics, noise=0.1):
    """生成 8 通道合成 SSVEP 信号 (基频 + 谐波衰减 + 高斯噪声)"""
    t = np.arange(N) / Fs
    X = np.zeros((8, N))
    for h in range(1, harmonics + 1):
        amp = 1.0 / h                       # 谐波幅度随阶数衰减
        for ch in range(8):
            X[ch] += amp * np.sin(2 * np.pi * h * freq * t + ch * 0.3)
    X += noise * rng.standard_normal(X.shape)
    return (X - X.mean(axis=-1, keepdims=True)) / X.std(axis=-1, keepdims=True)


def test_cca_matches_sklearn():
    """批量 CCA 与 sklearn 参考实现一致 (允许 1e-3 数值误差)。

    合成信号相关性接近 1 时两种实现的数值条件数会放大差异
    (真实数据下差异 ~1e-6), 故容差取 1e-3。
    """
    refs = [build_reference(f, Fs, N, Harmonics) for f in Freqs]
    for i in range(5):
        X = make_synthetic_trial(Freqs[i % len(Freqs)])
        rho_batch = cca_rhos_batch(X, refs)[0]                 # vs 9.25 Hz 参考
        rho_skl = cca_similarity(X, refs[0], method='sklearn')
        assert abs(rho_batch - rho_skl) < 1e-3


def test_cca_classifies_synthetic():
    """纯净信号下标准 CCA 应正确识别所有 12 个刺激频率"""
    refs = [build_reference(f, Fs, N, Harmonics) for f in Freqs]
    for f_idx, f in enumerate(Freqs):
        X = make_synthetic_trial(f, noise=0.2)
        pred = int(np.argmax(cca_rhos_batch(X, refs)))
        assert pred == f_idx, f"{f:.2f} Hz 被误判为 {Freqs[pred]:.2f} Hz"


def test_fbcca_classifies_synthetic():
    """纯净信号下 FBCCA 应正确识别所有 12 个刺激频率"""
    refs = [build_reference(f, Fs, N, Harmonics) for f in Freqs]
    for f_idx, f in enumerate(Freqs):
        X = make_synthetic_trial(f, noise=0.2)
        X_band = apply_filter_bank(X[None, :, :])[0]           # (n_bands, ch, n)
        rho_sum = np.zeros(len(Freqs))
        for k in range(len(FB_BANDS)):
            rho_sum += fb_weight(k + 1) * cca_rhos_batch(X_band[k], refs)
        pred = int(np.argmax(rho_sum))
        assert pred == f_idx, f"{f:.2f} Hz 被误判为 {Freqs[pred]:.2f} Hz"


def test_reference_structure():
    """参考信号形状正确, 各谐波分量能量一致"""
    refs = [build_reference(f, Fs, N, Harmonics) for f in Freqs]
    assert len(refs) == len(Freqs)
    Y = refs[0]
    assert Y.shape == (2 * Harmonics, N)
    energies = np.sqrt((Y ** 2).sum(axis=1) / N)               # 各分量 RMS
    assert np.allclose(energies, energies[0], atol=0.05)       # sin/cos 能量应一致
