# -*- coding: utf-8 -*-
"""
各通道 SSVEP 频谱图 (EDF + MNE 加载, 时域平均 + FFT)

方法: 对每个刺激频率, 取注视该频率的 15 个 trial 时域平均 (SSVEP 相位锁定,
信噪比提高 ~√15), 再做 FFT 得到各通道幅度谱, 标注基频 f 及其谐波 2f~4f。

输出:
  - ssvep_spectrum_{subj}.png           4×3 频谱网格
  - ssvep_channel_response_{subj}.png   通道×刺激频率响应热图
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import Freqs, Fs
from mne_read_edf import load_edf_epochs_raw   # 复用 EDF/MNE 加载管线

# 中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
EDF_DIR = os.path.join(PROJECT_ROOT, 'edf_data')
os.makedirs(RESULTS_DIR, exist_ok=True)
SUBJECT = 's6'                    # 信号最好的被试 (100% 准确率)
Trial_Len, Stim_Start = 1114, 39
N_EEG = 8
HARM_TO_SHOW = 4                  # 标注到 4 次谐波


def bandpass(data, lowcut=7, highcut=90, fs=Fs, order=4):
    """零相位带通 (与 main.py 一致)"""
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, data, axis=-1)


def trial_average_spectrum(X):
    """
    X: (n_trials, n_ch, n_points) µV
    返回 (n_freq,) 频率轴, (n_ch, n_freq) 幅度谱
    """
    n_points = X.shape[2]
    freq_axis = np.fft.rfftfreq(n_points, 1 / Fs)
    avg = X.mean(axis=0)                        # (n_ch, n_points) 时域平均
    spec = np.abs(np.fft.rfft(avg, axis=1))     # (n_ch, n_freq)
    return freq_axis, spec


if __name__ == '__main__':
    edf_path = os.path.join(EDF_DIR, SUBJECT + '.edf')
    X, y = load_edf_epochs_raw(edf_path, tmin=0, tmax=(Trial_Len - Stim_Start - 1) / Fs)
    X = X * 1e6                                  # V → µV
    print(f"{SUBJECT}: {X.shape} trial 数据, 单位 µV")

    # 轻量预处理: 带通 + CAR (不标准化, 保留幅度物理意义)
    X = bandpass(X)
    X = X - X.mean(axis=1, keepdims=True)
    print("带通 7-90 Hz + CAR 完成")

    # ---- 按刺激频率分组, 各通道幅度谱 ----
    specs = {}          # f_idx -> (freq_axis, spec (8, n_freq))
    for f_idx, f in enumerate(Freqs):
        idx = np.where(y == f_idx)[0]
        specs[f_idx] = trial_average_spectrum(X[idx])

    # ---- 图 1: 4×3 频谱网格 ----
    fig, axes = plt.subplots(4, 3, figsize=(16, 13))

    # ---- 数值验证: 每个刺激频率的平均谱峰值位置 ----
    print("\n各刺激频率平均谱的峰值位置 (应精确落在刺激频率处):")
    for f_idx, f in enumerate(Freqs):
        freq_axis, spec = specs[f_idx]
        mean_spec = spec.mean(axis=0)
        peaks, _ = find_peaks(mean_spec, prominence=mean_spec.mean() * 0.5)
        top = peaks[np.argsort(mean_spec[peaks])[::-1]][:3]
        print(f"  注视 {f:5.2f} Hz → 峰值 @ "
              + ", ".join(f"{freq_axis[p]:.2f} Hz" for p in top))

    for f_idx, ax in enumerate(axes.ravel()):
        freq_axis, spec = specs[f_idx]
        f = Freqs[f_idx]

        for ch in range(N_EEG):
            ax.plot(freq_axis, spec[ch], color='#7F9FC9', lw=0.8, alpha=0.45)
        ax.plot(freq_axis, spec.mean(axis=0), color='#C44E52', lw=1.8,
                label='8 通道平均')

        # 标注基频与谐波
        for h in range(1, HARM_TO_SHOW + 1):
            ax.axvline(h * f, color='k', ls='--', lw=0.9, alpha=0.6)
            ax.text(h * f, ax.get_ylim()[1] * 0.97, f'{h}f', ha='center',
                    fontsize=8, color='k', alpha=0.7)

        ax.set_xlim(4, 80)
        ax.set_title(f'注视 {f:.2f} Hz (基频红色虚线内)', fontsize=11)
        ax.set_xlabel('频率 (Hz)')
        if f_idx % 3 == 0:
            ax.set_ylabel('幅度 (µV)')
        ax.grid(alpha=0.3)
        if f_idx == 0:
            ax.legend(loc='upper right', fontsize=8)

    fig.suptitle(f'SSVEP 频谱图 — 被试 {SUBJECT} (12 个刺激频率 × 8 通道)',
                 fontsize=14)
    plt.tight_layout()
    out1 = os.path.join(RESULTS_DIR, f'ssvep_spectrum_{SUBJECT}.png')
    plt.savefig(out1, dpi=150)
    plt.close(fig)
    print(f"已保存: {out1}")

    # ---- 图 2: 通道×刺激频率 基频响应热图 ----
    resp = np.zeros((len(Freqs), N_EEG))         # (12, 8)
    for f_idx, f in enumerate(Freqs):
        freq_axis, spec = specs[f_idx]
        # 在基频 f 附近 ±0.15 Hz 内取最大幅度 (避免频率分辨率边界误差)
        band = np.abs(freq_axis - f) <= 0.15
        resp[f_idx] = spec[:, band].max(axis=1)

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(resp, aspect='auto', cmap='viridis')
    ax.set_xticks(range(N_EEG))
    ax.set_xticklabels([f'EEG{i + 1}' for i in range(N_EEG)])
    ax.set_yticks(range(len(Freqs)))
    ax.set_yticklabels([f'{f:.2f} Hz' for f in Freqs])
    ax.set_xlabel('通道')
    ax.set_ylabel('刺激频率')
    ax.set_title(f'各通道在刺激基频处的幅度 (被试 {SUBJECT}) — 对角线应为最亮')
    fig.colorbar(im, ax=ax, label='幅度 (µV)')
    plt.tight_layout()
    out2 = os.path.join(RESULTS_DIR, f'ssvep_channel_response_{SUBJECT}.png')
    plt.savefig(out2, dpi=150)
    plt.close(fig)
    print(f"已保存: {out2}")
