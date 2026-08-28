# -*- coding: utf-8 -*-
"""
将 data/*.mat (SSVEP 分段数据) 转换为标准 EDF 连续记录。

转换规则:
  - 每个被试的 180 个 trial (12 类 × 15 次) 按 (类别, 试验) 顺序拼接成连续记录
  - 每个 trial 保留完整的 1114 点 (含刺激前 39 点基线)
  - 新增 STI014 刺激通道: 在每次刺激起点 (trial 起点 + 39) 处打值 = 类别号 (1~12)
输出: edf_data/s1.edf ~ s10.edf
"""
import os
import numpy as np
import scipy.io as sio
import mne

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUT_DIR = os.path.join(PROJECT_ROOT, 'edf_data')
Fs = 256
Trial_Len = 1114
Stim_Start = 39
N_Classes = 12
N_Trials_per_class = 15
N_Channels = 8

os.makedirs(OUT_DIR, exist_ok=True)

CH_NAMES = [f'EEG{i + 1}' for i in range(N_Channels)]
STIM_NAME = 'STI014'


def convert_subject(subject_name):
    path = os.path.join(DATA_DIR, subject_name + '.mat')
    mat = sio.loadmat(path)
    eeg = mat['eeg']                       # (12, 8, 1114, 15)

    n_total = N_Classes * N_Trials_per_class          # 180
    n_samples_total = n_total * Trial_Len             # 200520
    data = np.zeros((N_Channels + 1, n_samples_total), dtype=float)

    for k in range(n_total):
        class_idx = k // N_Trials_per_class
        trial_idx = k % N_Trials_per_class
        start = k * Trial_Len
        data[:N_Channels, start:start + Trial_Len] = eeg[class_idx, :, :, trial_idx]
        data[N_Channels, start + Stim_Start] = class_idx + 1   # 刺激起点脉冲

    # 重要: MNE RawArray 的 EEG 数据内部单位是 V，而 .mat 数据是 µV。
    # 不除以 1e6 的话，导出 EDF(µV) 时会乘 1e6，physical range 超出 EDF 的 8 字符限制。
    data[:N_Channels] /= 1e6     # µV → V
    # stim 通道保持 1~12，不做单位缩放


    ch_types = ['eeg'] * N_Channels + ['stim']
    info = mne.create_info(CH_NAMES + [STIM_NAME], Fs, ch_types)
    raw = mne.io.RawArray(data, info)

    out_path = os.path.join(OUT_DIR, subject_name + '.edf')
    mne.export.export_raw(out_path, raw, fmt='edf', overwrite=True)
    print(f"[完成] {subject_name}: {n_total} trial, 连续 {n_samples_total / Fs:.0f}s "
          f"→ {out_path}")


if __name__ == '__main__':
    for i in range(1, 11):
        convert_subject(f's{i}')
    print(f"\n全部转换完成 → {OUT_DIR}")
