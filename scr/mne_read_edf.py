# -*- coding: utf-8 -*-
"""
用 MNE 读取 EDF 数据并复现 main.py 的完整流程 (预处理 + CCA 分类)。
双重验证 EDF 往返转换:
  1) 原始值往返校验: MNE 读出的数据 vs .mat 原始数据逐点对比 (s1)
  2) 分类准确率: 10 被试 MNE 管线 vs .mat 管线对比
"""
import os
import sys
import numpy as np
import scipy.io as sio
import mne

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import Freqs, Fs, Harmonics, build_reference, evaluate_cca

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDF_DIR = os.path.join(PROJECT_ROOT, 'edf_data')
MAT_DIR = os.path.join(PROJECT_ROOT, 'data')
STIM_NAME = 'STI014'
N_EEG = 8
Trial_Len = 1114
Stim_Start = 39


def load_edf_epochs_raw(edf_path, tmin, tmax):
    """
    读取 EDF → 提取事件 → 切分 epoch。
    返回 (epochs 数据 (180, 8, n), 类别标签 (0~11))
    """
    raw = mne.io.read_raw_edf(edf_path, preload=True)
    raw.set_channel_types({STIM_NAME: 'stim'})       # EDF 读回后刺激通道类型需手动指定
    # EDF int16 量化会让 stim 值变成 0.9999/2.9999 等, find_events 内部 astype(int) 截断
    # 会导致事件编码偏移/丢失, 因此四舍五入取整 (stim 通道本来就是整数语义)
    raw = raw.apply_function(lambda x: np.rint(x), picks=STIM_NAME)
    events = mne.find_events(raw, stim_channel=STIM_NAME)
    event_id = {str(i + 1): i + 1 for i in range(12)}  # 事件值 = 类别号 1~12
    epochs = mne.Epochs(raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
                        baseline=None, preload=True, picks='eeg')   # 只取 EEG 通道
    labels = epochs.events[:, 2] - 1                 # 0~11
    return epochs.get_data(), labels                 # 单位: V (MNE 内部)


def preprocess_mne(X):
    """MNE 管线预处理: IIR Butterworth 带通 → CAR → 逐 trial 标准化"""
    info = mne.create_info([f'EEG{i + 1}' for i in range(N_EEG)], Fs, 'eeg')
    epochs = mne.EpochsArray(X, info)
    epochs.filter(l_freq=7, h_freq=90, method='iir',
                  iir_params=dict(order=4, ftype='butter'))   # 尽量贴近 scipy butter+filtfilt
    Xf = epochs.get_data()
    Xf = Xf - Xf.mean(axis=1, keepdims=True)                  # CAR
    Xf = (Xf - Xf.mean(axis=-1, keepdims=True)) / \
         Xf.std(axis=-1, keepdims=True)                       # 标准化
    return Xf


if __name__ == '__main__':
    # ---- 1) 原始值往返校验 (s1, 完整 1114 点) ----
    name = 's1'
    X_full, _ = load_edf_epochs_raw(os.path.join(EDF_DIR, name + '.edf'),
                                    tmin=-Stim_Start / Fs,
                                    tmax=(Trial_Len - Stim_Start - 1) / Fs)
    X_full = X_full * 1e6                    # MNE 内部单位 V → µV, 与 .mat 对齐
    mat = sio.loadmat(os.path.join(MAT_DIR, name + '.mat'))
    eeg = mat['eeg']                             # (12, 8, 1114, 15)
    X_mat = np.stack([eeg[c, :, :, t] for c in range(12) for t in range(15)])
    diff = np.abs(X_full - X_mat)
    print("=" * 50)
    print("1) 原始值往返校验 (EDF 读回 vs .mat)")
    print("=" * 50)
    print(f"  MNE epoch 形状: {X_full.shape}, .mat 形状: {X_mat.shape}")
    print(f"  max|Δ| = {diff.max():.5g}   (数据量级 max|X| = {np.abs(X_mat).max():.5g})")
    print(f"  相对误差 = {diff.max() / np.abs(X_mat).max():.4%}  (int16 量化误差, 极小)")

    # ---- 2) 分类准确率对比 (10 被试) ----
    print("\n" + "=" * 50)
    print("2) MNE 管线 vs .mat 管线 分类准确率")
    print("=" * 50)
    acc_mne = []
    for i in range(1, 11):
        subj = f's{i}'
        X, y = load_edf_epochs_raw(os.path.join(EDF_DIR, subj + '.edf'),
                                   tmin=0, tmax=(Trial_Len - Stim_Start - 1) / Fs)
        Xp = preprocess_mne(X)
        refs = [build_reference(f, Fs, Xp.shape[2], Harmonics) for f in Freqs]
        acc, _ = evaluate_cca(Xp, y, refs, subject_name=f'{subj} (EDF/MNE)')
        acc_mne.append(acc)

    acc_mne = np.array(acc_mne)
    print(f"\nMNE 管线平均准确率: {acc_mne.mean():.2%} ± {acc_mne.std():.2%}")
    print(f"对比 .mat 管线平均准确率: 93.50% ± 11.14% (evaluate_all.py 结果)")
    print(f"差异: {abs(acc_mne.mean() - 0.9350):.2%}")
