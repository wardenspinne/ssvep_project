# -*- coding: utf-8 -*-
"""
SSVEP 脑电数据处理：预处理 + 标准 CCA 分类

数据: data/s1.mat, 维度 (目标编号, 通道, 时间点, 试验次数)
方法: 带通滤波 → CAR 重参考 → 标准化 → CCA(与 12 个频率的谐波参考信号)
"""
import os
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.linalg import sqrtm, inv
from sklearn.cross_decomposition import CCA
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# matplotlib 中文显示（Windows 常见中文字体）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 参数 ====================
Fs = 256                 # 采样率 (Hz)
Trial_Len = 1114         # 每个 trial 总采样点数
Stim_Start = 39          # 刺激起始点（去掉刺激前的瞬态段）
Freqs = np.array([9.25, 11.25, 13.25, 9.75, 11.75, 13.75,
                  10.25, 12.25, 14.25, 10.75, 12.75, 14.75])
N_Classes = len(Freqs)   # 12 个目标频率
N_Channels = 8           # 通道数
Harmonics = 5            # 参考信号谐波数
Fb_bands = 5             # FBCCA 滤波组数（阶段 3 用）

print(f"刺激频率列表：{Freqs} Hz")
print(f"每个 trial 时长：{Trial_Len/Fs:.2f} 秒")


# ==================== 预处理 ====================
def bandpass_filter(data, lowcut=7, highcut=90, fs=Fs, order=4):
    """零相位带通滤波（沿时间轴）"""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data, axis=-1)


def preprocess(data_path):
    """
    加载并预处理单个被试数据。
    返回 X (n_trials, 通道, 时间) 和 y (类别标签 0~11)
    """
    mat = sio.loadmat(data_path)
    eeg_data = mat['eeg']   # (目标编号, 通道, 时间点, 试验次数)
    print(f"  原始数据形状: {eeg_data.shape}")

    n_trials_per_class = eeg_data.shape[3]
    X_all, y_all = [], []
    for class_idx in range(N_Classes):
        for trial_idx in range(n_trials_per_class):
            trial_data = eeg_data[class_idx, :, Stim_Start:, trial_idx]
            X_all.append(trial_data)
            y_all.append(class_idx)
    X_all = np.array(X_all)     # (n_total, 8, n_samples)
    y_all = np.array(y_all)

    X_filtered = np.array([bandpass_filter(trial) for trial in X_all])  # 带通 7-90 Hz
    X_car = X_filtered - np.mean(X_filtered, axis=1, keepdims=True)     # CAR 重参考
    X_norm = (X_car - np.mean(X_car, axis=-1, keepdims=True)) / \
             np.std(X_car, axis=-1, keepdims=True)                      # 逐 trial 标准化
    print(f"  重组后 trial 数: {X_all.shape[0]}, 通道: {X_all.shape[1]}, 采样点: {X_all.shape[2]}")
    return X_norm, y_all


# ==================== 参考信号 ====================
def build_reference(freq, fs, n_samples, harmonics=5):
    """
    为单个频率构建正弦/余弦谐波参考信号。
    返回形状: (2*harmonics, n_samples)
    """
    t = np.arange(n_samples) / fs
    ref = []
    for h in range(1, harmonics + 1):
        ref.append(np.sin(2 * np.pi * h * freq * t))
        ref.append(np.cos(2 * np.pi * h * freq * t))
    return np.array(ref)


# ==================== CCA ====================
def cca_similarity(X, Y, method='fast'):
    """
    计算 trial X 与参考信号 Y 的第一典型相关系数 rho。
    X: (通道, 时间), Y: (2*harmonics, 时间)

    method='fast'    协方差矩阵解析解（与 sklearn 等价，速度快一个量级）
    method='sklearn' 用 sklearn 实现（仅用于交叉验证）
    """
    if method == 'sklearn':
        cca = CCA(n_components=1)
        cca.fit(X.T, Y.T)                    # sklearn 要求 (样本, 特征)，故转置
        x_c, y_c = cca.transform(X.T, Y.T)
        return np.corrcoef(x_c[:, 0], y_c[:, 0])[0, 1]

    # 解析解: rho = max 奇异值 of Sxx^(-1/2) @ Sxy @ Syy^(-1/2)
    Xc = X - X.mean(axis=-1, keepdims=True)
    Yc = Y - Y.mean(axis=-1, keepdims=True)
    Sxx = Xc @ Xc.T
    Syy = Yc @ Yc.T
    Sxy = Xc @ Yc.T
    M = _inv_sqrtm(Sxx) @ Sxy @ _inv_sqrtm(Syy)
    return np.linalg.svd(M, compute_uv=False)[0]


def _inv_sqrtm(A):
    """计算 A^(-1/2)，用伪逆处理奇异矩阵（子带信号能量过低时可能出现）"""
    return np.linalg.pinv(sqrtm(A))


def ref_whitening(refs):
    """
    预计算参考信号的白化量 (中心化后的 Y 与 Syy^(-1/2))，供多个 trial 复用。
    refs: (n_refs, 2*harmonics, 时间) → (Yc, Ly)
    """
    Ys = np.asarray(refs)
    Yc = Ys - Ys.mean(axis=-1, keepdims=True)
    Syy = np.einsum('jik,jlk->jil', Yc, Yc)                    # (n_refs, 2H, 2H)
    Ly = np.stack([_inv_sqrtm(S) for S in Syy])                # (n_refs, 2H, 2H)
    return Yc, Ly


def cca_rhos_batch(X, refs, pre=None):
    """
    批量计算 trial X 与所有参考信号的第一典型相关系数（向量化）。
    X: (通道, 时间), refs: (n_refs, 2*harmonics, 时间) 或预计算量 pre=(Yc, Ly)
    返回: (n_refs,) 各元素为 X 与对应参考的第一典型相关系数
    """
    if pre is None:
        Yc, Ly = ref_whitening(refs)
    else:
        Yc, Ly = pre

    Xc = X - X.mean(axis=-1, keepdims=True)
    Sxx = Xc @ Xc.T                    # (ch, ch)
    Lx = _inv_sqrtm(Sxx)               # Sxx^(-1/2)
    Sxy = np.einsum('in,jkn->jik', Xc, Yc)                    # (n_refs, ch, 2H)

    M = Lx[None, :, :] @ Sxy @ Ly                             # (n_refs, ch, 2H)
    return np.linalg.svd(M, compute_uv=False)[:, 0]           # 最大奇异值 = rho


def classify_trial(X_trial, ref_signals):
    """遍历 12 个频率的参考信号做 CCA，返回相关系数最大者的索引 (0~11)"""
    rhos = cca_rhos_batch(X_trial, ref_signals)
    return int(np.argmax(rhos))


def evaluate_cca(X, y, ref_signals, subject_name=''):
    """对整个被试做 CCA 预测，返回 (准确率, 预测标签)"""
    y_pred = np.array([classify_trial(X[i], ref_signals) for i in range(len(X))])
    acc = accuracy_score(y, y_pred)
    print(f"  CCA 准确率 ({subject_name}): {acc:.2%}  ({int(acc*len(y))}/{len(y)})")
    return acc, y_pred


# ==================== FBCCA ====================
FB_BANDS = [(8, 88), (16, 88), (24, 88), (32, 88), (40, 88)]   # 5 个子带

def fb_weight(k, a=1.25, b=0.25):
    """FBCCA 子带权重 w(k) = k^(-a) + b，k 为子带编号 (从 1 开始)"""
    return k ** (-a) + b


def apply_filter_bank(X, bands=FB_BANDS, fs=Fs):
    """把每个 trial 分解为多个子带信号: (n_trials, n_bands, ch, time)"""
    X_bands = np.zeros((X.shape[0], len(bands), X.shape[1], X.shape[2]))
    for b_idx, (lo, hi) in enumerate(bands):
        X_bands[:, b_idx] = bandpass_filter(X, lowcut=lo, highcut=hi)
    return X_bands


def evaluate_fbcca(X, y, ref_signals, subject_name=''):
    """滤波组 CCA: 各子带 CCA 加权求和后取最大者，返回 (准确率, 预测标签)"""
    X_bands = apply_filter_bank(X)                 # (n, n_bands, ch, time)
    y_pred = []
    for i in range(len(X)):
        rho_sum = np.zeros(len(ref_signals))
        for k in range(len(FB_BANDS)):
            rho_sum += fb_weight(k + 1) * cca_rhos_batch(X_bands[i, k], ref_signals)
        y_pred.append(int(np.argmax(rho_sum)))
    y_pred = np.array(y_pred)
    acc = accuracy_score(y, y_pred)
    print(f"  FBCCA 准确率 ({subject_name}): {acc:.2%}  ({int(acc*len(y))}/{len(y)})")
    return acc, y_pred


# ==================== 主流程 ====================
if __name__ == '__main__':
    # ---- 数据预处理 ----
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
    os.makedirs(RESULTS_DIR, exist_ok=True)
    data_path = os.path.join(PROJECT_ROOT, 'data', 's1.mat')
    print("加载 s1：")
    X, y = preprocess(data_path)

    # ---- 参考信号 ----
    ref_signals = [build_reference(f, Fs, X.shape[2], Harmonics) for f in Freqs]
    print("参考信号构建完成。")

    # ---- 快速 CCA 与 sklearn 一致性验证（前 20 个 trial 对 9.25Hz）----
    rho_fast = [cca_rhos_batch(X[i], ref_signals)[0] for i in range(20)]
    rho_skl = [cca_similarity(X[i], ref_signals[0], 'sklearn') for i in range(20)]
    print("\n方法一致性验证 (前 20 trial vs 9.25Hz 参考):")
    print(f"  批量 CCA 与 sklearn 相关系数最大差异: {np.max(np.abs(np.array(rho_fast) - np.array(rho_skl))):.2e}")

    # ---- CCA 分类 ----
    acc, y_pred = evaluate_cca(X, y, ref_signals, subject_name='s1')

    # ---- 混淆矩阵 ----
    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(cm, display_labels=[f"{f:.2f}Hz" for f in Freqs])
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'CCA 混淆矩阵 (s1, 准确率 {acc:.2%})')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'cca_confusion_s1.png'), dpi=150)
    plt.close(fig)
    print(f"混淆矩阵已保存: {os.path.join(RESULTS_DIR, 'cca_confusion_s1.png')}")
