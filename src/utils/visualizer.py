import numpy as np
import matplotlib
matplotlib.use('Agg') # 彻底根除多线程 GUI 崩溃
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec
import matplotlib as mpl
import scipy.signal as signal 
from scipy.ndimage import gaussian_filter1d 
from scipy.signal import find_peaks
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

def set_sci_style():
    """采用顶刊级别的字体和线宽设置"""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 12,
        "figure.dpi": 300, "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
        "axes.linewidth": 1.0, "lines.linewidth": 1.2
    })

class InterpretabilityVisualizer:
    def __init__(self, channel_names=['Left Profile', 'Right Profile', 'Cross Level', 'Twist'], velocity_kmh=250):
        set_sci_style()
        self.channel_names = channel_names
        self.colors = ['#3C5488', '#4DBBD5', '#00A087', '#F39B7F'] 
        self.pred_color = '#E64B35' 
        self.v_ms = velocity_kmh / 3.6 

    # ==========================================
    # 图 1：时空因果溯源联动图 
    # ==========================================
    # ==========================================
    # 图 1：时空因果溯源联动图 
    # ==========================================
    def plot_causal_alignment(self, distance, inputs, dyn_weights, y_true, y_pred, highlight_idx=None, save_path=None):
        fig = plt.figure(figsize=(10, 8.5))
        try:
            gs = gridspec.GridSpec(3, 1, height_ratios=[1.2, 0.8, 1.2]) 
            ax0 = fig.add_subplot(gs[0])
            ax1 = fig.add_subplot(gs[1], sharex=ax0)
            ax2 = fig.add_subplot(gs[2], sharex=ax0)
            
            # Panel A
            for i in range(inputs.shape[0]):
                ax0.plot(distance, inputs[i], color=self.colors[i], label=self.channel_names[i], 
                         linewidth=1.5, alpha=0.85)
                
            ax0.set_ylabel('Track Geometry\nIrregularity (mm)', fontweight='bold')
            ax0.set_title('(a) Multi-channel Track Geometry Excitations (Uniform Scale)', fontweight='bold', loc='left')
            ax0.legend(loc='upper right', ncol=4, framealpha=0.9)
            plt.setp(ax0.get_xticklabels(), visible=False)
            
            # ---- (此处应有你剩余的 Panel B 和 Panel C 绘图代码) ----
            
            # 补全图表保存逻辑
            fig.tight_layout()
            if save_path: 
                plt.savefig(save_path, bbox_inches='tight')
                
        finally:
            # 无论是否发生异常，强制清空并关闭当前的 Figure 句柄！
            fig.clf()
            plt.close(fig)
        
        # ==========================================
    # 图 2：伪波特图 (频响传递函数) - 均匀线性波长 & S-G 丝滑滤波版
    # ==========================================
    def plot_pseudo_bode(self, freqs, amplitudes, phases, save_path=None):
        from scipy.interpolate import interp1d
        from scipy.signal import savgol_filter
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
        
        # 1. 提取工程有效物理频段 (避开 0 频，截取波长 65m ~ 1.5m)
        valid = (freqs >= 1/65.0) & (freqs <= 1/1.5)
        f_valid = freqs[valid]
        wl_raw = 1.0 / f_valid
        
        # 2. 构建绝对均匀的波长网格 (Linear Uniform Grid)
        # 从 60m 到 2m，切分 500 个点，保证极高分辨率
        wl_uniform = np.linspace(60.0, 2.0, 500)
        
        # 必须保证插值时 X 轴单调递增，所以对 wl_raw 进行翻转排序
        sort_idx = np.argsort(wl_raw)
        wl_sorted = wl_raw[sort_idx]
        
        for i in range(len(amplitudes)):
            amp_raw = amplitudes[i][valid][sort_idx]
            phase_raw = phases[i][valid][sort_idx]
            
            # 3. 三次样条插值：将非均匀的 FFT 结果映射到绝对均匀的波长轴上
            f_amp = interp1d(wl_sorted, amp_raw, kind='cubic', fill_value="extrapolate")
            f_phase = interp1d(wl_sorted, phase_raw, kind='cubic', fill_value="extrapolate")
            
            amp_interp = f_amp(wl_uniform)
            phase_interp = f_phase(wl_uniform)
            
            # 4. 【核心平滑】：Savitzky-Golay 滤波器
            # window_length=31 (窗口宽度), polyorder=3 (三次多项式拟合)
            # 这样可以在完美滤除锯齿毛刺的同时，死死保住真实共振峰的尖端高度！
            amp_smooth = savgol_filter(amp_interp, window_length=31, polyorder=3)
            # 🚀 物理边界捍卫：S-G滤波会引起下冲，必须硬截断保证幅值恒为非负物理量！
            amp_smooth = np.clip(amp_smooth, a_min=0.0, a_max=None)
            phase_smooth = savgol_filter(phase_interp, window_length=31, polyorder=3)
            
            # 绘制丝滑后的曲线
            ax1.plot(wl_uniform, amp_smooth, color=self.colors[i], lw=2.0, label=self.channel_names[i])
            ax2.plot(wl_uniform, phase_smooth, color=self.colors[i], lw=2.0, linestyle='-.')
            
        ax1.set_ylabel('Learned Amp $|H(\lambda)|$', fontweight='bold')
        ax1.set_title('(b) Data-Driven Spectral Transfer Dynamics (Uniform Wavelength Space)', fontweight='bold', loc='left')
        ax1.legend(loc='upper left', framealpha=0.9, ncol=2)
        ax1.grid(True, which='major', axis='x', linestyle='--', alpha=0.5)
        
        # ==========================================
        # 5. SCI 顶级坐标系刻度优化 (均匀分布)
        # ==========================================
        ax2.set_xlabel('Track Irregularity Spatial Wavelength $\lambda$ (m) [Uniform Linear Scale]', fontweight='bold')
        ax2.set_ylabel('Learned Phase $\phi(\lambda)$ (rad)', fontweight='bold')
        
        # 采用线性轴，并且反转 X 轴 (长波 60m 在左，短波 2m 在右)
        ax2.set_xscale('linear')
        ax2.set_xlim(60, 2)
        
        # 强行指定绝对等间距的横坐标刻度，并加上 5m 和 2m 的细分标注
        major_ticks = np.arange(60, 0, -10) # [60, 50, 40, 30, 20, 10]
        custom_ticks = list(major_ticks) + [5, 2]
        
        ax2.set_xticks(custom_ticks)
        ax2.set_xticklabels([f"{t}m" for t in custom_ticks], fontweight='bold')
        ax2.grid(True, which='major', axis='x', linestyle='--', alpha=0.5)
        
        fig.align_ylabels([ax1, ax2])
        fig.tight_layout()
        if save_path: plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig)

    # ==========================================
    # 图 3：几何到响应的 QKV 注意力矩阵可视化
    # ==========================================
    # ==========================================
    # 图 3：几何到响应的 QKV 注意力矩阵可视化
    # ==========================================
    def plot_attention_map(self, attn_matrix, distance_window, save_path=None, **kwargs):
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        try:
            # -----------------------------------------------------
            # 【修改点 2】采用浅蓝系底色 + 高对比度动态截断
            # -----------------------------------------------------
            vmax_val = np.percentile(attn_matrix, 98) if np.max(attn_matrix) > 0 else 1.0
            
            im = ax.imshow(attn_matrix, cmap='Blues', origin='lower', 
                           extent=[distance_window[0], distance_window[-1], distance_window[0], distance_window[-1]],
                           aspect='auto', interpolation='nearest', 
                           vmin=0, vmax=vmax_val) 
            
            cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
            cbar.set_label('Internal Attribution Score (Self-Attention)', fontweight='bold', fontsize=10)
            
            ax.set_title('(c) Geometry-to-Response Feature Map:\nInternal Attribution Reasoning', 
                         fontweight='bold', loc='left', fontsize=12)
            ax.set_xlabel('Key Mileage: Track Geometry Excitation Input (m)', fontweight='bold')
            ax.set_ylabel('Query Mileage: Vehicle Dynamic Response (m)', fontweight='bold')
            
            ax.grid(False)
            fig.tight_layout()
            if save_path: 
                plt.savefig(save_path, bbox_inches='tight')
                
        finally:
            # 安全释放内存
            fig.clf()
            plt.close(fig)

    # ==========================================
    # 图 4：仿真校准 - 波长靶向图 
    # ==========================================
    def plot_wavelength_calibration_guide(self, freqs, dnn_amps, sim_baseline_amps, save_path=None):
        """
        更新版：仅绘制波长对比图并导出绘图数据，移除自动峰值标注。
        """
        # 1. 数据筛选与波长转换 (fs=4.0Hz, 采样距0.25m)
        valid = freqs > 0.015  
        wavelengths = 1.0 / freqs[valid]
        
        # 2. 信号平滑处理 (Sigma=1.5 保持学术丝滑感)
        dnn_smooth = gaussian_filter1d(dnn_amps[valid], sigma=1.5)
        sim_smooth = gaussian_filter1d(sim_baseline_amps[valid], sigma=1.5)
        
        # 3. 绘图部分
        fig, ax = plt.subplots(figsize=(9, 5.5))
        
        # 绘制仿真基准线 (虚线)
        ax.plot(wavelengths, sim_smooth, color='#1f77b4', lw=2.5, linestyle='--', 
                label='Baseline Simulation (Nominal Design)')
        
        # 绘制模型提取线 (实线)
        ax.plot(wavelengths, dnn_smooth, color=self.pred_color, lw=2.5, 
                label='DNN Extracted Reality (Data-driven Target)')
        
        # 填充 Sim-to-Real 差异区域
        ax.fill_between(wavelengths, dnn_smooth, sim_smooth, color='gray', alpha=0.15, label='Sim-to-Real Gap')

        # 4. 坐标轴与风格设置 (符合 SCI 规范)
        ax.set_xscale('linear') 
        ax.set_xlim(64, 2) # X轴反转：长波在左，短波在右
        
        ticks = np.arange(60, 0, -10)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t}m" for t in ticks], fontweight='bold')
        
        ax.set_xlabel('Track Irregularity Spatial Wavelength $\lambda$ (m) [Linear Scale]', fontweight='bold')
        ax.set_ylabel('Transfer Gain Amplitude $|H(\lambda)|$', fontweight='bold')
        ax.set_title('(d) Wavelength Domain Analysis: DNN vs. Baseline Simulation', fontweight='bold', loc='left')
        ax.legend(loc='lower left')
        
        fig.tight_layout()

        # 5. 数据导出与保存
        if save_path:
            # 保存图片
            plt.savefig(save_path, bbox_inches='tight')
            
            # 构造 CSV 文件路径 (将 .png/.jpg 替换为 .csv)
            csv_path = os.path.splitext(save_path)[0] + ".csv"
            
            # 整合数据并保存
            export_df = pd.DataFrame({
                'Wavelength_m': wavelengths,
                'DNN_Gain_Smooth': dnn_smooth,
                'Baseline_Gain_Smooth': sim_smooth
            })
            export_df.to_csv(csv_path, index=False)
            print(f"[✓] 绘图数据已导出至: {csv_path}")

        plt.close(fig)

    # ==========================================
    # 图 5：仿真校准 - 空间时频图 
    # ==========================================
    def plot_space_wavelength_calibration(self, dist_arr, dnn_resp, sim_resp, fs_spatial, save_path=None):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        
        f_sp1, d1, Zxx1 = signal.stft(dnn_resp, fs=fs_spatial, nperseg=64, noverlap=60, nfft=256)
        f_sp2, d2, Zxx2 = signal.stft(sim_resp, fs=fs_spatial, nperseg=64, noverlap=60, nfft=256)
        
        valid_idx = f_sp1 > 0.015
        f_valid = f_sp1[valid_idx]
        Zxx1_v, Zxx2_v = Zxx1[valid_idx, :], Zxx2[valid_idx, :]
        
        im1 = ax1.pcolormesh(dist_arr[d1.astype(int)], f_valid, np.abs(Zxx1_v), shading='gouraud', cmap='magma')
        ax1.set_title('(e) Target Reality via DNN: Real Spatial Wavelength Profile', fontweight='bold', loc='left')
        fig.colorbar(im1, ax=ax1, label='Vibration Energy')
        
        im2 = ax2.pcolormesh(dist_arr[d2.astype(int)], f_valid, np.abs(Zxx2_v), shading='gouraud', cmap='magma')
        ax2.set_title('(f) Baseline Simulation: Over-idealized Damping', fontweight='bold', loc='left')
        fig.colorbar(im2, ax=ax2, label='Vibration Energy')
        
        for ax in [ax1, ax2]:
            ax.set_yscale('log') 
            
            target_wavelengths = [40, 20, 10, 5, 2, 1] 
            target_freqs = [1.0 / wl for wl in target_wavelengths]
            
            ax.set_yticks(target_freqs)
            ax.set_yticklabels([f"{wl}m" for wl in target_wavelengths], fontweight='bold')
            ax.set_ylabel('Spatial Wavelength (m)', fontweight='bold')
            ax.set_ylim(1.0/60.0, 1.0/0.8) 
            
        ax2.set_xlabel('Running Mileage (m)', fontweight='bold')
        
        fig.align_ylabels([ax1, ax2])
        fig.tight_layout()
        if save_path: plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig)

    # ==========================================
    # 物理交叉验证：PSD 与相干性对比图
    # ==========================================
    def plot_interpretability_validation(self, freqs, psd_y, coherence, dnn_amps, save_path=None): 
        # 1. 提取有效频段 (避开 0 频，截取波长 65m ~ 1.5m)
        valid = (freqs >= 1/65.0) & (freqs <= 1/1.5)
        f_valid = freqs[valid]
        wl_raw = 1.0 / f_valid
        
        # 构建绝对均匀的波长网格 (Linear Uniform Grid)
        wl_uniform = np.linspace(60.0, 2.0, 500)
        sort_idx = np.argsort(wl_raw)
        wl_sorted = wl_raw[sort_idx]
        
        # 2. 三次样条插值映射到均匀波长轴
        f_psd = interp1d(wl_sorted, psd_y[valid][sort_idx], kind='cubic', fill_value="extrapolate")
        f_coh = interp1d(wl_sorted, coherence[valid][sort_idx], kind='cubic', fill_value="extrapolate")
        f_dnn = interp1d(wl_sorted, dnn_amps[valid][sort_idx], kind='cubic', fill_value="extrapolate")
        
        psd_interp = f_psd(wl_uniform)
        coh_interp = f_coh(wl_uniform)
        dnn_interp = f_dnn(wl_uniform)
        
        # 3. S-G 滤波器平滑 (保证波峰不被削弱)
        psd_smooth = savgol_filter(psd_interp, window_length=31, polyorder=3)
        coh_smooth = savgol_filter(coh_interp, window_length=31, polyorder=3)
        dnn_smooth = savgol_filter(dnn_interp, window_length=31, polyorder=3)
        
        # 归一化到 [0, 1] 方便在双 Y 轴上直观对比形态的一致性
        psd_norm = (psd_smooth - np.min(psd_smooth)) / (np.max(psd_smooth) - np.min(psd_smooth) + 1e-8)
        dnn_norm = (dnn_smooth - np.min(dnn_smooth)) / (np.max(dnn_smooth) - np.min(dnn_smooth) + 1e-8)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
        
        # ==========================================
        # Panel A: 车体响应 PSD vs 网络提取敏感度
        # ==========================================
        # 左轴：物理 PSD (浅色面积图)
        ax1.fill_between(wl_uniform, 0, psd_norm, color='#3C5488', alpha=0.25)
        ax1.plot(wl_uniform, psd_norm, color='#3C5488', lw=1.5, alpha=0.8, label='Measured Response PSD $P_{yy}(\lambda)$')
        ax1.set_ylabel('Normalized PSD $P_{yy}$', color='#3C5488', fontweight='bold')
        ax1.tick_params(axis='y', colors='#3C5488')
        
        # 右轴：网络敏感度 (高亮红线)
        ax1_twin = ax1.twinx()
        ax1_twin.plot(wl_uniform, dnn_norm, color=self.pred_color, lw=2.5, label='DNN Learned Sensitivity $S_{DNN}(\lambda)$')
        ax1_twin.set_ylabel('DNN Sensitivity $S_{DNN}$', color=self.pred_color, fontweight='bold')
        ax1_twin.tick_params(axis='y', colors=self.pred_color)
        
        # 合并图例
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1_twin.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', framealpha=0.9)
        ax1.set_title('(a) Validation against Car-body Response Power Spectral Density', fontweight='bold', loc='left')
        ax1.set_ylim(0, 1.1)
        ax1_twin.set_ylim(0, 1.1)
        
        # ==========================================
        # Panel B: 轨道-响应空间相干性 vs 网络提取敏感度
        # ==========================================
        # 左轴：物理相干函数 (相干函数原生就是 0~1 的值，无需强行归一化)
        ax2.fill_between(wl_uniform, 0, coh_smooth, color='#00A087', alpha=0.25)
        ax2.plot(wl_uniform, coh_smooth, color='#00A087', lw=1.5, alpha=0.8, label='Spatial Coherence $\gamma_{xy}^2(\lambda)$')
        ax2.set_ylabel('Coherence Value $\gamma_{xy}^2$', color='#00A087', fontweight='bold')
        ax2.tick_params(axis='y', colors='#00A087')
        
        # 右轴：网络敏感度
        ax2_twin = ax2.twinx()
        ax2_twin.plot(wl_uniform, dnn_norm, color=self.pred_color, lw=2.5, label='DNN Learned Sensitivity $S_{DNN}(\lambda)$')
        ax2_twin.set_ylabel('DNN Sensitivity $S_{DNN}$', color=self.pred_color, fontweight='bold')
        ax2_twin.tick_params(axis='y', colors=self.pred_color)
        
        # 合并图例
        lines3, labels3 = ax2.get_legend_handles_labels()
        lines4, labels4 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines3 + lines4, labels3 + labels4, loc='upper left', framealpha=0.9)
        ax2.set_title('(b) Validation against Track-to-Response Spatial Coherence', fontweight='bold', loc='left')
        ax2.set_ylim(0, 1.1)
        ax2_twin.set_ylim(0, 1.1)
        
        # ==========================================
        # 统一的等距波长坐标轴
        # ==========================================
        ax2.set_xlabel('Track Irregularity Spatial Wavelength $\lambda$ (m) [Uniform Linear Scale]', fontweight='bold')
        ax2.set_xscale('linear')
        ax2.set_xlim(60, 2)
        
        major_ticks = np.arange(60, 0, -10)
        custom_ticks = list(major_ticks) + [5, 2]
        ax2.set_xticks(custom_ticks)
        ax2.set_xticklabels([f"{t}m" for t in custom_ticks], fontweight='bold')
        ax2.grid(True, which='major', axis='x', linestyle='--', alpha=0.5)
        
        fig.tight_layout()
        if save_path: plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig)