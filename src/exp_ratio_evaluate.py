# src/exp_ratio_evaluate.py
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

from src.data.dataset import get_dataloaders
from src.utils.metrics import calculate_metrics
from src.models.interpretable_vti import Interpretable_VTI_Regressor
from src.utils.visualizer import InterpretabilityVisualizer, set_sci_style
from src.utils.compare_visualizer import ModelComparisonVisualizer

def plot_bode_ratio_comparison(freqs, amps_80, amps_90, channel_names, save_path):
    """频响曲线对抗图 (已替换图例名称)"""
    from scipy.interpolate import interp1d
    from scipy.signal import savgol_filter
    set_sci_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    
    valid = (freqs >= 1/65.0) & (freqs <= 1/1.5)
    f_valid = freqs[valid]
    wl_raw = 1.0 / f_valid
    wl_uniform = np.linspace(60.0, 2.0, 500)
    sort_idx = np.argsort(wl_raw)
    wl_sorted = wl_raw[sort_idx]

    target_ch = 2 # 以通道 2 (水平 Cross Level) 为例
    
    f_80 = interp1d(wl_sorted, amps_80[target_ch][valid][sort_idx], kind='cubic', fill_value="extrapolate")
    f_90 = interp1d(wl_sorted, amps_90[target_ch][valid][sort_idx], kind='cubic', fill_value="extrapolate")
    
    amp_80_smooth = savgol_filter(f_80(wl_uniform), window_length=31, polyorder=3)
    amp_90_smooth = savgol_filter(f_90(wl_uniform), window_length=31, polyorder=3)

    # 【名称替换】：使用专业学术词汇表达“扩充前后”
    ax.plot(wl_uniform, amp_80_smooth, color='#3C5488', lw=2.0, linestyle='--', label='Before Data Augmentation')
    ax.plot(wl_uniform, amp_90_smooth, color='#E64B35', lw=2.5, label='After Boundary Data Augmentation')

    ax.set_xscale('linear')
    ax.set_xlim(60, 2)
    major_ticks = np.arange(60, 0, -10)
    ax.set_xticks(list(major_ticks) + [5, 2])
    ax.set_xticklabels([f"{t}m" for t in list(major_ticks) + [5, 2]], fontweight='bold')
    
    ax.set_xlabel('Spatial Wavelength $\lambda$ (m) [Uniform Linear Scale]', fontweight='bold')
    ax.set_ylabel(f'Learned Amp $|H(\lambda)|$ - {channel_names[target_ch]}', fontweight='bold')
    ax.set_title('Impact of Boundary Data Augmentation on Physical Spectral Priors', fontweight='bold', loc='left')
    ax.legend(loc='upper left', framealpha=0.9)
    ax.grid(True, which='major', axis='x', linestyle='--', alpha=0.5)
    
    fig.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)

def plot_comparative_attention_map(attn_before, attn_after, distance_window, save_path):
    """
    【专为本实验新增】：SCI 顶刊级并排特征图对比 (Shared Colorbar & Global Vmax)
    不修改既有代码，直接在本模块内实现专属绘图。
    """
    set_sci_style()
    # 1x2 布局，宽度加倍，共享 Y 轴
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
    
    # 【核心科学逻辑】：提取两张图共同的 98% 分位数作为最大阈值，确保颜色深浅可跨图直接比较！
    vmax_val = max(np.percentile(attn_before, 98), np.percentile(attn_after, 98))
    if vmax_val <= 0: vmax_val = 1.0

    # 图 a: 扩充前
    im0 = axes[0].imshow(attn_before, cmap='Blues', origin='lower', 
                         extent=[distance_window[0], distance_window[-1], distance_window[0], distance_window[-1]],
                         aspect='auto', interpolation='nearest', vmin=0, vmax=vmax_val)
    axes[0].set_title('(a) Before Data Augmentation', fontweight='bold', fontsize=12)
    axes[0].set_xlabel('Key Mileage (m)', fontweight='bold')
    axes[0].set_ylabel('Query Mileage (m)', fontweight='bold')
    axes[0].grid(False)

    # 图 b: 边界扩充后
    im1 = axes[1].imshow(attn_after, cmap='Blues', origin='lower', 
                         extent=[distance_window[0], distance_window[-1], distance_window[0], distance_window[-1]],
                         aspect='auto', interpolation='nearest', vmin=0, vmax=vmax_val)
    axes[1].set_title('(b) After Boundary Data Augmentation', fontweight='bold', fontsize=12)
    axes[1].set_xlabel('Key Mileage (m)', fontweight='bold')
    axes[1].grid(False)

    # 添加统一共享的 Colorbar
    cbar = fig.colorbar(im1, ax=axes, pad=0.02, fraction=0.03)
    cbar.set_label('Internal Attribution Score (Self-Attention)', fontweight='bold', fontsize=10)

    fig.suptitle('Comparative Analysis of Internal Attribution Reasoning', fontweight='bold', fontsize=14, y=0.98)
    
    fig.subplots_adjust(top=0.88, wspace=0.05) # 收紧两张图的间距
    if save_path: plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def evaluate_ratio_experiment():
    base_fig_dir = "outputs/figures/exp_ratio_comparison"
    os.makedirs(base_fig_dir, exist_ok=True)
    
    with open("config/default.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    config['data']['train_ratio'] = 0.90
    config['data']['val_ratio'] = 0.05
    config['data']['test_ratio'] = 0.05
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = get_dataloaders(config)
    
    # 加载双模型
    model_80 = Interpretable_VTI_Regressor(config['model'], config['data']['seq_len']).to(device)
    model_80.load_state_dict(torch.load("outputs/checkpoints/best_Interpretable_VTI.pth", map_location=device, weights_only=True))
    model_80.eval()
    
    model_90 = Interpretable_VTI_Regressor(config['model'], config['data']['seq_len']).to(device)
    model_90.load_state_dict(torch.load("outputs/checkpoints/best_Interpretable_VTI_Ratio90.pth", map_location=device, weights_only=True))
    model_90.eval()

    print("\n🔬 [Exp Eval] 正在公平测试集 (末尾 5%) 上对双模型进行推理...")
    trues, preds_80, preds_90 = [], [], []
    
    with torch.no_grad():
        for batch_x, batch_y in tqdm(test_loader, desc="推理中"):
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            trues.append(batch_y.cpu().numpy())
            
            p80, _ = model_80(batch_x)
            p90, _ = model_90(batch_x)
            preds_80.append(p80.cpu().numpy())
            preds_90.append(p90.cpu().numpy())

    y_true_all = np.concatenate(trues, axis=0)
    y_true_flat = y_true_all.flatten()
    p80_all = np.concatenate(preds_80, axis=0)
    p90_all = np.concatenate(preds_90, axis=0)
    
    m80 = calculate_metrics(y_true_flat, p80_all.flatten())
    m90 = calculate_metrics(y_true_flat, p90_all.flatten())
    
    # 【名称替换】
    df_metrics = pd.DataFrame([
        {"Model": "Before Data Augmentation", "RMSE": f"{m80['RMSE']:.4f}", "MAE": f"{m80['MAE']:.4f}", "R2": f"{m80['R2']:.4f}"},
        {"Model": "After Boundary Data Augmentation", "RMSE": f"{m90['RMSE']:.4f}", "MAE": f"{m90['MAE']:.4f}", "R2": f"{m90['R2']:.4f}"}
    ])
    print("\n" + "="*50)
    print(" 📊 数据集扩充实验: 性能量化对比")
    print("="*50)
    print(df_metrics.to_markdown(index=False))
    
    sample_x = next(iter(test_loader))[0][0:1].to(device)
    _, d80 = model_80(sample_x)
    _, d90 = model_90(sample_x)
    
    freqs = np.fft.rfftfreq(config['data']['seq_len'], d=0.25)[1:]
    amps_80 = [a[1:].detach().cpu().numpy() for a in d80["amplitudes"]]
    amps_90 = [a[1:].detach().cpu().numpy() for a in d90["amplitudes"]]
    
    viz = InterpretabilityVisualizer()
    plot_bode_ratio_comparison(freqs, amps_80, amps_90, viz.channel_names, f"{base_fig_dir}/Exp_Bode_Comparison.png")
    
    viz_comp = ModelComparisonVisualizer()
    # 【名称替换】：覆盖原本的名字
    viz_comp.style_dict = {
        'Ground Truth': {'color': 'black', 'linestyle': '-', 'linewidth': 2.0, 'alpha': 0.5, 'zorder': 1},
        'Before Data Augmentation': {'color': '#3C5488', 'linestyle': '--', 'linewidth': 1.5, 'alpha': 0.9, 'zorder': 3}, 
        'After Boundary Data Augmentation': {'color': '#E64B35', 'linestyle': '-', 'linewidth': 1.8, 'alpha': 1.0, 'zorder': 5}   
    }
    
    dist = np.arange(config['data']['seq_len']) * 0.25
    rmses = np.sqrt(np.mean((y_true_all[:, 0, :] - p90_all[:, 0, :])**2, axis=1))
    sorted_idx = np.argsort(rmses)
    
    max_plots = config.get('evaluation', {}).get('max_plot_windows', 200)
    
    print("📸 正在生成详细对比图，并收集数据准备导出 CSV...")
    
    # 【新增】：用于收集所有切片数据的列表
    csv_data_buffer = []
    
    with torch.no_grad():
        for rank, win_idx in enumerate(tqdm(sorted_idx[:max_plots])):
            bx = test_loader.dataset[win_idx][0].unsqueeze(0).to(device)
            by = y_true_all[win_idx, 0, :]
            
            _, dict_80_slice = model_80(bx)
            _, dict_90_slice = model_90(bx)
            
            # 1. 因果溯源图
            causal_path = f"{base_fig_dir}/Rank_{rank+1:04d}_Win_{win_idx:04d}_Causal.png"
            viz.plot_causal_alignment(dist, bx[0].cpu().numpy(), dict_90_slice["var_contributions"][0].cpu().numpy(), by, p90_all[win_idx, 0, :], save_path=causal_path)
            
            # 2. 并排特征图对比
            attn_path = f"{base_fig_dir}/Rank_{rank+1:04d}_Win_{win_idx:04d}_Attention_Compare.png"
            plot_comparative_attention_map(
                dict_80_slice["attn_matrix"][0].cpu().numpy(), 
                dict_90_slice["attn_matrix"][0].cpu().numpy(), 
                dist, save_path=attn_path
            )
            
            # 3. 拟合残差对比图
            comp_path = f"{base_fig_dir}/Rank_{rank+1:04d}_Win_{win_idx:04d}_Fit_Compare.png"
            dict_preds = {'Before Data Augmentation': p80_all[win_idx, 0, :], 'After Boundary Data Augmentation': p90_all[win_idx, 0, :]}
            viz_comp.plot_timeseries_comparison(dist, by, dict_preds, save_path=comp_path)
            
            # ==========================================
            # 【核心新增】：聚合当前切片的三波核心时序数据
            # ==========================================
            p80_slice = p80_all[win_idx, 0, :]
            p90_slice = p90_all[win_idx, 0, :]
            
            for pt in range(len(by)):
                csv_data_buffer.append({
                    "Rank": rank + 1,
                    "Window_ID": win_idx,
                    "Mileage_m": dist[pt],
                    "Ground_Truth": by[pt],
                    "Before_Augmentation": p80_slice[pt],
                    "After_Augmentation": p90_slice[pt]
                })

    # ==========================================
    # 统一将聚合后的数据保存为 Pandas 高度友好的单文件 CSV
    # ==========================================
    print("\n💾 正在将评估切片数据持久化为统一的 CSV 文件...")
    df_export = pd.DataFrame(csv_data_buffer)
    csv_export_path = f"{base_fig_dir}/All_Slices_Comparative_Data.csv"
    df_export.to_csv(csv_export_path, index=False)
    
    print(f"✅ 实验图表生成完毕！请查看 {base_fig_dir}/ 目录。")
    print(f"🌟 测试集所有被评估切片的完整数据已安全导出至: {csv_export_path}")

if __name__ == "__main__":
    evaluate_ratio_experiment()