import os
# 【强制单卡模式】避免 WSL2 下的 NCCL 通信 Bug 以及 GUI 线程冲突
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import yaml
import numpy as np
from tqdm import tqdm

from src.data.dataset import get_dataloaders
from src.models.interpretable_vti import Interpretable_VTI_Regressor
from src.utils.metrics import calculate_metrics
from src.utils.visualizer import InterpretabilityVisualizer
import scipy.signal as signal

def evaluate():
    # 建立多级目录存放评估产出的 PNG
    base_fig_dir = "outputs/figures/evaluate_windows"
    os.makedirs(base_fig_dir, exist_ok=True)
    
    with open("config/default.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = get_dataloaders(config)
    
    # 初始化我们提出的可解释模型
    model = Interpretable_VTI_Regressor(config['model'], config['data']['seq_len']).to(device)
    
    # 加载最新的专属模型权重
    ckpt_path = "outputs/checkpoints/best_Interpretable_VTI.pth"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"❌ 找不到权重文件 {ckpt_path}，请先运行 train.py 训练 Interpretable_VTI 模型。")
        
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    print("\n🔬 [Eval] 开始对测试集进行大盘指标计算...")
    all_preds, all_trues = [], []
    
    # ==============================================================
    # 第一遍：快速计算大盘回归指标 (RMSE/MAE/R2/PSD_Corr)
    # ==============================================================
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            preds, _ = model(batch_x) 
            all_preds.append(preds.cpu().numpy())
            all_trues.append(batch_y.cpu().numpy())
            
    y_pred_np = np.concatenate(all_preds, axis=0)
    y_true_np = np.concatenate(all_trues, axis=0)
    metrics = calculate_metrics(y_true_np, y_pred_np)
    
    print("\n" + "="*50)
    print(f"⭐ 提出模型 (Interpretable VTI) 测试集总评指标:")
    print(f"   - RMSE:       {metrics['RMSE']:.4f}")
    print(f"   - MAE:        {metrics['MAE']:.4f}")
    print(f"   - R2 Score:   {metrics['R2']:.4f}")
    print(f"   - PSD Corr:   {metrics['PSD_Corr']:.4f}")
    print("="*50 + "\n")

    # ==============================================================
    # 第二遍：全局可解释性与仿真标定靶向图 (物理量纲对齐升级版)
    # ==============================================================
    viz = InterpretabilityVisualizer()
    seq_len = config['data']['seq_len']
    dist = np.arange(seq_len) * 0.25 # 物理里程 (m)
    freqs = np.fft.rfftfreq(seq_len, d=0.25)[1:] # 空间频率 (1/m)
    
    # 提取网络固有的全局物理特征字典
    with torch.no_grad():
        sample_x, sample_y = next(iter(test_loader))
        sample_x = sample_x.to(device)
        sample_preds, global_dict = model(sample_x) 
        
    amps = [amp[1:].detach().cpu().numpy() for amp in global_dict["amplitudes"]]
    phases = [phase[1:].detach().cpu().numpy() for phase in global_dict["phases"]]
    
    print("📸 正在生成全局波特图与仿真标定图...")
    # 图 2：全局波特图
    viz.plot_pseudo_bode(freqs, amps, phases, save_path=f"{base_fig_dir}/Global_Pseudo_Bode.png")
    
    # 寻找一个具有最大振动冲击的恶劣样本，用于画仿真标定指导图
    max_idx = np.argmax(np.max(np.abs(sample_y.numpy()), axis=2))
    worst_y_pred = sample_preds[max_idx, 0].cpu().numpy()
    worst_hl_idx = np.argmax(np.abs(worst_y_pred))
    

    # ==============================================================
    # 【新增】物理交叉验证：PSD 与 相干函数 (Coherence)
    # ==============================================================
    print("📸 正在进行模型权重的物理交叉验证 (PSD & Coherence)...")
    
    # 从测试集提取轨道输入和实测响应，用于空间 PSD / coherence 统计。
    # x_windows: [N, C, L], y_windows: [N, 1, L]
    all_x = []
    all_y_true = []
    for bx, by in test_loader:
        all_x.append(bx.numpy())
        all_y_true.append(by[:, 0, :].numpy())
        
    x_windows = np.concatenate(all_x, axis=0)
    y_windows = np.concatenate(all_y_true, axis=0)
    y_seq = y_windows.reshape(-1)
    
    # 计算车体响应空间 PSD Pyy(lambda) 和每个轨道输入到响应的相干函数 gamma_xy^2(lambda)
    fs_spatial = 4.0 # 1/0.25m
    nperseg = seq_len # 窗口长度与网络一致
    
    freq_y, P_yy = signal.welch(y_seq, fs=fs_spatial, nperseg=nperseg)
    coherence_records = []
    for ch in range(x_windows.shape[1]):
        x_seq = x_windows[:, ch, :].reshape(-1)
        _, cxy = signal.coherence(x_seq, y_seq, fs=fs_spatial, nperseg=nperseg)
        coherence_records.append(cxy)
    coherence_records = np.stack(coherence_records, axis=0)  # [C, K]

    # 用模型动态变量贡献对四个轨道输入进行加权，得到全局 DNN 敏感波长分布 S_DNN(lambda)
    mean_var_contrib = global_dict["var_contributions"].mean(dim=(0, 1)).detach().cpu().numpy()
    mean_var_contrib = mean_var_contrib / (np.sum(mean_var_contrib) + 1e-12)
    dnn_amp_target = np.sum(np.stack(amps, axis=0) * mean_var_contrib[:, None], axis=0)
    C_xy = np.sum(coherence_records * mean_var_contrib[:, None], axis=0)
    
    viz.plot_interpretability_validation(
        freqs=freq_y[1:], # 剔除0频
        psd_y=P_yy[1:], 
        coherence=C_xy[1:],
        dnn_amps=dnn_amp_target,
        save_path=f"{base_fig_dir}/Global_Interpretability_Validation.png"
    )


    # 图 4：波长靶向图 (采用真实波长和等间距坐标)
    dnn_amp_target = amps[2] # 以通道2（水平）作为靶标示例
    sim_baseline_amp = 0.8 / np.sqrt((1 - (freqs/(1/25.0))**2)**2 + 0.1**2)
    sim_baseline_amp = sim_baseline_amp * (np.max(dnn_amp_target) / np.max(sim_baseline_amp)) 
    viz.plot_wavelength_calibration_guide(
        freqs, dnn_amp_target, sim_baseline_amp, 
        save_path=f"{base_fig_dir}/Global_Calibration_Wavelength.png"
    )
    
    # 图 5：空间-波长阻尼衰减时频图 (单位彻底转换为里程/波长)
    fs_spatial = 4.0 # 空间采样率：1米4个点
    dist_array = dist # X轴物理里程 (m)
    
    # 构建虚拟的空间衰减基线响应 (假设共振波长约 10m，空间衰减系数 0.1)
    sim_baseline_resp = 0.5 * np.sin(2 * np.pi * (1/10.0) * dist_array) * np.exp(-0.1 * dist_array)
    # 注入激扰，注意窗口尾部边界，避免切片长度不足时广播报错。
    burst_len = min(50, len(sim_baseline_resp) - worst_hl_idx)
    if burst_len > 0:
        sim_baseline_resp[worst_hl_idx:worst_hl_idx+burst_len] += (
            1.5
            * np.sin(np.linspace(0, 4*np.pi, burst_len))
            * np.exp(np.linspace(0, -4, burst_len))
        )
    viz.plot_space_wavelength_calibration(
        dist_array, worst_y_pred, sim_baseline_resp, fs_spatial=fs_spatial,
        save_path=f"{base_fig_dir}/Global_Calibration_Damping.png"
    )
    print("  [✓] 全局波特图与仿真标定图已保存。")

    # ==============================================================
    # 第三遍：地毯式窗口出图 (受 yaml 配置限制保护)
    # ==============================================================
    print("\n📸 正在遍历测试集，为窗口生成时空溯源特征图 (PNG)...")
    win_idx = 0
    # 安全读取最大绘图数量，默认为 200
    max_plots = config.get('evaluation', {}).get('max_plot_windows', 200) 
    
    with torch.no_grad():
        for batch_x, batch_y in tqdm(test_loader, desc="窗口绘图进度"):
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            preds, interpret_dict = model(batch_x)
            
            batch_size = batch_x.size(0)
            for b in range(batch_size):
                if max_plots is not None and win_idx >= max_plots:
                    print(f"\n[!] 已达到 yaml 配置文件设定的最大绘图限制 ({max_plots} 个窗口)，自动停止。")
                    return # 直接结束

                # 提取单条序列的特征
                track_inputs = batch_x[b].cpu().numpy()
                dyn_weights = interpret_dict["var_contributions"][b].cpu().numpy()
                y_true_plot = batch_y[b, 0].cpu().numpy()
                y_pred_plot = preds[b, 0].cpu().numpy()
                attn_matrix = interpret_dict["attn_matrix"][b].cpu().numpy()
                
                # 图 1：绘制该窗口的时空因果溯源联动图
                causal_name = f"{base_fig_dir}/Win_{win_idx:04d}_Causal.png"
                viz.plot_causal_alignment(dist, track_inputs, dyn_weights, y_true_plot, y_pred_plot, save_path=causal_name)
                
                # 图 3：绘制该窗口的几何到响应的特征映射矩阵
                attn_name = f"{base_fig_dir}/Win_{win_idx:04d}_Attention.png"
                viz.plot_attention_map(attn_matrix, dist, save_path=attn_name)
                
                win_idx += 1

    print(f"\n✅ 评估全流程结束！评估产出及高清 PNG 已保存在目录: {base_fig_dir}/")

if __name__ == "__main__":
    evaluate()
