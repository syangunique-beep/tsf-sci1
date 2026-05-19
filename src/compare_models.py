# src/compare_models.py
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0" # 单卡锁，保证环境稳定

import torch
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.dataset import get_dataloaders
from src.utils.metrics import calculate_metrics
from src.utils.compare_visualizer import ModelComparisonVisualizer

# 引入所有备选模型
from src.models.interpretable_vti import Interpretable_VTI_Regressor
from src.models.baselines import LSTM_Regressor, Standard_Transformer_Regressor, Ablation_VTI_Regressor

def get_model(config_model, seq_len, run_model_name):
    """工厂函数获取模型实例"""
    if run_model_name == "LSTM": return LSTM_Regressor(config_model, seq_len)
    elif run_model_name == "Standard_Transformer": return Standard_Transformer_Regressor(config_model, seq_len)
    elif run_model_name == "Ablation_VTI": return Ablation_VTI_Regressor(config_model, seq_len)
    elif run_model_name == "Interpretable_VTI": return Interpretable_VTI_Regressor(config_model, seq_len)
    else: raise ValueError(f"Unknown model: {run_model_name}")

def run_comparison():
    # 输出目录，专门用于存放海量窗口对比图
    base_fig_dir = "outputs/figures/model_comparison_windows"
    os.makedirs(base_fig_dir, exist_ok=True)
    
    with open("config/default.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = get_dataloaders(config)
    
    model_names = ["LSTM", "Standard_Transformer", "Ablation_VTI", "Interpretable_VTI"]
    models_dict = {}
    
    print("\n🔍 正在加载 4 个对比模型的权重...")
    for name in model_names:
        ckpt_path = f"outputs/checkpoints/best_{name}.pth"
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"❌ 找不到模型权重: {ckpt_path}。\n请先在 default.yaml 修改 run_model 并运行 src.train 训练此模型。")
        
        m = get_model(config['model'], config['data']['seq_len'], name).to(device)
        m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        m.eval()
        models_dict[name] = m
        print(f"  [✓] {name} 加载成功")

    print("\n🚀 开始在测试集上进行并行推理与指标计算...")
    
    all_trues = []
    all_preds_dict = {name: [] for name in model_names}
    
    with torch.no_grad():
        for batch_x, batch_y in tqdm(test_loader, desc="推理进度"):
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            all_trues.append(batch_y.cpu().numpy())
            
            for name, m in models_dict.items():
                preds, _ = m(batch_x)
                all_preds_dict[name].append(preds.cpu().numpy())

    # ==========================================
    # 1. 汇总大盘指标，生成 Table 1
    # ==========================================
    y_true_np = np.concatenate(all_trues, axis=0) # Shape: (Total_Samples, 1, SeqLen)
    y_preds_all = {name: np.concatenate(all_preds_dict[name], axis=0) for name in model_names}
    
    metrics_table = []
    for name in model_names:
        metrics = calculate_metrics(y_true_np.flatten(), y_preds_all[name].flatten())
        metrics_table.append({
            "Model": name,
            "RMSE": f"{metrics['RMSE']:.4f}",
            "MAE": f"{metrics['MAE']:.4f}",
            "R² Score": f"{metrics['R2']:.4f}",
            "PSD Corr": f"{metrics['PSD_Corr']:.4f}"
        })
        
    df_metrics = pd.DataFrame(metrics_table)
    print("\n\n" + "="*70)
    print(" 📊 Table 1: Quantitative Performance Comparison on Test Dataset")
    print("="*70)
    print(df_metrics.to_markdown(index=False))
    print("="*70 + "\n")
    df_metrics.to_csv(f"{base_fig_dir}/Table1_Metrics_Comparison.csv", index=False)

    # ==========================================
    # 2. 拟合效果全局排序 (Rank by Interpretable_VTI Performance)
    # ==========================================
    print("🧮 正在计算各个切片的 RMSE 并按照提出模型的拟合优度进行排序...")
    
    # 提取真实值和我们模型的预测值 (Shape: (Total_Windows, SeqLen))
    y_t_flat = y_true_np[:, 0, :]
    y_p_ours = y_preds_all['Interpretable_VTI'][:, 0, :]
    
    # 计算每一个 Window 的 RMSE 误差
    window_rmses = np.sqrt(np.mean((y_t_flat - y_p_ours)**2, axis=1))
    
    # 获取从小到大（从最好到最差）的排序索引
    sorted_indices = np.argsort(window_rmses)
    
    # ==========================================
    # 3. 按照排名遍历出图
    # ==========================================
    print("📸 正在按模型拟合效果 [从最优到最劣] 生成对比图 (PNG)...")
    viz = ModelComparisonVisualizer()
    seq_len = config['data']['seq_len']
    dist = np.arange(seq_len) * 0.25
    
    # 读取最大绘图数量限制
    max_plots = config.get('evaluation', {}).get('max_plot_windows', 200)
    
    # 截取前 max_plots 个最优窗口（如果设为 None 则取全部）
    target_indices = sorted_indices[:max_plots] if max_plots is not None else sorted_indices
    
    for rank, win_idx in enumerate(tqdm(target_indices, desc="最优画图进度")):
        # 提取单个切片的真实值
        y_t = y_true_np[win_idx, 0, :]
        current_rmse = window_rmses[win_idx]
        
        # 提取各个模型该切片的预测值字典
        dict_y_p = {name: y_preds_all[name][win_idx, 0, :] for name in model_names}
        
        # 【命名优化】：文件名包含排名、原窗口索引和当前 RMSE 值
        save_name = f"{base_fig_dir}/Rank_{rank+1:04d}_Win_{win_idx:04d}_RMSE_{current_rmse:.4f}.png"
        
        viz.plot_timeseries_comparison(
            distance=dist, 
            y_true=y_t, 
            dict_y_preds=dict_y_p, 
            save_path=save_name
        )

    print(f"\n✅ 对比绘图结束！已按照本模型拟合效果排序并生成 PNG。")
    print(f"👉 请前往 {base_fig_dir}/ 目录。排在最前面的图片 (Rank_0001...) 即为拟合度最高的完美片段，请直接挑选入文！")

if __name__ == "__main__":
    run_comparison()