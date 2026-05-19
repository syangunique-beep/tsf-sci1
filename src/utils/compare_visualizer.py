# src/utils/compare_visualizer.py
import numpy as np
import matplotlib
matplotlib.use('Agg') # 强制非交互式后端

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib as mpl

def set_top_tier_sci_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "figure.dpi": 300, 
        "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
        "axes.linewidth": 1.0, "lines.linewidth": 1.2
    })

class ModelComparisonVisualizer:
    def __init__(self):
        set_top_tier_sci_style()
        
        # 采用 Nature Publishing Group (NPG) 经典高对比度学术配色
        self.style_dict = {
            'Ground Truth': {'color': 'black', 'linestyle': '-', 'linewidth': 2.0, 'alpha': 0.5, 'zorder': 1},
            'LSTM': {'color': '#3C5488', 'linestyle': ':', 'linewidth': 1.0, 'alpha': 0.8, 'zorder': 2},               
            'Standard_Transformer': {'color': '#00A087', 'linestyle': '-.', 'linewidth': 1.0, 'alpha': 0.8, 'zorder': 3}, 
            'Ablation_VTI': {'color': '#4DBBD5', 'linestyle': '--', 'linewidth': 1.2, 'alpha': 0.9, 'zorder': 4},      
            'Interpretable_VTI': {'color': '#E64B35', 'linestyle': '-', 'linewidth': 1.5, 'alpha': 1.0, 'zorder': 5}   
        }

    def plot_timeseries_comparison(self, distance, y_true, dict_y_preds, save_path=None):
        """
        绘制带容差阴影区与残差分析的顶级 SCI 时序对比图
        """
        fig = plt.figure(figsize=(10, 6.5)) 
        
        # 【修复点 1】：移除这里的 hspace=0.08，把控制权先交还给 tight_layout
        gs = gridspec.GridSpec(2, 1, height_ratios=[2.5, 1]) 
        
        ax_main = fig.add_subplot(gs[0])
        ax_err = fig.add_subplot(gs[1], sharex=ax_main)
        
        # ==========================================
        # Panel A: 主时序对比图与阴影区 (Main Prediction)
        # ==========================================
        margin = np.max(np.abs(y_true)) * 0.08 
        ax_main.fill_between(distance, y_true - margin, y_true + margin, 
                             color='#00A087', alpha=0.15, edgecolor='none', 
                             label='±8% Acc. Tolerance Band', zorder=0)
        
        style_gt = self.style_dict['Ground Truth']
        ax_main.plot(distance, y_true, color=style_gt['color'], linestyle=style_gt['linestyle'],
                     linewidth=style_gt['linewidth'], alpha=style_gt['alpha'], zorder=style_gt['zorder'],
                     label='Ground Truth')
        
        for model_name, y_pred in dict_y_preds.items():
            style = self.style_dict.get(model_name, {'color': 'gray', 'linestyle': '-', 'linewidth': 1.0, 'alpha': 1.0, 'zorder': 2})
            label_name = f"{model_name} (Ours)" if model_name == 'Interpretable_VTI' else model_name
            
            ax_main.plot(distance, y_pred, color=style['color'], linestyle=style['linestyle'],
                         linewidth=style['linewidth'], alpha=style['alpha'], zorder=style['zorder'],
                         label=label_name)
            
        ax_main.set_ylabel('Car-body Vertical Acc.\n$(m/s^2)$', fontweight='bold')
        ax_main.set_title('(a) Dynamic Response Tracking under Extreme Track Excitation', fontweight='bold', loc='left')
        ax_main.legend(loc='upper right', framealpha=0.9, fontsize=9, ncol=2)
        plt.setp(ax_main.get_xticklabels(), visible=False) 
        
        # ==========================================
        # Panel B: 绝对误差剥离图 (Absolute Error Residuals)
        # ==========================================
        for model_name, y_pred in dict_y_preds.items():
            style = self.style_dict.get(model_name)
            error = np.abs(y_pred - y_true) 
            
            ax_err.plot(distance, error, color=style['color'], linestyle=style['linestyle'],
                        linewidth=style['linewidth'], alpha=style['alpha'], zorder=style['zorder'])
            
            if model_name == 'Interpretable_VTI':
                ax_err.fill_between(distance, 0, error, color=style['color'], alpha=0.2, zorder=style['zorder'])
                
        ax_err.set_ylabel('Absolute Error\n$|y_{pred} - y_{true}|$', fontweight='bold')
        ax_err.set_xlabel('Running Mileage (m)', fontweight='bold')
        ax_err.set_title('(b) Prediction Residuals (Lower is Better)', fontweight='bold', loc='left')
        ax_err.set_ylim(bottom=0) 
        
        # ==========================================
        # 全局对齐与保存
        # ==========================================
        fig.align_ylabels([ax_main, ax_err])
        
        # 【修复点 2】：先让引擎自动计算紧凑排版
        fig.tight_layout()
        
        # 【修复点 3】：在安全的情况下，手动微调上下子图的贴合间距
        fig.subplots_adjust(hspace=0.08) 
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig)