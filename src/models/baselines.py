# src/models/baselines.py
import torch
import torch.nn as nn

# 从你的主模型中导入必要的可解释组件，供消融模型使用
from src.models.interpretable_vti import (
    PositionalEncoding, 
    InterpretableSpectralFilter, 
    CustomTransformerLayer
)

# ==========================================
# Baseline 1: 经典 LSTM 回归器 (序列基线)
# ==========================================
class LSTM_Regressor(nn.Module):
    def __init__(self, config: dict, seq_len: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=config['in_channels'],
            hidden_size=config['d_model'],
            num_layers=config['num_layers'],
            batch_first=True,
            dropout=config['dropout'] if config['num_layers'] > 1 else 0
        )
        self.regressor = nn.Linear(config['d_model'], config['out_channels'])

    def forward(self, x: torch.Tensor):
        # x shape: (B, C, L) -> 需要转为 LSTM 接受的 (B, L, C)
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        # out shape: (B, L, d_model) -> (B, L, out_channels) -> (B, out_channels, L)
        out = self.regressor(out).permute(0, 2, 1)
        
        # 黑盒模型无解释字典
        return out, {} 

# ==========================================
# Baseline 2: 标准 Transformer (注意力基线)
# ==========================================
class Standard_Transformer_Regressor(nn.Module):
    def __init__(self, config: dict, seq_len: int):
        super().__init__()
        d_model = config['d_model']
        # 标准的早期特征融合 (Early Fusion)，直接把4通道压到一起
        self.input_proj = nn.Conv1d(config['in_channels'], d_model, kernel_size=5, padding=2)
        self.pe = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=config['n_heads'], batch_first=True, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config['num_layers'])
        self.regressor = nn.Linear(d_model, config['out_channels'])

    def forward(self, x: torch.Tensor):
        # x: (B, 4, L)
        x = self.input_proj(x).permute(0, 2, 1) # -> (B, L, d_model)
        x = self.pe(x)
        x = self.encoder(x)
        out = self.regressor(x).permute(0, 2, 1)
        
        return out, {}

# ==========================================
# Baseline 3: 退化版 VTI 回归器 (消融实验专用：无动态权重)
# ==========================================
class Ablation_VTI_Regressor(nn.Module):
    """
    与 Interpretable_VTI 结构完全一致，保留独立滤波和解耦 Transformer，
    但【强行阉割】了动态注意力权重模块，采用暴力的全局平均融合(Average Pooling)。
    用以证明动态权重(Late Fusion)对复杂工况捕捉的不可替代性。
    """
    def __init__(self, config: dict, seq_len: int):
        super().__init__()
        self.in_channels = config['in_channels']
        d_model = config['d_model']
        
        self.spectral_filters = nn.ModuleList([
            InterpretableSpectralFilter(seq_len) for _ in range(self.in_channels)
        ])
        self.var_projectors = nn.ModuleList([
            nn.Sequential(nn.Conv1d(1, d_model, kernel_size=5, padding=2), nn.BatchNorm1d(d_model), nn.GELU()) 
            for _ in range(self.in_channels)
        ])
        
        self.pe = PositionalEncoding(d_model)
        self.encoder_layers = nn.ModuleList([
            CustomTransformerLayer(d_model, config['n_heads'], config.get('dropout', 0.1))
            for _ in range(config['num_layers'])
        ])
        
        # 【消融点】：去掉了 self.var_attention 动态打分机制
        
        self.regressor = nn.Linear(d_model, config['out_channels'])

    def forward(self, x: torch.Tensor):
        B, C, L = x.shape
        channel_feats, amp_records, phase_records = [], [], []
        
        for i in range(C):
            x_i = x[:, i:i+1, :]
            x_filtered, amp, phase = self.spectral_filters[i](x_i)
            amp_records.append(amp)
            phase_records.append(phase)
            
            feat = self.var_projectors[i](x_filtered).permute(0, 2, 1)
            feat = self.pe(feat)
            channel_feats.append(feat)
            
        stacked_feats = torch.stack(channel_feats, dim=2) # (B, L, C, d_model)
        
        # 【核心退化逻辑】：强行在 Channel 维度做简单的均值融合，失去了病害动态溯源能力
        fused_feat = torch.mean(stacked_feats, dim=2)     # (B, L, d_model)
        
        encoded_feat = fused_feat
        first_layer_attn = None
        for idx, layer in enumerate(self.encoder_layers):
            encoded_feat, attn_matrix = layer(encoded_feat)
            if idx == 0:
                first_layer_attn = attn_matrix
                
        out = self.regressor(encoded_feat).permute(0, 2, 1)
        
        # 退化模型仍有滤波特征，但缺乏 var_contributions
        interpretability_dict = {
            "amplitudes": amp_records, 
            "phases": phase_records,
            "attn_matrix": first_layer_attn                  
        }
        return out, interpretability_dict