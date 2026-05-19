import torch
import torch.nn as nn
import math
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
        

    def forward(self, x): 
        return x + self.pe[:x.size(1), :]

class InterpretableSpectralFilter(nn.Module):
    def __init__(self, seq_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.num_freqs = seq_len // 2 + 1
        # 初始化在 0 附近，保证 softplus 后处于合理的增益区间
        self.amplitude = nn.Parameter(torch.zeros(self.num_freqs)) 
        self.phase = nn.Parameter(torch.zeros(self.num_freqs))
        
    def forward(self, x: torch.Tensor):
        x_fft = torch.fft.rfft(x, dim=-1)
        
        # 🚀 严格对齐理论 Eq.(5): Ai(k) = softplus(ai(k)) + epsilon
        # 保证平滑可导，物理上严格非负，1e-6 杜绝数值下溢
        amp_positive = F.softplus(self.amplitude) + 1e-6
        
        complex_weight = torch.polar(amp_positive, self.phase) 
        x_out = torch.fft.irfft(x_fft * complex_weight, n=self.seq_len, dim=-1)
        return x_out, amp_positive, self.phase

class CustomTransformerLayer(nn.Module):
    """自定义 Transformer 层，显式提取 Attention Weights 避开 Hook"""
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, d_model * 4)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_model * 4, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, src):
        # need_weights=True 直接拦截注意力矩阵
        src2, attn_weights = self.self_attn(src, src, src, need_weights=True)
        src = src + self.dropout(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(torch.nn.functional.gelu(self.linear1(src))))
        src = src + self.dropout(src2)
        src = self.norm2(src)
        return src, attn_weights

class Interpretable_VTI_Regressor(nn.Module):
    def __init__(self, config: dict, seq_len: int):
        super().__init__()
        self.in_channels = config['in_channels'] # 适配工程配置: 4
        d_model = config['d_model']
        
        # 1. 物理层面的独立频域滤波
        self.spectral_filters = nn.ModuleList([InterpretableSpectralFilter(seq_len) for _ in range(self.in_channels)])
        
        # 2. 独立升维特征提取
        self.var_projectors = nn.ModuleList([
            nn.Sequential(nn.Conv1d(1, d_model, kernel_size=5, padding=2), nn.BatchNorm1d(d_model), nn.GELU()) 
            for _ in range(self.in_channels)
        ])
        
        self.pe = PositionalEncoding(d_model)
        
        # 允许多层 Transformer 堆叠，提取第一层的空间滞后注意力图
        self.encoder_layers = nn.ModuleList([
            CustomTransformerLayer(d_model, config['n_heads'], config.get('dropout', 0.1))
            for _ in range(config['num_layers'])
        ])
        
        # 3. 动态计算各物理参数的重要性权重 (Late Fusion)
        self.var_attention = nn.Linear(d_model, 1)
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
            
        stacked_feats = torch.stack(channel_feats, dim=2) 
        var_weights = torch.softmax(self.var_attention(stacked_feats), dim=2) 
        fused_feat = torch.sum(stacked_feats * var_weights, dim=2) 
        
        # 逐层过 Transformer，收集第一层的注意力矩阵用于解释
        encoded_feat = fused_feat
        first_layer_attn = None
        for idx, layer in enumerate(self.encoder_layers):
            encoded_feat, attn_matrix = layer(encoded_feat)
            if idx == 0:
                first_layer_attn = attn_matrix
                
        out = self.regressor(encoded_feat).permute(0, 2, 1)
        

        # 🚀 提取内部物理正则化项，严格对齐 Eq. (19) 与 (20)
        loss_smooth = torch.tensor(0.0, device=x.device)
        loss_phase = torch.tensor(0.0, device=x.device)
        for i in range(C):
            loss_phase += torch.mean(phase_records[i] ** 2) # Eq. 20
            if amp_records[i].size(-1) > 2: # Eq. 19
                diff2 = amp_records[i][..., 2:] - 2 * amp_records[i][..., 1:-1] + amp_records[i][..., :-2]
                loss_smooth += torch.mean(diff2 ** 2)

        interpretability_dict = {
            "amplitudes": amp_records, "phases": phase_records,
            "var_contributions": var_weights.squeeze(-1), "attn_matrix": first_layer_attn,
            "loss_smooth": loss_smooth, "loss_phase": loss_phase # 流出供联合 Loss 计算
        }
        return out, interpretability_dict
