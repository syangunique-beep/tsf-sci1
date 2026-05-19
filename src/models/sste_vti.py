# src/models/sste_vti.py
import math
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 1. Positional Encoding
# ============================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(
                position * div_term[:pe[:, 1::2].shape[1]]
            )
        self.register_buffer("pe", pe.unsqueeze(0))  

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError(
                f"Input sequence length {x.size(1)} exceeds max_len {self.pe.size(1)}."
            )
        pe = self.pe[:, :x.size(1), :].to(dtype=x.dtype)
        return self.dropout(x + pe)

# ============================================================
# 2. Wavelength-aware Spectral Filter
# ============================================================
class WavelengthAwareSpectralFilter(nn.Module):
    def __init__(
        self,
        seq_len: int,
        delta_s: float = 0.25,
        max_gain_deviation: float = 0.5,
        learn_phase: bool = True,
        max_phase_rad: float = math.pi / 4,
        temperature: float = 1.0,
        eps: float = 1e-8,
    ):
        super().__init__()
        if seq_len < 4:
            raise ValueError("seq_len should be at least 4 for spectral filtering.")
        if not (0.0 < max_gain_deviation < 1.0):
            raise ValueError("max_gain_deviation should be in (0, 1). ")

        self.seq_len = seq_len
        self.delta_s = delta_s
        self.num_freqs = seq_len // 2 + 1
        self.max_gain_deviation = max_gain_deviation
        self.learn_phase = learn_phase
        self.max_phase_rad = max_phase_rad
        self.temperature = temperature
        self.eps = eps
        self.has_nyquist = (seq_len % 2 == 0)

        self.raw_scores = nn.Parameter(torch.zeros(self.num_freqs - 1))

        if learn_phase:
            self.raw_phase = nn.Parameter(torch.zeros(self.num_freqs - 1))
        else:
            self.register_parameter("raw_phase", None)

        spatial_freq_bins = torch.fft.rfftfreq(seq_len, d=delta_s)
        non_dc_spatial_freq = spatial_freq_bins[1:].clone()
        wavelength_bins = 1.0 / (non_dc_spatial_freq + eps)

        self.register_buffer("spatial_freq_bins_cycle_per_m", spatial_freq_bins)
        self.register_buffer("wavelength_bins_m", wavelength_bins)

    def _get_gain_phase_and_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scores = self.raw_scores
        gain_non_dc = 1.0 + self.max_gain_deviation * torch.tanh(scores)
        spectral_weights = F.softmax(scores / self.temperature, dim=0)

        zero = scores.new_zeros(1)
        one = scores.new_ones(1)
        gain = torch.cat([one, gain_non_dc], dim=0)

        if self.learn_phase and self.raw_phase is not None:
            phase_non_dc = self.max_phase_rad * torch.tanh(self.raw_phase)
            if self.has_nyquist:
                mask = torch.ones_like(phase_non_dc)
                mask[-1] = 0.0
                phase_non_dc = phase_non_dc * mask
            phase = torch.cat([zero, phase_non_dc], dim=0)
        else:
            phase = torch.zeros_like(gain)

        return gain, phase, spectral_weights

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if x.dim() != 3 or x.size(1) != 1 or x.size(-1) != self.seq_len:
            raise ValueError(f"Expected single-channel input [B, 1, L] with length {self.seq_len}.")

        x_fft = torch.fft.rfft(x, dim=-1)  
        gain, phase, spectral_weights = self._get_gain_phase_and_weights()
        complex_weight = torch.polar(gain, phase).view(1, 1, -1)  

        x_filtered = torch.fft.irfft(x_fft * complex_weight, n=self.seq_len, dim=-1)

        input_mag_non_dc = torch.abs(x_fft.detach()).squeeze(1)[:, 1:]  
        sample_score = input_mag_non_dc * spectral_weights.detach().unsqueeze(0)
        sample_spectral_importance = sample_score / (sample_score.sum(dim=-1, keepdim=True) + self.eps)

        info = {
            "gain": gain,  
            "phase": phase,  
            "spectral_weights": spectral_weights,  
            "sample_spectral_importance": sample_spectral_importance,  
            "wavelength_bins_m": self.wavelength_bins_m,  
            "spatial_freq_bins_cycle_per_m": self.spatial_freq_bins_cycle_per_m[1:],  
        }
        return x_filtered, info

    def regularization_loss(self) -> torch.Tensor:
        loss = self.raw_scores.new_tensor(0.0)
        if self.raw_scores.numel() > 1:
            score_smooth = F.mse_loss(self.raw_scores[1:], self.raw_scores[:-1])
            loss = loss + score_smooth
        gain_deviation = torch.mean(torch.tanh(self.raw_scores) ** 2)
        loss = loss + 1e-3 * gain_deviation
        if self.learn_phase and self.raw_phase is not None and self.raw_phase.numel() > 1:
            phase_smooth = F.mse_loss(self.raw_phase[1:], self.raw_phase[:-1])
            loss = loss + 0.1 * phase_smooth
        return loss

# ============================================================
# 3. Transformer Layer with Explicit Attention Return
# ============================================================
class TransformerEncoderLayerWithAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        if dim_feedforward is None: dim_feedforward = d_model * 4
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor, return_attention: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x_norm = self.norm1(src)
        attn_out, attn_weights = self.self_attn(
            x_norm, x_norm, x_norm, need_weights=True if return_attention else False, average_attn_weights=False
        )
        src = src + self.dropout(attn_out)
        ffn_out = self.ffn(self.norm2(src))
        src = src + self.dropout(ffn_out)
        return src, attn_weights if return_attention else None

# ============================================================
# 4. Main Base Model: Spatial-Spectral Transformer Encoder
# ============================================================
class SSTE_VTI_Regressor(nn.Module):
    def __init__(self, config: dict, seq_len: int, delta_s: float = 0.25):
        super().__init__()
        self.seq_len = seq_len
        self.delta_s = delta_s
        self.in_channels = int(config["in_channels"])
        self.out_channels = int(config["out_channels"])
        self.d_model = int(config["d_model"])
        self.n_heads = int(config["n_heads"])
        self.num_layers = int(config["num_layers"])

        dropout = float(config.get("dropout", 0.1))
        dim_feedforward = int(config.get("dim_feedforward", self.d_model * 4))
        self.topk = int(config.get("topk", 8))
        max_len = max(int(config.get("max_len", seq_len)), seq_len)

        max_gain_deviation = float(config.get("max_gain_deviation", 0.5))
        learn_phase = bool(config.get("learn_phase", True))
        max_phase_rad = float(config.get("max_phase_rad", math.pi / 4))
        spectral_temperature = float(config.get("spectral_temperature", 1.0))

        self.spectral_filters = nn.ModuleList([
            WavelengthAwareSpectralFilter(seq_len=seq_len, delta_s=delta_s, max_gain_deviation=max_gain_deviation, 
                                          learn_phase=learn_phase, max_phase_rad=max_phase_rad, temperature=spectral_temperature)
            for _ in range(self.in_channels)
        ])

        self.var_projectors = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, self.d_model, kernel_size=5, padding=2, bias=False),
                nn.GroupNorm(num_groups=1, num_channels=self.d_model), nn.GELU(),
                nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=1, num_channels=self.d_model), nn.GELU(),
            ) for _ in range(self.in_channels)
        ])

        self.pos_encoder = PositionalEncoding(d_model=self.d_model, max_len=max_len, dropout=dropout)
        self.var_attention = nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, 1))

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayerWithAttention(d_model=self.d_model, nhead=self.n_heads, dim_feedforward=dim_feedforward, dropout=dropout)
            for _ in range(self.num_layers)
        ])

        self.regressor = nn.Sequential(
            nn.LayerNorm(self.d_model), nn.Linear(self.d_model, self.d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(self.d_model, self.out_channels),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = True) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, C, L = x.shape
        channel_feats, gain_records, phase_records, spectral_weight_records, sample_spectral_importance_records = [], [], [], [], []

        for i in range(self.in_channels):
            x_i = x[:, i:i + 1, :] 
            x_filtered, spec_info = self.spectral_filters[i](x_i)
            gain_records.append(spec_info["gain"]) 
            phase_records.append(spec_info["phase"])
            spectral_weight_records.append(spec_info["spectral_weights"])
            sample_spectral_importance_records.append(spec_info["sample_spectral_importance"])
            
            feat = self.var_projectors[i](x_filtered).transpose(1, 2)
            channel_feats.append(feat)

        stacked_feats = torch.stack(channel_feats, dim=2)
        var_weights = torch.softmax(self.var_attention(stacked_feats), dim=2)
        fused_feat = torch.sum(stacked_feats * var_weights, dim=2)

        encoded_feat = self.pos_encoder(fused_feat)
        first_layer_attn = None
        for layer_idx, layer in enumerate(self.encoder_layers):
            need_attn = return_attention and (layer_idx == 0)
            encoded_feat, attn_matrix = layer(encoded_feat, return_attention=need_attn)
            if layer_idx == 0: first_layer_attn = attn_matrix

        out = self.regressor(encoded_feat).transpose(1, 2)

        # ------------------------------------------------------------
        # Build Interpretability Outputs
        # ------------------------------------------------------------
        spectral_gains = torch.stack(gain_records, dim=0)
        phases = torch.stack(phase_records, dim=0)
        spectral_weights = torch.stack(spectral_weight_records, dim=0)
        sample_spectral_importance = torch.stack(sample_spectral_importance_records, dim=1)

        wavelength_bins_m = self.spectral_filters[0].wavelength_bins_m
        spatial_freq_bins_cycle_per_m = self.spectral_filters[0].spatial_freq_bins_cycle_per_m[1:]
        topk = min(self.topk, spectral_weights.size(-1))

        topk_weights, topk_indices = torch.topk(spectral_weights, k=topk, dim=-1)
        topk_wavelengths_m = wavelength_bins_m[topk_indices]
        topk_spatial_freqs_cycle_per_m = spatial_freq_bins_cycle_per_m[topk_indices]

        var_contributions = var_weights.squeeze(-1)
        mean_var_contributions = var_contributions.mean(dim=(0, 1))

        global_spectral_importance = (spectral_weights * mean_var_contributions[:, None]).sum(dim=0)
        global_spectral_importance = global_spectral_importance / (global_spectral_importance.sum() + 1e-8)
        global_topk_weights, global_topk_indices = torch.topk(global_spectral_importance, k=topk, dim=-1)

        global_topk_wavelengths_m = wavelength_bins_m[global_topk_indices]
        global_topk_spatial_freqs_cycle_per_m = spatial_freq_bins_cycle_per_m[global_topk_indices]

        interpretability_dict = {
            "spectral_gains": spectral_gains,
            "phases": phases,
            "spectral_weights": spectral_weights,
            "sample_spectral_importance": sample_spectral_importance,
            "wavelength_bins_m": wavelength_bins_m,
            "spatial_freq_bins_cycle_per_m": spatial_freq_bins_cycle_per_m,
            "topk_wavelengths_m": topk_wavelengths_m,
            "topk_spatial_freqs_cycle_per_m": topk_spatial_freqs_cycle_per_m,
            "topk_weights": topk_weights,
            "global_spectral_importance": global_spectral_importance,
            "global_topk_wavelengths_m": global_topk_wavelengths_m,
            "global_topk_spatial_freqs_cycle_per_m": global_topk_spatial_freqs_cycle_per_m,
            "global_topk_weights": global_topk_weights,
            "var_contributions": var_contributions,
            "mean_var_contributions": mean_var_contributions,
            "attn_matrix": first_layer_attn,
            "amplitudes": spectral_gains # 兼容既有绘图引擎
        }
        return out, interpretability_dict

    def spectral_regularization_loss(self) -> torch.Tensor:
        losses = [spectral_filter.regularization_loss() for spectral_filter in self.spectral_filters]
        return torch.stack(losses).sum()

# ============================================================
# 5. Project-Specific Wrapper for Physical Mapping
# ============================================================
class SSTE_VTI_Model(SSTE_VTI_Regressor):
    """
    项目适配版 SSTE 模型。增加了实时速度感知和物理频率映射功能。
    """
    def __init__(self, config: dict, seq_len: int, delta_s: float = 0.25):
        super().__init__(config, seq_len, delta_s)
        
    def get_frequency_response(self, velocity_kmh: float, interpretability_dict: dict) -> dict:
        """
        核心物理转换：根据实测车速，将模型学习到的敏感空间波长映射为时间激励频率
        f (Hz) = v (m/s) / lambda (m)
        """
        v_ms = velocity_kmh / 3.6
        wavelengths = interpretability_dict["wavelength_bins_m"]
        
        freq_bins_hz = v_ms / (wavelengths + 1e-8)
        topk_freqs_hz = v_ms / (interpretability_dict["global_topk_wavelengths_m"] + 1e-8)
        
        interpretability_dict.update({
            "velocity_kmh": velocity_kmh,
            "freq_bins_hz": freq_bins_hz,
            "global_topk_freqs_hz": topk_freqs_hz
        })
        return interpretability_dict

# ============================================================
# 6. Time-Frequency Regression Loss
# ============================================================
class TimeFrequencyRegressionLoss(nn.Module):
    def __init__(self, time_weight=1.0, freq_weight=0.1, diff_weight=0.05, peak_weight=0.05, spectral_reg_weight=1e-4):
        super().__init__()
        self.time_weight = time_weight
        self.freq_weight = freq_weight
        self.diff_weight = diff_weight
        self.peak_weight = peak_weight
        self.spectral_reg_weight = spectral_reg_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor, model: Optional[nn.Module] = None):
        loss_time = F.mse_loss(pred, target)

        pred_fft = torch.fft.rfft(pred, dim=-1)
        target_fft = torch.fft.rfft(target, dim=-1)
        pred_amp = torch.log1p(torch.abs(pred_fft))
        target_amp = torch.log1p(torch.abs(target_fft))
        loss_freq = F.mse_loss(pred_amp, target_amp)

        pred_diff = pred[..., 1:] - pred[..., :-1]
        target_diff = target[..., 1:] - target[..., :-1]
        loss_diff = F.mse_loss(pred_diff, target_diff)

        pred_peak = pred.abs().amax(dim=-1)
        target_peak = target.abs().amax(dim=-1)
        loss_peak = F.mse_loss(pred_peak, target_peak)

        loss_reg = pred.new_tensor(0.0)
        if model is not None and self.spectral_reg_weight > 0 and hasattr(model, "spectral_regularization_loss"):
            loss_reg = model.spectral_regularization_loss()

        total_loss = (self.time_weight * loss_time + self.freq_weight * loss_freq + 
                      self.diff_weight * loss_diff + self.peak_weight * loss_peak + 
                      self.spectral_reg_weight * loss_reg)

        loss_items = {
            "loss_total": total_loss.detach(), "loss_time_mse": loss_time.detach(),
            "loss_freq_logamp": loss_freq.detach(), "loss_diff": loss_diff.detach(),
            "loss_peak": loss_peak.detach(), "loss_spectral_reg": loss_reg.detach()
        }
        return total_loss, loss_items