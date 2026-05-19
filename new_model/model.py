import math
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


FEATURE_COLUMNS = ["左高低", "右高低", "水平", "三角坑"]
TARGET_COLUMN = "垂向加速度"


def build_model_config(overrides: Optional[dict] = None) -> dict:
    """
    Build a complete model config for the aligned rail-track dataset.

    The dataloader in src/data/dataset.py returns:
        x: [B, 4, L] for FEATURE_COLUMNS
        y: [B, 1, L] for TARGET_COLUMN
    """
    config = {
        "in_channels": len(FEATURE_COLUMNS),
        "out_channels": 1,
        "d_model": 128,
        "n_heads": 4,
        "num_layers": 4,
        "dim_feedforward": 512,
        "dropout": 0.1,
        "topk": 10,
        "max_len": 1000,
        "max_gain_deviation": 0.6,
        "learn_phase": True,
        "max_phase_rad": math.pi / 4,
        "spectral_temperature": 0.5,
    }

    if overrides:
        config.update(overrides)

    return config


# ============================================================
# 1. Positional Encoding
# ============================================================

class PositionalEncoding(nn.Module):
    """
    输入:
        x: [B, L, D]
    输出:
        x + PE: [B, L, D]
    """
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

        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, D]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, D]
        """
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
    """
    可解释频域滤波模块。

    作用:
    1. 对单个输入通道做 rFFT；
    2. 对每个非直流频率bin学习一个稳定的频域增益；
    3. 根据采样间隔 delta_s = 0.25 m 建立:
            spatial frequency -> wavelength
       的物理映射；
    4. 输出可解释的 spectral_weights 和 wavelength_bins。

    输入:
        x: [B, 1, L]

    输出:
        x_filtered: [B, 1, L]
        info: dict
    """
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
            raise ValueError(
                "max_gain_deviation should be in (0, 1). "
                "For example, 0.5 means gain is constrained around [0.5, 1.5]."
            )

        self.seq_len = seq_len
        self.delta_s = delta_s
        self.num_freqs = seq_len // 2 + 1
        self.max_gain_deviation = max_gain_deviation
        self.learn_phase = learn_phase
        self.max_phase_rad = max_phase_rad
        self.temperature = temperature
        self.eps = eps
        self.has_nyquist = (seq_len % 2 == 0)

        # 非直流频率bin数量: K - 1
        # raw_scores 同时用于:
        #   1) 构造稳定频域增益 gain;
        #   2) 通过 softmax 得到可解释的 spectral_weights.
        self.raw_scores = nn.Parameter(torch.zeros(self.num_freqs - 1))

        if learn_phase:
            self.raw_phase = nn.Parameter(torch.zeros(self.num_freqs - 1))
        else:
            self.register_parameter("raw_phase", None)

        # 空间频率: cycles / meter
        spatial_freq_bins = torch.fft.rfftfreq(seq_len, d=delta_s)

        # 非直流空间频率，跳过 k = 0
        non_dc_spatial_freq = spatial_freq_bins[1:].clone()

        # 波长: meter / cycle
        wavelength_bins = 1.0 / (non_dc_spatial_freq + eps)

        self.register_buffer("spatial_freq_bins_cycle_per_m", spatial_freq_bins)
        self.register_buffer("wavelength_bins_m", wavelength_bins)

    def _get_gain_phase_and_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        返回:
            gain:             [K]
            phase:            [K]
            spectral_weights: [K-1]
        """
        scores = self.raw_scores

        # 稳定增益，初始化时 gain = 1
        # gain_non_dc 范围大约为:
        #   [1 - max_gain_deviation, 1 + max_gain_deviation]
        gain_non_dc = 1.0 + self.max_gain_deviation * torch.tanh(scores)

        # 可解释频域权重，非直流bin上归一化
        spectral_weights = F.softmax(scores / self.temperature, dim=0)

        zero = scores.new_zeros(1)
        one = scores.new_ones(1)

        # DC分量固定为1，不让模型用均值漂移解释动态响应
        gain = torch.cat([one, gain_non_dc], dim=0)

        if self.learn_phase and self.raw_phase is not None:
            phase_non_dc = self.max_phase_rad * torch.tanh(self.raw_phase)

            # 对偶数长度序列，Nyquist bin应保持实数，phase设为0更稳妥
            if self.has_nyquist:
                mask = torch.ones_like(phase_non_dc)
                mask[-1] = 0.0
                phase_non_dc = phase_non_dc * mask

            phase = torch.cat([zero, phase_non_dc], dim=0)
        else:
            phase = torch.zeros_like(gain)

        return gain, phase, spectral_weights

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        x: [B, 1, L]
        """
        if x.dim() != 3:
            raise ValueError(f"Expected x to be [B, 1, L], got shape {x.shape}.")

        if x.size(1) != 1:
            raise ValueError(f"Expected single-channel input [B, 1, L], got C={x.size(1)}.")

        if x.size(-1) != self.seq_len:
            raise ValueError(
                f"Expected sequence length {self.seq_len}, got {x.size(-1)}."
            )

        x_fft = torch.fft.rfft(x, dim=-1)  # [B, 1, K]

        gain, phase, spectral_weights = self._get_gain_phase_and_weights()

        complex_weight = torch.polar(gain, phase).view(1, 1, -1)  # [1, 1, K]

        x_filtered = torch.fft.irfft(
            x_fft * complex_weight,
            n=self.seq_len,
            dim=-1
        )  # [B, 1, L]

        # 样本级频谱重要性:
        # 将输入频谱能量和模型学习到的频谱权重结合，用于分析某个样本的敏感波长。
        # 注意: 这里只用于解释，不参与反向传播。
        input_mag_non_dc = torch.abs(x_fft.detach()).squeeze(1)[:, 1:]  # [B, K-1]
        sample_score = input_mag_non_dc * spectral_weights.detach().unsqueeze(0)
        sample_spectral_importance = sample_score / (
            sample_score.sum(dim=-1, keepdim=True) + self.eps
        )  # [B, K-1]

        info = {
            "gain": gain,  # [K]
            "phase": phase,  # [K]
            "spectral_weights": spectral_weights,  # [K-1]
            "sample_spectral_importance": sample_spectral_importance,  # [B, K-1]
            "wavelength_bins_m": self.wavelength_bins_m,  # [K-1]
            "spatial_freq_bins_cycle_per_m": self.spatial_freq_bins_cycle_per_m[1:],  # [K-1]
        }

        return x_filtered, info

    def regularization_loss(self) -> torch.Tensor:
        """
        频域解释的正则项。

        作用:
        1. 避免 raw_scores 在相邻频率bin上剧烈震荡；
        2. 避免频域滤波器过度偏离恒等映射；
        3. 让 learned spectral weights 更平滑、更容易解释。
        """
        loss = self.raw_scores.new_tensor(0.0)

        if self.raw_scores.numel() > 1:
            score_smooth = F.mse_loss(
                self.raw_scores[1:],
                self.raw_scores[:-1]
            )
            loss = loss + score_smooth

        gain_deviation = torch.mean(torch.tanh(self.raw_scores) ** 2)
        loss = loss + 1e-3 * gain_deviation

        if self.learn_phase and self.raw_phase is not None and self.raw_phase.numel() > 1:
            phase_smooth = F.mse_loss(
                self.raw_phase[1:],
                self.raw_phase[:-1]
            )
            loss = loss + 0.1 * phase_smooth

        return loss


# ============================================================
# 3. Transformer Layer with Explicit Attention Return
# ============================================================

class TransformerEncoderLayerWithAttention(nn.Module):
    """
    自定义Transformer层。

    与 nn.TransformerEncoderLayer 的主要区别:
    1. 显式返回 attention weights；
    2. 使用 batch_first=True；
    3. 使用 pre-norm 结构，训练更稳定。

    输入:
        src: [B, L, D]

    输出:
        src: [B, L, D]
        attn_weights:
            若 return_attention=True:
                [B, n_heads, L, L]
            否则:
                None
    """
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()

        if d_model % nhead != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by nhead={nhead}."
            )

        if dim_feedforward is None:
            dim_feedforward = d_model * 4

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        src: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        src: [B, L, D]
        """
        x_norm = self.norm1(src)

        if return_attention:
            attn_out, attn_weights = self.self_attn(
                x_norm,
                x_norm,
                x_norm,
                need_weights=True,
                average_attn_weights=False,
            )
        else:
            attn_out, attn_weights = self.self_attn(
                x_norm,
                x_norm,
                x_norm,
                need_weights=False,
            )

        src = src + self.dropout(attn_out)

        ffn_out = self.ffn(self.norm2(src))
        src = src + self.dropout(ffn_out)

        return src, attn_weights


# ============================================================
# 4. Main Model: Spatial-Spectral Transformer Encoder
# ============================================================

class SSTE_VTI_Regressor(nn.Module):
    """
    Spatial-Spectral Transformer Encoder for Vehicle-Track Interaction Regression.

    输入:
        x: [B, C, L]
           C = in_channels
           L = seq_len

    输出:
        out: [B, out_channels, L]
        interpretability_dict: dict

    该模型适合:
        轨道垂向不平顺 -> 车体垂向动态响应
        的 sequence-to-sequence 回归任务。
    """
    def __init__(
        self,
        config: dict,
        seq_len: int,
        delta_s: float = 0.25,
    ):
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

        max_len = int(config.get("max_len", seq_len))
        max_len = max(max_len, seq_len)

        max_gain_deviation = float(config.get("max_gain_deviation", 0.5))
        learn_phase = bool(config.get("learn_phase", True))
        max_phase_rad = float(config.get("max_phase_rad", math.pi / 4))
        spectral_temperature = float(config.get("spectral_temperature", 1.0))

        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}."
            )

        # ------------------------------------------------------------
        # 1) 每个输入变量一个独立的可解释频域滤波器
        # ------------------------------------------------------------
        self.spectral_filters = nn.ModuleList([
            WavelengthAwareSpectralFilter(
                seq_len=seq_len,
                delta_s=delta_s,
                max_gain_deviation=max_gain_deviation,
                learn_phase=learn_phase,
                max_phase_rad=max_phase_rad,
                temperature=spectral_temperature,
            )
            for _ in range(self.in_channels)
        ])

        # ------------------------------------------------------------
        # 2) 每个输入变量一个局部特征投影器
        # ------------------------------------------------------------
        self.var_projectors = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, self.d_model, kernel_size=5, padding=2, bias=False),
                nn.GroupNorm(num_groups=1, num_channels=self.d_model),
                nn.GELU(),

                nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=1, num_channels=self.d_model),
                nn.GELU(),
            )
            for _ in range(self.in_channels)
        ])

        self.pos_encoder = PositionalEncoding(
            d_model=self.d_model,
            max_len=max_len,
            dropout=dropout,
        )

        # ------------------------------------------------------------
        # 3) 动态变量贡献权重
        #    输出 var_contributions: [B, L, C]
        # ------------------------------------------------------------
        self.var_attention = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, 1),
        )

        # ------------------------------------------------------------
        # 4) Transformer Encoder
        # ------------------------------------------------------------
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayerWithAttention(
                d_model=self.d_model,
                nhead=self.n_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            for _ in range(self.num_layers)
        ])

        # ------------------------------------------------------------
        # 5) 回归头
        # ------------------------------------------------------------
        self.regressor = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, self.out_channels),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        x:
            [B, C, L]

        return_attention:
            True:
                返回第一层Transformer attention matrix。
                注意 L 很大时 [B, heads, L, L] 会占用较多显存。
            False:
                不返回attention matrix，适合训练阶段节省显存。

        return:
            out:
                [B, out_channels, L]
            interpretability_dict:
                可解释性信息
        """
        if x.dim() != 3:
            raise ValueError(f"Expected x to be [B, C, L], got {x.shape}.")

        B, C, L = x.shape

        if C != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {C}."
            )

        if L != self.seq_len:
            raise ValueError(
                f"Expected sequence length {self.seq_len}, got {L}."
            )

        channel_feats = []

        gain_records = []
        phase_records = []
        spectral_weight_records = []
        sample_spectral_importance_records = []

        # ------------------------------------------------------------
        # Step 1: channel-wise spectral filtering and local projection
        # ------------------------------------------------------------
        for i in range(self.in_channels):
            x_i = x[:, i:i + 1, :]  # [B, 1, L]

            x_filtered, spec_info = self.spectral_filters[i](x_i)

            gain_records.append(spec_info["gain"])  # [K]
            phase_records.append(spec_info["phase"])  # [K]
            spectral_weight_records.append(spec_info["spectral_weights"])  # [K-1]
            sample_spectral_importance_records.append(
                spec_info["sample_spectral_importance"]
            )  # [B, K-1]

            feat = self.var_projectors[i](x_filtered)  # [B, D, L]
            feat = feat.transpose(1, 2)  # [B, L, D]

            channel_feats.append(feat)

        # [B, L, C, D]
        stacked_feats = torch.stack(channel_feats, dim=2)

        # ------------------------------------------------------------
        # Step 2: dynamic variable fusion
        # ------------------------------------------------------------
        var_logits = self.var_attention(stacked_feats)  # [B, L, C, 1]
        var_weights = torch.softmax(var_logits, dim=2)  # [B, L, C, 1]

        fused_feat = torch.sum(stacked_feats * var_weights, dim=2)  # [B, L, D]

        # ------------------------------------------------------------
        # Step 3: positional encoding + Transformer encoder
        # ------------------------------------------------------------
        encoded_feat = self.pos_encoder(fused_feat)  # [B, L, D]

        first_layer_attn = None

        for layer_idx, layer in enumerate(self.encoder_layers):
            need_attn = return_attention and (layer_idx == 0)

            encoded_feat, attn_matrix = layer(
                encoded_feat,
                return_attention=need_attn,
            )

            if layer_idx == 0:
                first_layer_attn = attn_matrix

        # ------------------------------------------------------------
        # Step 4: sequence-to-sequence regression
        # ------------------------------------------------------------
        out = self.regressor(encoded_feat)  # [B, L, out_channels]
        out = out.transpose(1, 2)  # [B, out_channels, L]

        # ------------------------------------------------------------
        # Step 5: build interpretability outputs
        # ------------------------------------------------------------
        spectral_gains = torch.stack(gain_records, dim=0)  # [C, K]
        phases = torch.stack(phase_records, dim=0)  # [C, K]
        spectral_weights = torch.stack(spectral_weight_records, dim=0)  # [C, K-1]

        sample_spectral_importance = torch.stack(
            sample_spectral_importance_records,
            dim=1,
        )  # [B, C, K-1]

        wavelength_bins_m = self.spectral_filters[0].wavelength_bins_m  # [K-1]
        spatial_freq_bins_cycle_per_m = (
            self.spectral_filters[0].spatial_freq_bins_cycle_per_m[1:]
        )  # [K-1]

        topk = min(self.topk, spectral_weights.size(-1))

        # 通道级 top-k 敏感波长
        topk_weights, topk_indices = torch.topk(
            spectral_weights,
            k=topk,
            dim=-1,
        )  # [C, topk]

        topk_wavelengths_m = wavelength_bins_m[topk_indices]  # [C, topk]
        topk_spatial_freqs_cycle_per_m = spatial_freq_bins_cycle_per_m[topk_indices]

        # 动态变量平均贡献
        var_contributions = var_weights.squeeze(-1)  # [B, L, C]
        mean_var_contributions = var_contributions.mean(dim=(0, 1))  # [C]

        # 全局敏感波长:
        # 将变量贡献和每个变量的频谱权重融合，得到整个模型的总体敏感波长分布。
        global_spectral_importance = (
            spectral_weights * mean_var_contributions[:, None]
        ).sum(dim=0)  # [K-1]

        global_spectral_importance = global_spectral_importance / (
            global_spectral_importance.sum() + 1e-8
        )

        global_topk_weights, global_topk_indices = torch.topk(
            global_spectral_importance,
            k=topk,
            dim=-1,
        )  # [topk]

        global_topk_wavelengths_m = wavelength_bins_m[global_topk_indices]
        global_topk_spatial_freqs_cycle_per_m = (
            spatial_freq_bins_cycle_per_m[global_topk_indices]
        )

        interpretability_dict = {
            # 频域解释
            "spectral_gains": spectral_gains,  # [C, K]
            "phases": phases,  # [C, K]
            "spectral_weights": spectral_weights,  # [C, K-1]
            "sample_spectral_importance": sample_spectral_importance,  # [B, C, K-1]

            # 物理频率/波长坐标
            "wavelength_bins_m": wavelength_bins_m,  # [K-1]
            "spatial_freq_bins_cycle_per_m": spatial_freq_bins_cycle_per_m,  # [K-1]

            # 通道级敏感波长
            "topk_wavelengths_m": topk_wavelengths_m,  # [C, topk]
            "topk_spatial_freqs_cycle_per_m": topk_spatial_freqs_cycle_per_m,  # [C, topk]
            "topk_weights": topk_weights,  # [C, topk]

            # 全局敏感波长，可直接用于后续MBD参数标定
            "global_spectral_importance": global_spectral_importance,  # [K-1]
            "global_topk_wavelengths_m": global_topk_wavelengths_m,  # [topk]
            "global_topk_spatial_freqs_cycle_per_m": global_topk_spatial_freqs_cycle_per_m,  # [topk]
            "global_topk_weights": global_topk_weights,  # [topk]

            # 变量贡献解释
            "var_contributions": var_contributions,  # [B, L, C]
            "mean_var_contributions": mean_var_contributions,  # [C]

            # 空间依赖解释
            "attn_matrix": first_layer_attn,  # [B, n_heads, L, L] or None
        }

        return out, interpretability_dict

    def spectral_regularization_loss(self) -> torch.Tensor:
        """
        频域滤波器正则项。

        训练时可以加入:
            loss = data_loss + lambda_reg * model.spectral_regularization_loss()
        """
        losses = [
            spectral_filter.regularization_loss()
            for spectral_filter in self.spectral_filters
        ]
        return torch.stack(losses).sum()


# ============================================================
# 5. Optional: Time-Frequency Regression Loss
# ============================================================

class TimeFrequencyRegressionLoss(nn.Module):
    """
    推荐训练损失。

    目的:
    1. time MSE 保证时域拟合；
    2. frequency log-amplitude loss 保证PSD/主频峰值更接近；
    3. derivative loss 减少过度平滑；
    4. peak loss 缓解极端响应削峰；
    5. spectral regularization 保证频域解释平滑稳定。
    """
    def __init__(
        self,
        time_weight: float = 1.0,
        freq_weight: float = 0.1,
        diff_weight: float = 0.05,
        peak_weight: float = 0.05,
        spectral_reg_weight: float = 1e-4,
    ):
        super().__init__()

        self.time_weight = time_weight
        self.freq_weight = freq_weight
        self.diff_weight = diff_weight
        self.peak_weight = peak_weight
        self.spectral_reg_weight = spectral_reg_weight

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        model: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        pred:
            [B, out_channels, L]
        target:
            [B, out_channels, L]
        """
        if pred.shape != target.shape:
            raise ValueError(
                f"pred and target should have the same shape, "
                f"got pred={pred.shape}, target={target.shape}."
            )

        # FFT kernels do not support bfloat16/float16 on every backend.
        # Keep gradients, but compute the multi-objective loss in float32.
        pred = pred.float()
        target = target.float()

        # 1. 时域MSE
        loss_time = F.mse_loss(pred, target)

        # 2. 频域log-amplitude loss
        pred_fft = torch.fft.rfft(pred, dim=-1)
        target_fft = torch.fft.rfft(target, dim=-1)

        pred_amp = torch.log1p(torch.abs(pred_fft))
        target_amp = torch.log1p(torch.abs(target_fft))

        loss_freq = F.mse_loss(pred_amp, target_amp)

        # 3. 一阶差分loss，减少过度平滑
        pred_diff = pred[..., 1:] - pred[..., :-1]
        target_diff = target[..., 1:] - target[..., :-1]

        loss_diff = F.mse_loss(pred_diff, target_diff)

        # 4. 峰值loss，缓解极端工况削峰
        pred_peak = pred.abs().amax(dim=-1)
        target_peak = target.abs().amax(dim=-1)

        loss_peak = F.mse_loss(pred_peak, target_peak)

        # 5. 频谱解释正则
        loss_reg = pred.new_tensor(0.0)

        if model is not None and self.spectral_reg_weight > 0:
            if hasattr(model, "spectral_regularization_loss"):
                loss_reg = model.spectral_regularization_loss()

        total_loss = (
            self.time_weight * loss_time
            + self.freq_weight * loss_freq
            + self.diff_weight * loss_diff
            + self.peak_weight * loss_peak
            + self.spectral_reg_weight * loss_reg
        )

        loss_items = {
            "loss_total": total_loss.detach(),
            "loss_time_mse": loss_time.detach(),
            "loss_freq_logamp": loss_freq.detach(),
            "loss_diff": loss_diff.detach(),
            "loss_peak": loss_peak.detach(),
            "loss_spectral_reg": loss_reg.detach(),
        }

        return total_loss, loss_items
