import torch
import torch.nn as nn
import torch.fft

class SpectralAttention1D(nn.Module):
    def __init__(self, seq_len: int):
        super().__init__()
        self.seq_len = seq_len
        self.num_freqs = seq_len // 2 + 1
        self.freq_weights = nn.Parameter(torch.ones(self.num_freqs))
        
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x shape: (Batch, d_model, SeqLen)
        x_fft = torch.fft.rfft(x, dim=-1)
        x_fft_weighted = x_fft * self.freq_weights # 广播机制
        x_out = torch.fft.irfft(x_fft_weighted, n=self.seq_len, dim=-1)
        return x_out, self.freq_weights

class SSTE_Regressor(nn.Module):
    # 【修改点 1】：显式传入 seq_len
    def __init__(self, config: dict, seq_len: int):
        super().__init__()
        d_model = config['d_model']
        
        self.fusion = nn.Sequential(
            nn.Conv1d(config['in_channels'], d_model, kernel_size=5, padding=2),
            nn.BatchNorm1d(d_model),
            nn.GELU()
        )
        
        # 【修改点 2】：直接使用传入的 seq_len
        self.spectral_attn = SpectralAttention1D(seq_len)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=config['n_heads'], 
            dim_feedforward=d_model * 4,
            dropout=config['dropout'],
            batch_first=True,
            activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config['num_layers'])
        
        self.regressor = nn.Linear(d_model, config['out_channels'])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.fusion(x) 
        x, freq_weights = self.spectral_attn(x)
        
        x = x.permute(0, 2, 1) 
        x = self.encoder(x)
        
        out = self.regressor(x) 
        out = out.permute(0, 2, 1) 
        
        return out, freq_weights