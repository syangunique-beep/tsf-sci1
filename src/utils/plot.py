# src/utils/plot.py
import matplotlib.pyplot as plt
import numpy as np

def plot_sci_wavelength_heatmap(freq_weights: np.ndarray, seq_len: int, dx: float = 0.25, save_path: str = None):
    plt.rcParams['font.family'] = 'serif'
    spatial_freqs = np.fft.rfftfreq(seq_len, d=dx)
    
    valid_idx = 1 # 截断无穷大直流波长
    wavelengths = 1.0 / spatial_freqs[valid_idx:]
    weights = np.abs(freq_weights[valid_idx:])
    
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.plot(wavelengths, weights, color='#d62728', linewidth=2.5)
    ax.fill_between(wavelengths, weights, color='#d62728', alpha=0.2)
    
    ax.set_xscale('log')
    ax.set_xlim(1, 100)
    
    peak_idx = np.argmax(weights)
    peak_w, peak_v = wavelengths[peak_idx], weights[peak_idx]
    
    ax.annotate(f'Sensitive Core:\n$\lambda$ = {peak_w:.1f} m', 
                xy=(peak_w, peak_v), xytext=(peak_w*1.5, peak_v*0.9),
                arrowprops=dict(facecolor='black', shrink=0.05, width=1.5),
                fontsize=12, fontweight='bold')
    
    ax.set_xlabel('Geometric Irregularity Wavelength (m)', fontsize=13)
    ax.set_ylabel('Spectral Attention Magnitude', fontsize=13)
    ax.grid(True, which="both", ls="--", alpha=0.5)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def plot_fitting_envelope(y_true: np.ndarray, y_pred: np.ndarray, save_path: str = None):
    plt.rcParams['font.family'] = 'serif'
    fig, ax = plt.subplots(figsize=(10, 4), dpi=300)
    
    display_len = min(400, len(y_true))
    x_axis = np.arange(display_len) * 0.25
    
    ax.plot(x_axis, y_true[:display_len], color='black', label='Ground Truth', linewidth=1.5)
    ax.plot(x_axis, y_pred[:display_len], color='#1f77b4', linestyle='--', label='SSTE Predicted', linewidth=2)
    
    ax.set_xlabel('Track Mileage (m)', fontsize=13)
    ax.set_ylabel('Acceleration (Z-Score)', fontsize=13)
    ax.legend(loc='upper right', frameon=False)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()