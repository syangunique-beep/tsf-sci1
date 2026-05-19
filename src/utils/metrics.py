# src/utils/metrics.py
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.signal import welch

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, fs: float = 4.0) -> dict:
    y_true, y_pred = y_true.flatten(), y_pred.flatten()
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # 计算频域 PSD 的皮尔逊相关系数
    _, psd_true = welch(y_true, fs=fs, nperseg=256)
    _, psd_pred = welch(y_pred, fs=fs, nperseg=256)
    psd_corr = np.corrcoef(psd_true, psd_pred)[0, 1]
    
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "PSD_Corr": psd_corr}