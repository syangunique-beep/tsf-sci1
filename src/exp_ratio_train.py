# src/exp_ratio_train.py
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
import yaml
import numpy as np

from src.data.dataset import get_dataloaders
from src.models.interpretable_vti import Interpretable_VTI_Regressor

def train_ratio_90():
    with open("config/default.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    # ==========================================
    # 【实验核心】在内存中动态覆写切分比例 90% : 5% : 5%
    # ==========================================
    config['data']['train_ratio'] = 0.90
    config['data']['val_ratio'] = 0.05
    config['data']['test_ratio'] = 0.05
    
    # 隔离输出目录
    os.makedirs("outputs/checkpoints", exist_ok=True)
    evo_dir = "outputs/figures/Ratio90_training_evolution"
    os.makedirs(evo_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n📦 [Data] 正在以 90% : 5% : 5% 的比例重新切分数据集...")
    train_loader, val_loader, _ = get_dataloaders(config)
    
    model = Interpretable_VTI_Regressor(config['model'], config['data']['seq_len']).to(device)
    
    # 【修改点】：恢复使用稳定抗噪的 HuberLoss
    print("💡 启用标准 HuberLoss (delta=1.0)...")
    criterion = nn.HuberLoss(delta=1.0) 
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['training']['learning_rate'], weight_decay=float(config['training']['weight_decay']))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['training']['epochs'], eta_min=1e-6)
    scaler = GradScaler('cuda')
    
    best_val_loss = float('inf')
    epochs = config['training']['epochs']
    patience_counter = 0
    
    print("\n🚀 [Experiment] 扩充数据集模型 (Ratio 90%) 训练启动...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            with autocast('cuda', dtype=torch.bfloat16):
                preds, _ = model(batch_x) 
                loss = criterion(preds, batch_y)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
            
        scheduler.step()
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                with autocast('cuda', dtype=torch.bfloat16):
                    preds, _ = model(batch_x)
                    loss = criterion(preds, batch_y)
                val_loss += loss.item()
                
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch [{epoch+1:03d}/{epochs}] Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            # 保存为独立的对比模型权重
            save_path = "outputs/checkpoints/best_Interpretable_VTI_Ratio90.pth"
            torch.save(model.state_dict(), save_path)
            print(f"  [✓] 最佳权重已保存至 {save_path}")
        else:
            patience_counter += 1
            if patience_counter >= config['training']['patience']:
                print(f"\n[!] 触发 Early Stopping。")
                break

if __name__ == "__main__":
    train_ratio_90()