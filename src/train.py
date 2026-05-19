import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0" # 单卡安全锁

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
import yaml
import numpy as np

from src.data.dataset import get_dataloaders
from src.utils.visualizer import InterpretabilityVisualizer

# 引入所有备选模型
from src.models.interpretable_vti import Interpretable_VTI_Regressor
from src.models.baselines import LSTM_Regressor, Standard_Transformer_Regressor, Ablation_VTI_Regressor

def get_model(config_model, seq_len, run_model_name):
    """模型工厂函数：根据 yaml 字符串返回对应模型"""
    print(f"\n[Model Factory] 正在实例化模型: {run_model_name}")
    if run_model_name == "LSTM":
        return LSTM_Regressor(config_model, seq_len)
    elif run_model_name == "Standard_Transformer":
        return Standard_Transformer_Regressor(config_model, seq_len)
    elif run_model_name == "Ablation_VTI":
        return Ablation_VTI_Regressor(config_model, seq_len)
    elif run_model_name == "Interpretable_VTI":
        return Interpretable_VTI_Regressor(config_model, seq_len)
    else:
        raise ValueError(f"❌ 未知的模型类型: {run_model_name}")

def train():
    with open("config/default.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_model_name = config.get("run_model", "Interpretable_VTI")
    
    # 根据模型名字隔离输出目录，防串接覆盖
    os.makedirs("outputs/checkpoints", exist_ok=True)
    evo_dir = f"outputs/figures/{run_model_name}_training_evolution"
    os.makedirs(evo_dir, exist_ok=True)
    
    train_loader, val_loader, _ = get_dataloaders(config)
    viz = InterpretabilityVisualizer()
    fixed_val_x, fixed_val_y = next(iter(val_loader))
    fixed_val_x = fixed_val_x[0:1].to(device) 
    
    # 调用工厂获取目标模型
    model = get_model(config['model'], config['data']['seq_len'], run_model_name).to(device)
    
    criterion = nn.HuberLoss(delta=1.0) 
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['training']['learning_rate'], weight_decay=float(config['training']['weight_decay']))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['training']['epochs'], eta_min=1e-6)
    scaler = GradScaler('cuda')
    
    best_val_loss = float('inf')
    epochs = config['training']['epochs']
    vis_interval = config['training'].get('vis_interval', 10)
    
    print(f"🚀 [Start] 开始训练 {run_model_name}...")
    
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
        
        print(f"Epoch [{epoch+1:03d}/{epochs}] LR: {scheduler.get_last_lr()[0]:.2e} | "
              f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
              
        # ==========================================
        # 兼容性动态抓拍 (只有具备解释字典的模型才出图)
        # ==========================================
        if (epoch == 0) or ((epoch + 1) % vis_interval == 0):
            with torch.no_grad():
                sample_preds, interpret_dict = model(fixed_val_x)
                
                # 如果是 LSTM 或标准 Transformer，不具有可解释性字典，只画拟合图
                if "amplitudes" in interpret_dict:
                    freqs = np.fft.rfftfreq(config['data']['seq_len'], d=0.25)[1:]
                    amps = [amp[1:].detach().cpu().numpy() for amp in interpret_dict["amplitudes"]]
                    phases = [phase[1:].detach().cpu().numpy() for phase in interpret_dict["phases"]]
                    viz.plot_pseudo_bode(freqs, amps, phases, save_path=f"{evo_dir}/Epoch_{epoch+1:03d}_Bode.png")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            # 权重文件自动按模型名称独立保存
            save_path = f"outputs/checkpoints/best_{run_model_name}.pth"
            torch.save(model.state_dict(), save_path)
            print(f"  [✓] 最佳权重已保存至 {save_path}")
        else:
            patience_counter += 1
            if patience_counter >= config['training']['patience']:
                print(f"\n[!] 触发 Early Stopping。")
                break

if __name__ == "__main__":
    train()