# Rail SSTE Registration (轨道车辆空频域双向配准项目)

本项目实现了基于**空频域解耦纯编码网络 (SSTE)** 的轨道车辆动力学深度拟合与物理可解释性提取。专为高水平 SCI 论文实验设计。

## 📁 目录结构说明

* `config/`: 存放实验参数 (`default.yaml`)。
* `data/raw/`: 存放原始轨道几何 `.csv` 文件。
* `data/processed/`: 存放经过延时补偿和Z-Score归一化的数据。
* `src/`: 核心代码（数据加载、模型定义、训练测试脚本）。
* `outputs/`: 自动保存的模型权重 (`.pth`) 和高质量 PDF 绘图。

## ⚙️ 环境依赖 (Environment Setup)

请确保你的 Python 版本为 3.8 ~ 3.13。安装核心依赖：
```bash
pip install torch pandas numpy matplotlib pyyaml