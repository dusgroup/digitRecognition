# 依赖环境说明

测试环境：Windows 11、Python 3.12.14、PyTorch 2.5.1+cu121、CUDA 12.1、Ultralytics 8.3.202（本仓库源码）。

```bash
# 1. 安装与显卡匹配的 PyTorch
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 2. 安装训练与评估依赖
pip install -r requirements.txt

# 3. （可选）标注工具
pip install labelImg
```

主要依赖版本：torch 2.5.1+cu121、torchvision 0.20.1+cu121、numpy 2.3.5、opencv-python 5.1.0.95、
pillow 12.3.0、PyYAML 6.0.5、matplotlib 3.11.2、scipy 1.18.1、requests 2.34.2、psutil 7.2.2、
polars 2.2.0、ultralytics-thop 2.2.6、prettytable 3.19.0、pandas 3.0.1。
