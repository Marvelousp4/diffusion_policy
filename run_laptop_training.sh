#!/bin/bash

# 激活conda环境并运行laptop训练
source ~/miniconda3/etc/profile.d/conda.sh
conda activate robodiff

# 运行训练
python train.py --config-name=dexart_laptop_diffusion_image.yaml
