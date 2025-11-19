#!/bin/bash

# 激活conda环境并运行toilet训练
source ~/miniconda3/etc/profile.d/conda.sh
conda activate robodiff

# 运行训练
python train.py --config-name=dexart_toilet_diffusion_image.yaml
