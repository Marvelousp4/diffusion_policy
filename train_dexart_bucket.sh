#!/bin/bash
cd /home/lbai46/Documents/diffusion_policy
source ~/miniconda3/etc/profile.d/conda.sh
conda activate robodiff
python train.py --config-name=dexart_bucket_diffusion_image

# diffusion_policy/config/dexart_bucket_diffusion_flowpoints.yaml