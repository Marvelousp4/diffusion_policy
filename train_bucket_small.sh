#!/bin/bash

# 训练bucket任务的脚本 - 使用小模型配置避免内存问题

echo "=== 启动Dexart Bucket训练 ==="
echo "日期: $(date)"
echo "工作目录: $(pwd)"
echo ""

# 检查磁盘空间
echo "=== 磁盘空间检查 ==="
df -h . | grep -v "Filesystem"
echo ""

# 清理wandb缓存来释放空间
echo "=== 清理wandb缓存 ==="
if [ -d "wandb" ]; then
    echo "找到wandb目录,清理中..."
    find wandb -name "*.wandb" -type f -delete 2>/dev/null || true
    echo "清理完成"
fi
echo ""

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=offline

# 运行训练
echo "=== 开始训练 ==="
/home/lbai46/miniconda3/envs/robodiff/bin/python train.py \
    --config-name=dexart_bucket_diffusion_policy \
    2>&1 | tee -a training_bucket_$(date +%Y%m%d_%H%M%S).log

echo ""
echo "=== 训练结束 ==="
echo "日期: $(date)"
