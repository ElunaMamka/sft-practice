#!/bin/bash

# 简化的SFT训练启动脚本

echo "🚀 SFT训练启动"
echo "=================="

# 检查Python环境
echo "🐍 检查Python环境..."
python --version

# 检查GPU
echo "🔧 检查GPU..."
python -c "
import torch
if torch.cuda.is_available():
    print(f'✅ 检测到 {torch.cuda.device_count()} 个GPU')
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
else:
    print('⚠️  未检测到GPU')
"

# 创建输出目录
mkdir -p checkpoints
mkdir -p logs

echo ""
echo "🚀 开始训练..."
echo "============="

# 启动训练
python train.py --config config.json 2>&1 | tee logs/training_$(date +%Y%m%d_%H%M%S).log

echo ""
echo "✅ 训练脚本执行完成！"
