#!/bin/bash

# 分布式SFT训练启动脚本
# 使用 torchrun 启动多GPU训练

echo "🚀 分布式SFT训练启动 (DDP)"
echo "================================"

# 检查参数
NUM_GPUS=${1:-2}  # 默认使用2个GPU

echo "📋 配置信息:"
echo "   使用GPU数量: $NUM_GPUS"
echo "   配置文件: config.json"
echo ""

# 检查GPU数量
AVAILABLE_GPUS=$(python -c "import torch; print(torch.cuda.device_count())")
echo "💻 系统信息:"
echo "   可用GPU数量: $AVAILABLE_GPUS"

if [ "$NUM_GPUS" -gt "$AVAILABLE_GPUS" ]; then
    echo "⚠️  警告: 请求的GPU数($NUM_GPUS) 大于可用GPU数($AVAILABLE_GPUS)"
    echo "   将使用所有可用的 $AVAILABLE_GPUS 个GPU"
    NUM_GPUS=$AVAILABLE_GPUS
fi

# 显示将使用的GPU
python -c "
import torch
print('\n🔧 GPU详情:')
for i in range(min($NUM_GPUS, torch.cuda.device_count())):
    name = torch.cuda.get_device_name(i)
    print(f'   GPU {i}: {name}')
"

echo ""
echo "🚀 启动分布式训练..."
echo "================================"
echo ""

# 创建日志目录
mkdir -p logs

# 生成日志文件名
LOG_FILE="logs/training_ddp_${NUM_GPUS}gpu_$(date +%Y%m%d_%H%M%S).log"
echo "📝 日志文件: $LOG_FILE"
echo ""

# 使用torchrun启动分布式训练，并保存日志
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --nnodes=1 \
    --node_rank=0 \
    train_ddp.py --config config.json 2>&1 | tee "$LOG_FILE"

echo ""
echo "✅ 分布式训练完成！"
echo "📄 日志已保存到: $LOG_FILE"
echo ""
echo "💡 提示:"
echo "   - 模型保存在: ./checkpoints/"
echo "   - 可以使用不同GPU数量: ./start_training_ddp.sh 4"
echo "   - 查看单GPU版本: ./start_training.sh"

