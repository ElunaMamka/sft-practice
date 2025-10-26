#!/bin/bash

# 后台启动训练脚本
# 用法: ./run_background.sh

echo "🚀 准备后台启动训练..."

# 创建日志目录
mkdir -p logs

# 生成日志文件名
LOG_FILE="logs/training_$(date +%Y%m%d_%H%M%S).log"

# 后台启动训练
nohup ./start_training.sh > "$LOG_FILE" 2>&1 &

# 保存进程ID
PID=$!
echo $PID > train.pid

echo "✅ 训练已在后台启动！"
echo "   进程ID: $PID"
echo "   日志文件: $LOG_FILE"
echo ""
echo "📊 查看训练日志："
echo "   tail -f $LOG_FILE"
echo ""
echo "🛑 停止训练："
echo "   kill \$(cat train.pid)"
echo ""
echo "📈 查看WandB："
echo "   https://wandb.ai"

# 等待3秒，显示初始日志
sleep 3
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📝 初始日志："
tail -20 "$LOG_FILE"

