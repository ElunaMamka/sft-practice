# 📋 日志管理说明

## 📁 日志文件位置

所有训练日志统一保存在 `logs/` 目录下。

### 单GPU训练日志
```bash
logs/training_YYYYMMDD_HHMMSS.log
```
**示例**: `logs/training_20251026_114453.log`

### 多GPU分布式训练日志
```bash
logs/training_ddp_[N]gpu_YYYYMMDD_HHMMSS.log
```
**示例**: 
- `logs/training_ddp_2gpu_20251026_120000.log` (2个GPU)
- `logs/training_ddp_4gpu_20251026_120000.log` (4个GPU)

## 🔍 查看日志

### 查看最新的日志文件
```bash
ls -lt logs/*.log | head -1
```

### 实时查看训练日志（训练进行中）
```bash
tail -f logs/training_ddp_2gpu_*.log
```

### 查看最近10行日志
```bash
tail -10 logs/training_20251026_114453.log
```

### 搜索日志中的关键信息
```bash
# 查找loss信息
grep "loss" logs/training_*.log

# 查找错误信息
grep -i "error" logs/training_*.log

# 查找显存使用
grep "显存" logs/training_*.log
```

## 📊 日志内容说明

### 单GPU训练日志包含
- ✅ 训练配置信息
- ✅ 模型加载信息
- ✅ 数据加载信息
- ✅ 每个epoch的训练进度
- ✅ Loss、PPL、学习率变化
- ✅ 模型保存位置

### 多GPU分布式训练日志包含
- ✅ 所有单GPU的内容
- ✅ 每个GPU (Rank)的信息
- ✅ 分布式环境初始化信息
- ✅ 梯度同步信息

**注意**: 分布式训练会显示多个进程的输出，主要关注 `Rank 0` 的输出。

## 🧹 日志清理

### 删除旧日志（保留最近5个）
```bash
cd logs
ls -t training*.log | tail -n +6 | xargs rm -f
```

### 压缩旧日志
```bash
# 压缩7天前的日志
find logs/ -name "*.log" -mtime +7 -exec gzip {} \;
```

### 清空所有日志
```bash
rm -f logs/*.log
```

## 🔄 日志轮转

如果需要长时间训练多次，建议定期清理日志：

```bash
#!/bin/bash
# 每次训练前清理超过10个的旧日志

LOG_DIR="logs"
MAX_LOGS=10

LOG_COUNT=$(ls -1 $LOG_DIR/*.log 2>/dev/null | wc -l)

if [ $LOG_COUNT -gt $MAX_LOGS ]; then
    echo "🧹 清理旧日志..."
    ls -t $LOG_DIR/*.log | tail -n +$((MAX_LOGS+1)) | xargs rm -f
    echo "✅ 已清理 $((LOG_COUNT - MAX_LOGS)) 个旧日志"
fi
```

## 📈 日志分析技巧

### 提取所有epoch的平均loss
```bash
grep "Epoch.*完成.*Loss" logs/training_*.log | awk '{print $NF}'
```

### 统计训练时间
```bash
# 查看日志文件的起始和结束时间
stat logs/training_20251026_114453.log
```

### 查看显存峰值
```bash
grep "显存" logs/training_*.log | tail -1
```

## 🚨 常见问题

### Q: 为什么没有生成日志文件？
**A**: 确保使用启动脚本运行：
- 单GPU: `./start_training.sh`
- 多GPU: `./start_training_ddp.sh 2`

如果直接运行 `python train.py`，输出只会显示在终端。

### Q: 如何在后台运行并保存日志？
**A**: 使用 `run_background.sh` 中的方法：
```bash
# 方法1: nohup
nohup ./start_training.sh > training.log 2>&1 &

# 方法2: screen
screen -S training
./start_training.sh
# Ctrl+A, D 分离

# 方法3: tmux
tmux new -s training
./start_training.sh
# Ctrl+B, D 分离
```

### Q: 分布式训练日志看起来很混乱？
**A**: 这是正常的，因为多个进程同时输出。主要关注 `Rank 0` 的输出即可，它是主进程。

可以过滤输出：
```bash
grep "Rank 0" logs/training_ddp_2gpu_*.log
```

### Q: 日志文件太大怎么办？
**A**: 
1. 压缩旧日志: `gzip logs/old_training.log`
2. 只保存最近的日志
3. 修改代码减少日志输出频率

## 💡 最佳实践

1. **每次训练前检查日志目录**
   ```bash
   ls -lh logs/
   ```

2. **定期备份重要的训练日志**
   ```bash
   cp logs/training_important.log backups/
   ```

3. **使用描述性的实验名称（在WandB中）**
   ```python
   wandb.init(
       project="sft-training",
       name="experiment_name_2024-10-26"  # 自定义名称
   )
   ```

4. **训练完成后检查日志**
   ```bash
   # 检查是否有错误
   grep -i "error\|exception" logs/latest.log
   
   # 检查最终结果
   tail -20 logs/latest.log
   ```

## 📝 日志文件对比

| 特性 | 本地日志文件 | WandB在线日志 |
|------|-------------|--------------|
| 保存位置 | `logs/` 目录 | WandB云端 |
| 实时查看 | ✅ `tail -f` | ✅ Web界面 |
| 可视化 | ❌ 需手动分析 | ✅ 自动图表 |
| 历史记录 | ✅ 长期保存 | ✅ 永久保存 |
| 离线访问 | ✅ | ❌ 需联网 |
| 多实验对比 | ❌ 困难 | ✅ 方便 |

**建议**: 两者结合使用，本地日志用于调试，WandB用于分析和展示。

---

**日志目录结构示例**:
```
logs/
├── training_20251026_114453.log          # 单GPU训练日志
├── training_ddp_2gpu_20251026_120000.log # 2GPU分布式训练
├── training_ddp_4gpu_20251026_130000.log # 4GPU分布式训练
└── old_logs/                             # 归档的旧日志
    ├── training_20251025_*.log.gz
    └── ...
```

