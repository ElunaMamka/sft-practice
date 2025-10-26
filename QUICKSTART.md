# 🚀 快速开始指南

> 5分钟内启动你的第一次SFT训练！

## 📋 前置要求

- Python 3.8+
- CUDA 11.8+
- 至少8GB显存的GPU（推荐RTX 4090）
- 已下载模型和数据集

## ⚡ 三步开始训练

### 步骤1：安装依赖（1分钟）

```bash
cd /data/tianjh/work/course_SFT
pip install -r requirements.txt
```

### 步骤2：配置WandB（首次使用，1分钟）

```bash
wandb login
# 访问显示的链接，复制API key并粘贴
```

如果不想使用WandB，修改`train.py`第52行：
```python
trainer = Trainer(model, train_dataloader, config, use_wandb=False)
```

### 步骤3：启动训练（1分钟启动，15分钟完成）

**单GPU训练（基础）：**
```bash
./start_training.sh
```

**多GPU训练（进阶）：**
```bash
# 使用2个GPU
./start_training_ddp.sh

# 使用4个GPU
./start_training_ddp.sh 4
```

## 📊 实时监控

### 方式1：命令行输出
训练开始后，会看到实时的进度条：
```
Epoch 1: 100%|████████| 515/515 [08:23<00:00, loss=2.1234, ppl=8.36, lr=5.00e-05]
```

### 方式2：WandB面板
1. 训练开始后，终端会显示WandB链接
2. 点击链接或访问：https://wandb.ai/你的用户名/sft-training
3. 实时查看：
   - 📈 Loss和Perplexity曲线
   - 💾 显存占用详情
   - 📊 学习率变化
   - 🎯 梯度范数

## 🔍 检查训练结果

训练完成后，模型会保存在：
```
./checkpoints/
├── epoch_1/
├── epoch_2/
├── epoch_3/
└── final_model/
```

## 🧪 测试模型（可选）

```bash
python app.py
# 访问 http://localhost:7860
```

在Web界面输入问题，查看模型回复效果。

## 🛠️ 后台运行（可选）

如果需要后台运行训练：

```bash
# 方法1：nohup
nohup ./start_training.sh > training.log 2>&1 &

# 方法2：screen
screen -S sft_training
./start_training.sh
# 按 Ctrl+A 然后 D 离开

# 方法3：tmux
tmux new -s sft_training
./start_training.sh
# 按 Ctrl+B 然后 D 离开
```

详见：`run_background.sh`

## ❌ 常见问题

### 问题1：显存不足 (CUDA out of memory)

**解决方法**：修改`config.json`
```json
{
  "training": {
    "batch_size": 1,              // 从2改为1
    "gradient_accumulation_steps": 16  // 从8改为16
  },
  "data": {
    "max_length": 512             // 从1024改为512
  }
}
```

### 问题2：WandB连接失败

**解决方法**：
```bash
# 方案1：重新登录
wandb login --relogin

# 方案2：使用离线模式
export WANDB_MODE=offline
./start_training.sh

# 方案3：禁用WandB
# 修改train.py，设置use_wandb=False
```

### 问题3：模型加载失败

**检查**：
```bash
# 确认模型路径
ls /data/tianjh/work/models/Qwen3/0.6B-Base/

# 应该包含：
# - config.json
# - model.safetensors 或 pytorch_model.bin
# - tokenizer.json
```

### 问题4：数据加载失败

**检查**：
```bash
# 确认数据路径
ls /data/tianjh/work/dataset/lima/

# 应该包含：
# - train.jsonl
# - test.jsonl（可选）
```

## 📚 深入学习

- **教学课程**：查看 `TEACHING_ORDER.md`
- **课前准备**：查看 `PRE_TRAINING_GUIDE.md`
- **WandB使用**：查看 `WANDB_GUIDE.md`
- **分布式训练**：查看 `DDP_GUIDE.md`
- **项目说明**：查看 `README.md`

## 🎯 训练预期

### 单GPU训练（RTX 4090）
- ⏱️ **训练时间**：约15分钟
- 💾 **显存占用**：7-9GB
- 📊 **最终Loss**：约1.5-2.0
- 🎯 **最终PPL**：约4.5-7.4

### 多GPU训练（2×RTX 4090）
- ⏱️ **训练时间**：约8分钟
- 💾 **每GPU显存**：7-9GB
- 📈 **加速比**：约2x
- 🎯 **效果相同**：与单GPU一致

## 🎉 成功标志

训练成功完成时，你会看到：

```
================================================================================
🎉 训练完成！
================================================================================
✅ Epoch 1 完成 - Loss: 2.1234, PPL: 8.36
✅ Epoch 2 完成 - Loss: 1.7891, PPL: 5.98
✅ Epoch 3 完成 - Loss: 1.5678, PPL: 4.80
💾 模型已保存: ./checkpoints/final_model
```

WandB面板会显示完整的训练曲线，显存占用稳定在7-9GB。

---

## 💡 下一步

1. **尝试不同超参数**：修改`config.json`中的学习率、LoRA rank等
2. **使用自己的数据**：替换Lima数据集
3. **部署模型**：使用`app.py`创建Web演示
4. **进阶学习**：尝试多GPU分布式训练

**祝训练顺利！** 🚀

