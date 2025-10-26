# 📊 WandB 监控使用指南

## 🎯 功能说明

本训练代码已集成 WandB (Weights & Biases) 实时监控，可以在训练过程中实时观察各种指标和显存使用情况。

## 📈 监控的指标

### 1. 训练指标
- `train/loss` - 每步的训练损失
- `train/perplexity` - 困惑度（越低越好）
- `train/learning_rate` - 学习率变化曲线（warmup + linear decay）
- `train/grad_norm` - 梯度范数（监控训练稳定性）
- `train/epoch` - 当前训练进度
- `train/step` - 全局步数

### 2. Epoch级别指标
- `epoch` - 当前epoch编号
- `epoch_avg_loss` - 每个epoch的平均loss
- `epoch_avg_ppl` - 每个epoch的平均困惑度

### 3. 显存监控（每10步记录一次）⭐教学重点
- `memory/total_allocated_gb` - GPU总分配显存
- `memory/total_reserved_gb` - GPU总预留显存
- `memory/max_allocated_gb` - 峰值显存使用
- `memory/frozen_params_gb` - 冻结参数占用（原始模型）
- `memory/lora_params_gb` - LoRA参数占用
- `memory/trainable_params_gb` - 其他可训练参数占用
- `memory/optimizer_states_gb` - 优化器状态占用（AdamW的momentum和variance）
- `memory/activations_gradients_gb` - 激活值和梯度占用
- `memory/gpu_utilization_%` - GPU利用率

### 4. 模型参数和梯度分布（自动记录）
- 所有层的参数分布直方图
- 梯度分布
- 参数更新幅度

## 🚀 使用方法

### 首次使用

1. **安装wandb**
```bash
pip install wandb
```

2. **登录wandb**
```bash
wandb login
```
会提示你访问一个链接获取API key，输入即可。

### 启动训练

```bash
# 方式1：使用启动脚本（推荐）
./start_training.sh

# 方式2：直接运行
python train.py --config config.json
```

训练开始后会自动：
- 创建项目：`sft-training`
- 运行名称：`lora-r8-lr5e-05`（自动根据配置命名）
- 实时上传所有指标

### 禁用WandB

如果不想使用WandB，在 `train.py` 中修改：

```python
# 找到这一行
trainer = Trainer(model, train_dataloader, config, use_wandb=True)

# 改为
trainer = Trainer(model, train_dataloader, config, use_wandb=False)
```

## 🎓 教学演示要点

### 1. 显存分析教学

在WandB面板中，可以清晰地看到：

```
显存分布（以0.6B模型为例）:
├── 冻结参数: ~1.2 GB    (原始模型权重，bfloat16)
├── LoRA参数: ~0.02 GB   (只有1.6%！)
├── 优化器状态: ~0.04 GB (AdamW的momentum和variance)
└── 激活值+梯度: ~6-8 GB  (取决于batch size和序列长度)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
总计: ~7-9 GB
```

**教学重点**：
- LoRA只训练1-2%的参数，但显存占用主要在激活值和梯度
- 优化器状态是可训练参数的2倍（AdamW特性）
- Batch size和序列长度对显存影响最大

### 2. 训练过程监控

实时观察：
- **Loss下降曲线**：从2.5左右降到1.0以下
- **学习率调度**：Warmup阶段上升，然后线性衰减
- **梯度范数**：应该保持稳定，不要爆炸或消失
- **PPL变化**：从10-15降到2-3

### 3. 对比实验

WandB可以同时展示多次实验的对比：
- 不同学习率的效果
- 不同LoRA rank的影响
- 不同batch size的训练速度

## 📊 查看结果

### 在网页端查看

1. 访问 https://wandb.ai
2. 登录后查看你的项目 `sft-training`
3. 可以看到：
   - 实时训练曲线
   - 系统监控（GPU、CPU、内存）
   - 参数分布直方图
   - 日志输出

### 生成报告

WandB可以生成漂亮的报告，非常适合教学展示：
1. 在项目页面点击 "Reports"
2. 创建新报告
3. 拖拽图表和添加说明
4. 分享给学生

## 💡 常见问题

### Q: 如何离线运行？
```bash
export WANDB_MODE=offline
./start_training.sh
```

### Q: 训练数据会上传吗？
不会。WandB只上传指标和配置，不会上传训练数据。

### Q: 如何删除某次实验？
在WandB网页界面，找到对应的run，点击删除即可。

### Q: 显存监控对性能有影响吗？
几乎没有。显存查询只在每10步执行一次，耗时<0.01秒。

## 🎨 可视化示例

训练完成后，在WandB面板可以看到：

```
Loss曲线:          Learning Rate:      显存占用:
2.5 |╲             5e-5 |    ╱╲        10GB |━━━━━━━━━━
2.0 | ╲                  |   ╱  ╲           |
1.5 |  ╲                 |  ╱    ╲          |
1.0 |   ━━━         0.0  |_╱      ╲__       |
    └─────→             └──────────→    0GB └──────────→
   Steps                  Steps             Steps
```

## 📚 教学建议

1. **课前准备**：提前跑一次训练，截图保存关键曲线
2. **课堂演示**：打开WandB实时界面，展示训练过程
3. **重点讲解**：显存分配、LoRA效率、训练稳定性
4. **课后作业**：让学生修改参数，对比WandB曲线

---

**提示**：第一次使用WandB需要注册账号（免费），之后就可以自动同步了。

适合用于教学演示的清晰可视化工具！🎓

