# 🚀 SFT 训练教学代码（极简版）

这是一个**极简化**的监督微调(SFT)教学项目，专注于LoRA训练的核心逻辑。

> 📖 **快速导航**: 
> - 🚀 [快速开始指南](./QUICKSTART.md) - 5分钟上手
> - 📚 [项目文件索引](./PROJECT_INDEX.md) - 查找所有文档和代码
> - ✅ [项目完成报告](./PROJECT_COMPLETION_REPORT.md) - 了解项目详情

## ✨ 项目特色

- **🎯 极简设计**: 核心代码只有 **~400 行**
- **📝 易于理解**: 只保留最核心的训练逻辑
- **🔧 手动实现**: 不依赖复杂框架，逐步展示训练流程
- **👨‍🏫 适合教学**: 代码量适中，可以边讲边手写
- **📊 WandB集成**: 实时监控训练指标和显存使用（教学演示利器）
- **💾 显存分析**: 详细展示模型、LoRA、优化器、激活值的显存占用

## 📁 项目结构（极简版）

```
course_SFT/
├── config.json              # 配置文件 (28行)
├── data_loader.py          # 数据加载 (89行)
├── model_loader.py         # 模型加载 (80行)
├── trainer.py              # 训练器 (116行)
├── train.py                # 主脚本 (92行)
├── train_ddp.py            # 分布式训练脚本 (175行) ⭐进阶
├── start_training.sh       # 单GPU启动脚本
├── start_training_ddp.sh   # 多GPU启动脚本 ⭐进阶
├── app.py                  # Web演示界面（可选）
├── TEACHING_ORDER.md       # 讲课顺序指南
├── PRE_TRAINING_GUIDE.md   # 课前准备指南
├── WANDB_GUIDE.md          # WandB使用指南
└── DDP_GUIDE.md            # 分布式训练指南 ⭐进阶
```

## 🛠️ 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
# 或手动安装核心依赖
pip install torch transformers peft tqdm wandb
```

### 2. 配置WandB（首次使用）

```bash
wandb login
# 访问显示的链接，复制API key
```

### 3. 启动训练

**单GPU训练（基础）：**
```bash
./start_training.sh
# 或
python train.py --config config.json
```

**多GPU分布式训练（进阶）⭐：**
```bash
# 使用2个GPU（默认）
./start_training_ddp.sh

# 使用4个GPU
./start_training_ddp.sh 4

# 或直接使用torchrun
torchrun --nproc_per_node=4 train_ddp.py --config config.json
```

### 4. 实时监控

训练开始后，WandB会自动上传数据到：
- 项目地址：https://wandb.ai/你的用户名/sft-training
- 实时查看loss、显存、学习率等指标

### 5. 查看效果（可选）

```bash
python app.py  # 启动Web演示界面
```

## 📚 核心代码说明

### data_loader.py (88行)
- `LimaDataset`: 数据集类
- `create_dataloader`: 创建数据加载器

### model_loader.py (79行)
- 加载tokenizer和模型
- 应用LoRA配置

### trainer.py (130行)
- `Trainer`: 训练器类
- 实现训练循环、梯度累积、参数更新

### train.py (90行)
- 主训练流程
- 串联所有模块

## ⚙️ 配置说明

**config.json** 包含所有训练参数：

```json
{
  "model": {
    "model_path": "/data/tianjh/work/models/Qwen3/0.6B-Base"
  },
  "training": {
    "learning_rate": 5e-5,
    "batch_size": 4,
    "gradient_accumulation_steps": 4,
    "num_epochs": 3
  },
  "lora": {
    "r": 8,
    "alpha": 32
  }
}
```

## 🎓 教学使用

### 基础课程（2小时）

**方式1：边讲边写代码**
参考 `TEACHING_ORDER.md`，按顺序编写：
1. config.json (5分钟)
2. data_loader.py (15分钟)
3. model_loader.py (12分钟)
4. trainer.py (20分钟)
5. train.py (10分钟)

**总编码时间：约 60 分钟**

**方式2：讲解现有代码**
直接讲解已有代码的逻辑，适合时间紧张的情况。

### 进阶课程（+30分钟）⭐

**分布式训练模块**
参考 `DDP_GUIDE.md`，讲解内容：
1. DDP原理（10分钟）
   - 数据并行 vs 模型并行
   - 梯度同步机制
   - DistributedSampler的作用
2. 代码实现（15分钟）
   - 环境初始化：`dist.init_process_group()`
   - 模型包装：`DDP(model)`
   - 数据分片：`DistributedSampler`
3. 实际演示（5分钟）
   - 启动2GPU训练
   - 观察加速比
   - WandB对比单/多GPU效果

## 📊 训练信息

### 单GPU训练（基础）
- **模型**: Qwen3-0.6B-Base (596M参数)
- **数据**: Lima数据集 (1030条样本)
- **可训练参数**: 5M (0.84%, LoRA)
- **训练时间**: 约10-15分钟 (单张RTX 4090)
- **显存占用**: 约7-9GB
  - 冻结参数: ~1.2GB
  - LoRA参数: ~0.02GB
  - 优化器状态: ~0.04GB
  - 激活值+梯度: ~6-8GB

### 多GPU分布式训练（进阶）⭐
- **训练模式**: DistributedDataParallel (DDP)
- **训练时间**: 约5-8分钟 (2张RTX 4090)
- **每GPU显存**: 约7-9GB（与单GPU相同）
- **总吞吐量**: 2倍加速（线性扩展）
- **特点**:
  - ✅ 每个GPU独立计算梯度
  - ✅ 梯度自动同步和平均
  - ✅ 线性加速比（理想情况下）
  - ✅ 适合多GPU服务器

## 📊 WandB监控功能

### 实时监控指标：
- **训练指标**: Loss、PPL、Learning Rate、Grad Norm
- **显存分析**: 模型参数、LoRA参数、优化器状态、激活值分布
- **系统监控**: GPU利用率、显存占用
- **参数分布**: 梯度和参数的直方图

### 教学演示亮点：
可以在WandB面板实时看到：
1. LoRA只训练1%的参数，但效果显著
2. 显存主要占用在激活值和梯度
3. 学习率warmup和衰减过程
4. 训练稳定性监控（梯度范数）

详见：[WANDB_GUIDE.md](WANDB_GUIDE.md)

## 🔧 简化说明

相比完整版本，此版本：

✅ **删除了**：
- 复杂的日志系统（logger.py 509行）
- 测试模块（test_modules.py 326行）
- 全参数微调配置（config_full.json）
- 分布式训练支持
- 评估和验证逻辑
- 详细的指标统计

✅ **保留了**：
- LoRA训练核心逻辑
- 梯度累积和裁剪
- 学习率warmup和调度
- 模型保存

## 💡 核心概念

### 1. LoRA原理
```
W' = W + B × A
- W: 原始权重（冻结）
- B, A: 可训练的低秩矩阵
- 只需训练1%的参数
```

### 2. 梯度累积
```python
# 模拟大batch训练
for batch in dataloader:
    loss = loss / accumulation_steps
    loss.backward()
    
    if step % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### 3. 学习率Warmup
```
lr从0逐渐增加到目标lr（前100步）
然后线性衰减到0
防止训练初期不稳定
```

## 📝 课后扩展

学生可以尝试：
1. 修改学习率，观察训练效果
2. 调整LoRA的rank值
3. 增加训练数据
4. 添加评估功能
5. 实现早停机制

## 🔗 相关资源

- [LoRA论文](https://arxiv.org/abs/2106.09685)
- [Qwen3模型](https://huggingface.co/Qwen)
- [Lima数据集](https://huggingface.co/datasets/GAIR/lima)

---

## 📈 使用技巧

### 禁用WandB
如果不需要WandB监控，在`train.py`中修改：
```python
trainer = Trainer(model, train_dataloader, config, use_wandb=False)
```

### 调整显存使用
如果显存不足，修改`config.json`：
```json
{
  "training": {
    "batch_size": 1,          // 减小batch size
    "gradient_accumulation_steps": 16  // 增加累积步数
  },
  "data": {
    "max_length": 512          // 减小序列长度
  }
}
```

### 实验对比
WandB可以自动对比不同实验：
- 修改学习率后重新训练
- WandB会在同一个图表展示多条曲线
- 方便学生理解超参数的影响

---

**代码行数统计**：
- 核心训练代码：~400行（含WandB监控）
- 分布式训练代码：~175行（进阶）⭐
- 配置文件：28行
- Web界面（可选）：256行
- **总计**：~900行

**文档**：
- `TEACHING_ORDER.md` - 讲课顺序指南（基础课程）
- `PRE_TRAINING_GUIDE.md` - 课前准备指南
- `WANDB_GUIDE.md` - WandB使用指南
- `DDP_GUIDE.md` - 分布式训练指南（进阶课程）⭐
- `run_background.sh` - 后台运行辅助脚本

**适合教学场景**：
- 基础课程：2小时（单GPU训练）
- 完整课程：2.5小时（含分布式训练）🎉

## 🚀 快速对比

| 特性 | 单GPU训练 | 多GPU分布式训练 |
|------|----------|----------------|
| 启动命令 | `./start_training.sh` | `./start_training_ddp.sh 2` |
| 训练脚本 | `train.py` | `train_ddp.py` ⭐ |
| GPU数量 | 1 | 2-4（可配置） |
| 训练时间 | ~15分钟 | ~8分钟（2GPU） |
| 每GPU显存 | ~7-9GB | ~7-9GB |
| 总吞吐量 | 1x | 2x（2GPU） |
| 难度 | ⭐⭐ | ⭐⭐⭐⭐ |
| 教学用途 | 基础必学 | 进阶可选 |

## 🎯 推荐学习路径

1. **第一步**：单GPU训练（必学）
   - 理解LoRA原理
   - 掌握训练流程
   - 学会使用WandB监控

2. **第二步**：分布式训练（进阶）
   - 理解DDP原理
   - 学习梯度同步
   - 掌握多GPU加速技巧

3. **第三步**：实践应用
   - 在自己的数据集上训练
   - 调优超参数
   - 对比不同配置的效果
