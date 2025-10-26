# 📚 项目文件索引

快速查找所有文档和代码文件的完整索引。

## 🚀 快速开始文档

| 文档 | 用途 | 适合人群 | 预计时间 |
|------|------|----------|----------|
| **[QUICKSTART.md](./QUICKSTART.md)** | 5分钟快速上手指南 | 想立即开始训练的用户 | 5分钟 |
| **[README.md](./README.md)** | 项目主文档 | 所有用户 | 10分钟 |
| **[PRE_TRAINING_GUIDE.md](./PRE_TRAINING_GUIDE.md)** | 课前准备清单 | 讲师 | 30分钟 |

## 👨‍🏫 教学文档

| 文档 | 用途 | 适合人群 | 预计时间 |
|------|------|----------|----------|
| **[TEACHING_ORDER.md](./TEACHING_ORDER.md)** | 讲课顺序和代码手写指南 | 讲师（基础课程） | 2小时 |
| **[DDP_GUIDE.md](./DDP_GUIDE.md)** | 分布式训练教学指南 | 讲师（进阶课程） | 30分钟 |
| **[WANDB_GUIDE.md](./WANDB_GUIDE.md)** | WandB监控使用指南 | 讲师和学生 | 15分钟 |

## 💻 核心代码文件

### 基础训练模块（必学）

| 文件 | 行数 | 功能 | 难度 |
|------|------|------|------|
| **[config.json](./config.json)** | 27 | 训练配置 | ⭐ |
| **[data_loader.py](./data_loader.py)** | 88 | 数据加载和预处理 | ⭐⭐ |
| **[model_loader.py](./model_loader.py)** | 79 | 模型加载和LoRA配置 | ⭐⭐⭐ |
| **[trainer.py](./trainer.py)** | 115 | 训练循环和优化器 | ⭐⭐⭐⭐ |
| **[train.py](./train.py)** | 91 | 主训练脚本 | ⭐⭐ |

**总计：约400行核心代码**

### 进阶训练模块（可选）

| 文件 | 行数 | 功能 | 难度 |
|------|------|------|------|
| **[train_ddp.py](./train_ddp.py)** | 174 | 分布式训练脚本 | ⭐⭐⭐⭐⭐ |

### 演示界面（可选）

| 文件 | 行数 | 功能 | 难度 |
|------|------|------|------|
| **[app.py](./app.py)** | 256 | Gradio Web界面 | ⭐⭐⭐ |

## 🔧 启动脚本

| 脚本 | 用途 | 使用场景 |
|------|------|----------|
| **[start_training.sh](./start_training.sh)** | 单GPU训练启动 | 基础教学、日常训练 |
| **[start_training_ddp.sh](./start_training_ddp.sh)** | 多GPU分布式训练启动 | 进阶教学、大规模训练 |
| **[run_background.sh](./run_background.sh)** | 后台运行辅助脚本 | 长时间训练 |

## 📦 配置和依赖

| 文件 | 用途 |
|------|------|
| **[requirements.txt](./requirements.txt)** | Python依赖包列表 |
| **[config.json](./config.json)** | 训练超参数配置 |

## 📊 其他文件

| 文件 | 用途 |
|------|------|
| **[test_prompts.txt](./test_prompts.txt)** | 测试提示词 |
| **[TEACHING_GUIDE.md](./TEACHING_GUIDE.md)** | 原始教学指南（已被TEACHING_ORDER.md取代） |

## 🎯 使用路径推荐

### 路径1：快速体验用户
```
1. QUICKSTART.md (5分钟)
2. 运行 ./start_training.sh
3. 访问 WandB 查看训练
```

### 路径2：教学讲师（基础课程）
```
1. PRE_TRAINING_GUIDE.md (30分钟课前准备)
2. TEACHING_ORDER.md (2小时讲课)
3. WANDB_GUIDE.md (穿插在讲课中)
```

### 路径3：教学讲师（完整课程）
```
1. PRE_TRAINING_GUIDE.md (30分钟课前准备)
2. TEACHING_ORDER.md (2小时基础课程)
3. DDP_GUIDE.md (30分钟进阶课程)
4. WANDB_GUIDE.md (穿插在讲课中)
```

### 路径4：自学学生
```
1. README.md (了解项目)
2. TEACHING_ORDER.md (跟着手写代码)
3. 运行 ./start_training.sh (实践)
4. WANDB_GUIDE.md (学习监控)
5. DDP_GUIDE.md (进阶学习)
```

### 路径5：研究人员
```
1. README.md (快速了解)
2. 直接阅读代码文件
3. 修改 config.json 适配自己的数据
4. 运行训练并分析结果
```

## 📈 代码复杂度梯度

```
简单 → 复杂

config.json (⭐)
    ↓
data_loader.py (⭐⭐)
    ↓
train.py (⭐⭐)
    ↓
model_loader.py (⭐⭐⭐)
    ↓
app.py (⭐⭐⭐)
    ↓
trainer.py (⭐⭐⭐⭐)
    ↓
train_ddp.py (⭐⭐⭐⭐⭐)
```

## 🔍 按功能查找代码

### 数据处理相关
- **数据加载**: `data_loader.py` → `LimaDataset`类
- **数据预处理**: `data_loader.py` → `_load_and_preprocess_data`方法
- **Tokenization**: `data_loader.py` → 使用`AutoTokenizer`

### 模型相关
- **模型加载**: `model_loader.py` → `load_model_and_tokenizer`函数
- **LoRA配置**: `model_loader.py` → `LoraConfig`和`get_peft_model`
- **量化设置**: `model_loader.py` → `torch_dtype=torch.bfloat16`

### 训练相关
- **训练循环**: `trainer.py` → `train_epoch`方法
- **优化器**: `trainer.py` → `AdamW`
- **学习率调度**: `trainer.py` → `get_linear_schedule_with_warmup`
- **梯度累积**: `trainer.py` → `gradient_accumulation_steps`
- **梯度裁剪**: `trainer.py` → `clip_grad_norm_`

### 监控相关
- **WandB集成**: `trainer.py` → `wandb.init`和`wandb.log`
- **显存分析**: `trainer.py` → `get_memory_stats`方法
- **进度条**: `trainer.py` → `tqdm`

### 分布式训练相关
- **环境初始化**: `train_ddp.py` → `dist.init_process_group`
- **模型包装**: `train_ddp.py` → `DistributedDataParallel`
- **数据分片**: `train_ddp.py` → `DistributedSampler`
- **梯度同步**: `train_ddp.py` → 自动完成

### 演示界面相关
- **Web界面**: `app.py` → Gradio应用
- **模型推理**: `app.py` → `generate`函数

## 💡 常见问题快速索引

| 问题 | 查看文档 | 查看代码 |
|------|----------|----------|
| 如何开始训练？ | QUICKSTART.md | start_training.sh |
| 如何修改超参数？ | README.md 第261行 | config.json |
| 显存不足怎么办？ | README.md 第262-274行 | config.json |
| 如何使用多GPU？ | DDP_GUIDE.md | train_ddp.py |
| 如何监控训练？ | WANDB_GUIDE.md | trainer.py |
| 如何手写代码？ | TEACHING_ORDER.md | - |
| 课前需要准备什么？ | PRE_TRAINING_GUIDE.md | - |

## 📞 文档更新记录

| 版本 | 日期 | 主要变更 |
|------|------|----------|
| v1.0 | 2025-10-26 | 初始版本 |
| v2.0 | 2025-10-26 | 添加WandB集成 |
| v3.0 | 2025-10-26 | 添加分布式训练模块 |

---

**提示**: 如果这是你第一次使用本项目，建议从 [QUICKSTART.md](./QUICKSTART.md) 开始！

