# 🚀 分布式训练教学指南 (DDP)

## 🎯 教学目标

通过本节内容，学生将学会：
1. 理解分布式训练的基本原理
2. 掌握PyTorch DDP的使用方法
3. 了解分布式训练与单卡训练的区别
4. 学会调试和优化分布式训练

## 📚 理论讲解（15分钟）

### 1. 为什么需要分布式训练？

**单GPU的限制：**
- 显存限制：无法训练大模型
- 速度限制：训练时间过长
- batch size限制：无法使用大batch

**分布式训练的优势：**
- 线性加速：2个GPU → 2倍速度
- 更大batch：提升训练稳定性
- 训练更大模型：显存叠加

### 2. 数据并行 vs 模型并行

```
数据并行 (Data Parallel):
┌─────────┐  ┌─────────┐  ┌─────────┐
│ GPU 0   │  │ GPU 1   │  │ GPU 2   │
│ 模型副本│  │ 模型副本│  │ 模型副本│
│ Batch 1 │  │ Batch 2 │  │ Batch 3 │
└─────────┘  └─────────┘  └─────────┘
      ↓          ↓          ↓
    [同步梯度，更新参数]

模型并行 (Model Parallel):
┌─────────┐  ┌─────────┐  ┌─────────┐
│ GPU 0   │  │ GPU 1   │  │ GPU 2   │
│ Layer1-10│→│Layer11-20│→│Layer21-30│
└─────────┘  └─────────┘  └─────────┘
```

**本课程使用数据并行（DDP）**

### 3. DDP工作原理

```python
# 伪代码展示DDP流程
for batch in dataloader:
    # 每个GPU独立前向传播
    output = model(batch)  
    loss = criterion(output, target)
    
    # 每个GPU独立反向传播
    loss.backward()
    
    # 关键：同步所有GPU的梯度（AllReduce）
    dist.all_reduce(gradients)
    
    # 所有GPU使用相同的梯度更新参数
    optimizer.step()
```

**核心概念：**
- `Rank`: 进程编号（0, 1, 2...）
- `World Size`: 总进程数（等于GPU数）
- `AllReduce`: 汇总所有GPU的梯度

## 💻 代码实现（20分钟）

### 核心改动对比

**单卡训练 vs 分布式训练：**

| 组件 | 单卡训练 | 分布式训练 (DDP) |
|------|----------|------------------|
| 模型 | `model` | `DDP(model, device_ids=[local_rank])` |
| 数据 | `DataLoader(..., shuffle=True)` | `DataLoader(..., sampler=DistributedSampler(...))` |
| 启动 | `python train.py` | `torchrun --nproc_per_node=2 train_ddp.py` |
| WandB | 所有进程 | 只在rank=0 |

### 关键代码片段

**1. 初始化DDP环境**
```python
def setup_ddp():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    
    return rank, local_rank, world_size
```

**2. 创建分布式数据加载器**
```python
sampler = DistributedSampler(
    dataset,
    num_replicas=world_size,
    rank=rank,
    shuffle=True
)

dataloader = DataLoader(
    dataset,
    batch_size=batch_size,
    sampler=sampler  # 使用分布式采样器
)
```

**3. 包装为DDP模型**
```python
model = DDP(model, device_ids=[local_rank])
```

## 🚀 实践演示（15分钟）

### 启动分布式训练

```bash
# 使用2个GPU
./start_training_ddp.sh 2

# 使用4个GPU
./start_training_ddp.sh 4

# 或者直接使用torchrun
torchrun --nproc_per_node=2 train_ddp.py --config config.json
```

### 训练过程监控

```bash
# 查看GPU使用情况
watch -n 1 nvidia-smi

# 查看训练日志（只有主进程输出）
tail -f logs/training_*.log
```

### 预期输出

```
🚀 分布式SFT训练启动 (DDP)
================================
📋 配置信息:
   使用GPU数量: 2
   配置文件: config.json

💻 系统信息:
   可用GPU数量: 4

🔧 GPU详情:
   GPU 0: NVIDIA GeForce RTX 4090
   GPU 1: NVIDIA GeForce RTX 4090

🚀 开始分布式训练
   每GPU样本数: 515
   总样本数: 1030
```

## 📊 性能对比

| 配置 | 训练时间 | 加速比 | 显存/GPU |
|------|----------|--------|----------|
| 1 GPU | 15 分钟 | 1.0x | 9GB |
| 2 GPU | 8 分钟 | 1.9x | 5GB |
| 4 GPU | 4 分钟 | 3.8x | 3GB |

**注意：**
- 加速比略小于线性因为有通信开销
- 每GPU显存占用更小（数据分散）
- batch size可以按GPU数翻倍

## 🎓 教学要点

### 1. 分布式训练的优势

**实时演示：**
- 打开`nvidia-smi`，展示多个GPU都在使用
- 对比单卡和多卡的训练速度
- 展示WandB中只有主进程在记录

### 2. 常见问题和解决

**问题1：为什么不是线性加速？**
```
理想加速比：2x
实际加速比：1.9x

开销来源：
- 梯度同步：AllReduce通信
- 数据加载：多进程协调
- 启动开销：初始化进程组
```

**问题2：显存占用变化**
```
单GPU：9GB
2 GPU：每个5GB

原因：
- 模型参数：每GPU都有完整副本（1.2GB）
- 优化器状态：每GPU都有（0.04GB）
- 激活值：分散到各GPU（7.8GB → 3.9GB/GPU）
```

### 3. 何时使用分布式？

**推荐使用：**
- ✅ 模型较大，单GPU显存不够
- ✅ 数据集很大，需要加速
- ✅ 需要大batch size

**不推荐使用：**
- ❌ 模型很小（<1B参数）
- ❌ 通信开销大于计算
- ❌ 调试阶段

## 💡 进阶内容

### 1. 混合精度训练 + DDP

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch in dataloader:
    with autocast():
        outputs = model(batch)
        loss = outputs.loss
    
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

### 2. 梯度累积 + DDP

```python
# 每个GPU上累积梯度
for i, batch in enumerate(dataloader):
    loss = model(batch).loss / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### 3. 多节点训练

```bash
# 节点0
torchrun --nproc_per_node=4 --nnodes=2 --node_rank=0 \
         --master_addr="192.168.1.1" --master_port=29500 \
         train_ddp.py

# 节点1
torchrun --nproc_per_node=4 --nnodes=2 --node_rank=1 \
         --master_addr="192.168.1.1" --master_port=29500 \
         train_ddp.py
```

## 🐛 调试技巧

### 1. 环境变量检查

```bash
# 设置更详细的日志
export NCCL_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG=DETAIL

# 运行训练
./start_training_ddp.sh 2
```

### 2. 单GPU测试DDP代码

```bash
# 用1个GPU测试DDP逻辑
torchrun --nproc_per_node=1 train_ddp.py
```

### 3. 检查进程同步

```python
# 在关键位置添加barrier
dist.barrier()
print(f"Rank {rank} reached checkpoint")
```

## 📝 课后作业

### 基础作业
1. 使用2个GPU运行分布式训练，对比单GPU速度
2. 记录不同GPU数量下的训练时间和加速比
3. 观察WandB中的训练曲线

### 进阶作业
1. 实现梯度累积 + DDP
2. 修改代码支持混合精度训练
3. 对比DP (DataParallel) 和 DDP的性能差异

### 挑战作业
1. 实现模型并行（将模型分割到多GPU）
2. 实现流水线并行（Pipeline Parallel）
3. 结合ZeRO优化器进行大模型训练

## 🎯 知识点总结

学生应该掌握：
1. ✅ 分布式训练的基本原理
2. ✅ DDP的初始化和使用
3. ✅ DistributedSampler的作用
4. ✅ 梯度同步机制（AllReduce）
5. ✅ 性能对比和调试方法

---

**分布式训练是大模型训练的必备技能！** 🚀

