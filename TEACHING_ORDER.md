# 📚 SFT课程讲授顺序指南（手写代码版）

本文档详细说明课堂上手写代码的顺序和步骤，适合边讲边写代码的教学场景。

---

## 🎯 课程总体规划（2小时）

| 时间段 | 内容 | 方式 |
|--------|------|------|
| 0:00-0:30 | 理论基础讲解 | PPT/白板 |
| 0:30-1:30 | 手写核心代码 | 逐行编写 |
| 1:30-1:50 | 运行训练演示 | 展示预训练结果 |
| 1:50-2:00 | 总结与答疑 | 互动讨论 |

---

## 第一阶段：理论讲解（30分钟）

### 1. SFT基础概念（10分钟）

**在白板上画图讲解：**

```
预训练模型 (Base Model)
    ↓
添加指令数据
    ↓
监督微调 (SFT)
    ↓
指令遵循模型 (Instruction Following Model)
```

**核心要点：**
- 什么是SFT：用标注的问答对训练模型
- 为什么需要SFT：预训练模型不会遵循指令
- SFT的应用：ChatGPT、Claude、GPT-4等都需要SFT

### 2. LoRA原理讲解（15分钟）

**在白板上写公式：**

```
全参数微调：W' = W + ΔW  （更新所有参数）
LoRA：W' = W + B × A     （只训练B和A两个小矩阵）

其中：
- W: 原始权重 [d × k]
- B: [d × r]  
- A: [r × k]
- r << d, k  （rank很小）

参数量对比：
- 全参数：d × k
- LoRA：d × r + r × k ≈ (d + k) × r
- 当r=8时，参数量只有1-2%
```

**画图展示：**
```
        Input
          ↓
    ┌─────┴─────┐
    │           │
  原始权重W    LoRA (B×A)
  (冻结)      (可训练)
    │           │
    └─────┬─────┘
          ↓
        Output
```

### 3. 训练流程概览（5分钟）

**展示流程图：**
```
1. 数据加载 → 2. 模型初始化 → 3. 应用LoRA → 4. 训练循环 → 5. 保存模型
```

---

## 第二阶段：手写代码（60分钟）

### 步骤1：创建项目结构（3分钟）

**在终端演示：**

```bash
cd /data/tianjh/work
mkdir -p course_SFT
cd course_SFT
mkdir -p logs checkpoints templates
```

**创建文件列表：**
```bash
touch config.json
touch data_loader.py
touch model_loader.py
touch trainer.py
touch logger.py
touch train.py
touch app.py
```

---

### 步骤2：编写配置文件（5分钟）

**文件：`config.json`**

**边写边讲解每个参数的含义：**

```json
{
  "model": {
    "model_path": "/data/tianjh/work/models/Qwen3/0.6B-Base",
    "max_seq_length": 2048,
    "vocab_size": 151936
  },
  "training": {
    "mode": "lora",
    "learning_rate": 5e-5,
    "batch_size": 4,
    "gradient_accumulation_steps": 4,
    "num_epochs": 3,
    "warmup_steps": 100,
    "save_steps": 500,
    "eval_steps": 100,
    "max_grad_norm": 1.0,
    "weight_decay": 0.01
  },
  "lora": {
    "r": 8,
    "alpha": 32,
    "dropout": 0.1,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
  },
  "data": {
    "train_file": "/data/tianjh/work/dataset/lima/train.jsonl",
    "test_file": "/data/tianjh/work/dataset/lima/test.jsonl",
    "max_length": 2048
  },
  "logging": {
    "log_dir": "./logs",
    "log_level": "INFO",
    "save_detailed_logs": true
  },
  "output": {
    "output_dir": "./checkpoints",
    "save_total_limit": 3
  }
}
```

**讲解要点：**
- `learning_rate: 5e-5` - LoRA可以用较大学习率
- `batch_size: 4` 和 `gradient_accumulation_steps: 4` - 有效batch=16
- `lora.r: 8` - rank选择，控制参数量
- `lora.alpha: 32` - 通常是r的2-4倍
- `target_modules` - 对哪些层应用LoRA

---

### 步骤3：编写数据加载器（15分钟）

**文件：`data_loader.py`**

**按照以下顺序逐段编写并讲解：**

#### 3.1 导入和基础结构（2分钟）

```python
"""
数据加载模块
功能：加载Lima数据集，构建聊天模板，生成训练数据
"""

import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)
```

**讲解：** 说明需要的库和日志记录

#### 3.2 Lima数据集类（8分钟）

```python
class LimaDataset(Dataset):
    """Lima数据集类"""
    
    def __init__(
        self,
        data_file: str,
        tokenizer: AutoTokenizer,
        max_length: int = 2048,
        split: str = "train"
    ):
        """
        初始化数据集
        Args:
            data_file: 数据文件路径
            tokenizer: 分词器
            max_length: 最大序列长度
            split: 数据集类型 (train/test)
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split
        
        # 加载数据
        logger.info(f"加载数据文件: {data_file}")
        self.data = []
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                self.data.append(json.loads(line))
        
        logger.info(f"加载了 {len(self.data)} 条数据")
```

**讲解要点：**
- Lima数据格式：每行一个JSON对象
- `conversations`字段包含对话列表
- 需要构建成聊天格式

#### 3.3 构建聊天模板（5分钟）

```python
    def build_chat_format(self, conversations: List[str]) -> str:
        """
        构建Qwen聊天格式
        Args:
            conversations: 对话列表 [用户消息, 助手回复, ...]
        Returns:
            格式化的聊天文本
        """
        chat_text = ""
        
        # Lima数据通常是单轮对话
        if len(conversations) >= 2:
            # 用户消息
            user_msg = conversations[0]
            chat_text += f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            
            # 助手回复
            assistant_msg = conversations[1]
            chat_text += f"<|im_start|>assistant\n{assistant_msg}<|im_end|>\n"
        
        return chat_text
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """获取一条数据"""
        item = self.data[idx]
        conversations = item['conversations']
        
        # 构建聊天格式
        chat_text = self.build_chat_format(conversations)
        
        # 分词编码
        encoding = self.tokenizer(
            chat_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        
        # labels就是input_ids（自回归语言模型）
        labels = input_ids.clone()
        
        # 将padding位置的label设为-100（不计算loss）
        labels[attention_mask == 0] = -100
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }
```

**讲解要点：**
- Qwen的聊天格式：`<|im_start|>role\ncontent<|im_end|>`
- padding位置设为-100，PyTorch会自动忽略
- 这里简化了label mask，实际可以只训练assistant部分

#### 3.4 创建DataLoader函数（3分钟）

```python
def create_dataloader(
    data_file: str,
    tokenizer: AutoTokenizer,
    batch_size: int = 4,
    max_length: int = 2048,
    split: str = "train",
    num_workers: int = 2
) -> DataLoader:
    """
    创建数据加载器
    """
    dataset = LimaDataset(
        data_file=data_file,
        tokenizer=tokenizer,
        max_length=max_length,
        split=split
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader
```

**讲解要点：**
- 训练集需要shuffle
- `pin_memory=True` 加速GPU传输

---

### 步骤4：编写模型加载器（12分钟）

**文件：`model_loader.py`**

**按照以下顺序编写：**

#### 4.1 导入和LoRA配置（3分钟）

```python
"""
模型加载模块
功能：加载预训练模型，应用LoRA配置
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class ModelManager:
    """模型管理器"""
    
    def __init__(self, config: Dict):
        """
        初始化模型管理器
        Args:
            config: 配置字典
        """
        self.config = config
        self.model = None
        self.tokenizer = None
```

**讲解：** 说明使用PEFT库来实现LoRA

#### 4.2 加载模型和tokenizer（4分钟）

```python
    def load_model_and_tokenizer(self) -> Tuple[nn.Module, AutoTokenizer]:
        """
        加载模型和分词器
        """
        model_path = self.config['model']['model_path']
        logger.info(f"加载模型: {model_path}")
        
        # 加载tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            padding_side='right'  # 训练时使用右padding
        )
        
        # 确保有pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载模型
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,  # 使用bf16节省显存
            device_map='auto'  # 自动分配到GPU
        )
        
        logger.info(f"模型加载完成，参数量: {self.count_parameters(self.model) / 1e6:.2f}M")
        
        return self.model, self.tokenizer
```

**讲解要点：**
- `trust_remote_code=True` - Qwen需要这个参数
- `torch_dtype=torch.bfloat16` - 使用bf16节省显存，保持精度
- `device_map='auto'` - 自动分配到可用GPU
- 确保有pad_token，否则会报错

#### 4.3 应用LoRA（5分钟）

```python
    def apply_lora(self, model: nn.Module) -> nn.Module:
        """
        应用LoRA配置到模型
        """
        if self.config['training']['mode'] != 'lora':
            logger.info("使用全参数微调模式")
            return model
        
        logger.info("应用LoRA配置")
        
        # 创建LoRA配置
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config['lora']['r'],
            lora_alpha=self.config['lora']['alpha'],
            lora_dropout=self.config['lora']['dropout'],
            target_modules=self.config['lora']['target_modules'],
            bias="none",
            inference_mode=False
        )
        
        # 应用LoRA
        model = get_peft_model(model, lora_config)
        
        # 打印可训练参数
        trainable_params, all_params = self.count_trainable_parameters(model)
        logger.info(
            f"LoRA参数: {trainable_params / 1e6:.2f}M / {all_params / 1e6:.2f}M "
            f"({100 * trainable_params / all_params:.2f}%)"
        )
        
        return model
    
    @staticmethod
    def count_parameters(model: nn.Module) -> int:
        """计算模型总参数量"""
        return sum(p.numel() for p in model.parameters())
    
    @staticmethod
    def count_trainable_parameters(model: nn.Module) -> Tuple[int, int]:
        """计算可训练参数量"""
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        return trainable, total
```

**讲解要点：**
- `TaskType.CAUSAL_LM` - 因果语言模型任务
- `r` 和 `lora_alpha` 的含义
- `target_modules` - 选择哪些层应用LoRA
- 展示LoRA只训练1-2%的参数

---

### 步骤5：编写简化的训练器（15分钟）

**文件：`trainer.py`（简化版，只展示核心逻辑）**

#### 5.1 训练器基础结构（3分钟）

```python
"""
训练器模块
功能：实现训练循环、梯度累积、学习率调度
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import logging
import os
import json
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class SFTTrainer:
    """SFT训练器"""
    
    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader],
        config: Dict
    ):
        self.model = model
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.config = config
        
        # 训练配置
        self.num_epochs = config['training']['num_epochs']
        self.gradient_accumulation_steps = config['training']['gradient_accumulation_steps']
        self.max_grad_norm = config['training']['max_grad_norm']
        self.save_steps = config['training']['save_steps']
        self.eval_steps = config['training']['eval_steps']
        self.output_dir = config['output']['output_dir']
        
        # 初始化优化器和调度器
        self._init_optimizer()
        self._init_scheduler()
        
        # 训练状态
        self.global_step = 0
        self.best_eval_loss = float('inf')
```

**讲解：** 说明训练器的职责和初始化

#### 5.2 优化器和调度器初始化（3分钟）

```python
    def _init_optimizer(self):
        """初始化优化器"""
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay'],
            betas=(0.9, 0.999)
        )
        logger.info(f"优化器: AdamW, lr={self.config['training']['learning_rate']}")
    
    def _init_scheduler(self):
        """初始化学习率调度器"""
        num_training_steps = len(self.train_dataloader) * self.num_epochs // self.gradient_accumulation_steps
        warmup_steps = self.config['training']['warmup_steps']
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps
        )
        logger.info(f"调度器: Linear warmup + decay, warmup_steps={warmup_steps}")
```

**讲解要点：**
- AdamW优化器，加入weight_decay防止过拟合
- Linear warmup：前期逐渐增大学习率
- 之后线性衰减到0

#### 5.3 训练一个epoch（6分钟）

```python
    def train_epoch(self, epoch: int):
        """训练一个epoch"""
        self.model.train()
        epoch_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # 将数据移到GPU
            batch = {k: v.to(self.model.device) for k, v in batch.items()}
            
            # 前向传播
            outputs = self.model(**batch)
            loss = outputs.loss
            
            # 梯度累积
            loss = loss / self.gradient_accumulation_steps
            loss.backward()
            
            # 累积梯度后更新
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm
                )
                
                # 更新参数
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                self.global_step += 1
                
                # 更新进度条
                current_lr = self.scheduler.get_last_lr()[0]
                progress_bar.set_postfix({
                    'loss': f'{loss.item() * self.gradient_accumulation_steps:.4f}',
                    'lr': f'{current_lr:.2e}'
                })
            
            epoch_loss += loss.item() * self.gradient_accumulation_steps
            num_batches += 1
            
            # 定期保存
            if self.global_step % self.save_steps == 0:
                self.save_checkpoint(f"checkpoint-{self.global_step}")
        
        avg_loss = epoch_loss / num_batches
        logger.info(f"Epoch {epoch} 平均Loss: {avg_loss:.4f}")
        return avg_loss
```

**讲解要点：**
- 梯度累积：模拟大batch训练，节省显存
- 梯度裁剪：防止梯度爆炸
- 学习率调度：每个优化步骤后更新
- tqdm显示训练进度

#### 5.4 主训练循环（3分钟）

```python
    def train(self):
        """主训练循环"""
        logger.info("🚀 开始训练")
        logger.info(f"总epochs: {self.num_epochs}")
        logger.info(f"每epoch步数: {len(self.train_dataloader)}")
        
        for epoch in range(1, self.num_epochs + 1):
            logger.info(f"\n{'='*50}")
            logger.info(f"Epoch {epoch}/{self.num_epochs}")
            logger.info(f"{'='*50}")
            
            # 训练一个epoch
            train_loss = self.train_epoch(epoch)
            
            # 评估
            if self.eval_dataloader is not None:
                eval_loss = self.evaluate()
                logger.info(f"验证Loss: {eval_loss:.4f}")
                
                # 保存最佳模型
                if eval_loss < self.best_eval_loss:
                    self.best_eval_loss = eval_loss
                    self.save_checkpoint("best_model")
                    logger.info("✅ 保存最佳模型")
        
        # 保存最终模型
        self.save_checkpoint("final_model")
        logger.info("🎉 训练完成！")
    
    def evaluate(self):
        """评估模型"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.eval_dataloader, desc="评估"):
                batch = {k: v.to(self.model.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                total_loss += outputs.loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def save_checkpoint(self, checkpoint_name: str):
        """保存检查点"""
        save_path = os.path.join(self.output_dir, checkpoint_name)
        os.makedirs(save_path, exist_ok=True)
        self.model.save_pretrained(save_path)
        logger.info(f"模型已保存到: {save_path}")
```

**讲解要点：**
- 每个epoch结束后评估
- 保存验证集上最佳的模型
- 最后保存最终模型

---

### 步骤6：编写主训练脚本（10分钟）

**文件：`train.py`**

```python
#!/usr/bin/env python3
"""
SFT训练主脚本
"""

import os
import json
import argparse
import logging
from model_loader import ModelManager
from data_loader import create_dataloader
from trainer import SFTTrainer


def setup_logging():
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('training.log')
        ]
    )


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='SFT训练脚本')
    parser.add_argument('--config', type=str, default='config.json', help='配置文件路径')
    args = parser.parse_args()
    
    # 设置日志
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # 加载配置
    logger.info(f"加载配置文件: {args.config}")
    config = load_config(args.config)
    
    # 创建输出目录
    os.makedirs(config['output']['output_dir'], exist_ok=True)
    os.makedirs(config['logging']['log_dir'], exist_ok=True)
    
    # 加载模型和tokenizer
    logger.info("=" * 50)
    logger.info("步骤1: 加载模型和tokenizer")
    logger.info("=" * 50)
    model_manager = ModelManager(config)
    model, tokenizer = model_manager.load_model_and_tokenizer()
    
    # 应用LoRA（如果配置了）
    logger.info("\n" + "=" * 50)
    logger.info("步骤2: 应用LoRA配置")
    logger.info("=" * 50)
    model = model_manager.apply_lora(model)
    
    # 创建数据加载器
    logger.info("\n" + "=" * 50)
    logger.info("步骤3: 创建数据加载器")
    logger.info("=" * 50)
    train_dataloader = create_dataloader(
        data_file=config['data']['train_file'],
        tokenizer=tokenizer,
        batch_size=config['training']['batch_size'],
        max_length=config['data']['max_length'],
        split='train'
    )
    
    eval_dataloader = None
    if config['data'].get('test_file'):
        eval_dataloader = create_dataloader(
            data_file=config['data']['test_file'],
            tokenizer=tokenizer,
            batch_size=config['training']['batch_size'],
            max_length=config['data']['max_length'],
            split='test'
        )
    
    # 创建训练器
    logger.info("\n" + "=" * 50)
    logger.info("步骤4: 初始化训练器")
    logger.info("=" * 50)
    trainer = SFTTrainer(
        model=model,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        config=config
    )
    
    # 开始训练
    logger.info("\n" + "=" * 50)
    logger.info("步骤5: 开始训练")
    logger.info("=" * 50)
    trainer.train()
    
    logger.info("\n🎉 训练完成！")
    logger.info(f"模型保存在: {config['output']['output_dir']}")


if __name__ == '__main__':
    main()
```

**讲解要点：**
- 整个训练流程的串联
- 5个主要步骤：加载模型、应用LoRA、创建数据、初始化训练器、训练
- 日志记录每一步

---

## 第三阶段：运行和演示（20分钟）

### 1. 测试代码运行（5分钟）

**在终端执行：**

```bash
cd /data/tianjh/work/course_SFT

# 快速测试（只跑几步）
python train.py --config config.json
```

**然后按Ctrl+C停止，说明：**
- 实际训练需要2-3小时
- 我们已经提前训练好了模型
- 现在展示训练好的结果

### 2. 展示预训练的结果（15分钟）

**查看训练日志：**
```bash
tail -100 logs/training_*.log
```

**讲解日志内容：**
- Loss从2.5降到1.0左右
- 学习率的warmup和decay过程
- 训练用时和保存的checkpoint

**展示保存的模型：**
```bash
ls -lh checkpoints/
```

**启动Web界面对比效果：**
```bash
python app.py
```

在浏览器中打开，演示：
1. 加载三个模型：Base、Checkpoint、SFT
2. 输入相同prompt，对比输出
3. 展示token概率分析

**测试案例：**
```
Prompt 1: "请介绍一下机器学习"
Prompt 2: "用Python写一个快速排序"
Prompt 3: "如何学好深度学习？"
```

**对比分析：**
- Base模型：能生成文本，但不太遵循指令
- Checkpoint：更好的指令跟随能力
- SFT模型：最佳效果

---

## 第四阶段：总结与答疑（10分钟）

### 1. 核心知识点回顾（5分钟）

**在白板上总结：**

```
1. SFT训练流程
   数据加载 → 模型初始化 → LoRA应用 → 训练循环 → 保存模型

2. LoRA关键参数
   - r: rank大小（8是常用值）
   - alpha: 缩放因子（通常是r的2-4倍）
   - target_modules: 应用LoRA的层

3. 训练技巧
   - 梯度累积：模拟大batch
   - 梯度裁剪：防止梯度爆炸
   - 学习率warmup：稳定训练开始
   - 定期保存：防止意外中断

4. 效果评估
   - Loss下降趋势
   - 实际生成质量对比
   - 指令遵循能力
```

### 2. 学生实践建议（3分钟）

**课后任务：**
1. 修改配置文件参数，观察对训练的影响
2. 在自己的数据集上尝试训练
3. 调整LoRA的rank，对比效果

**提供参考实验：**
- 学习率实验：1e-5, 5e-5, 1e-4
- Rank实验：4, 8, 16
- Epoch实验：1, 3, 5

### 3. 答疑时间（2分钟）

常见问题准备：
- 如何处理显存不足？→ 减小batch_size或使用4bit量化
- 训练不收敛怎么办？→ 降低学习率，检查数据质量
- 如何评估模型好坏？→ 除了loss，更要看实际生成质量
- LoRA和全参数哪个好？→ LoRA效率高，全参数效果略好

---

## 📝 讲课要点总结

### 必须强调的概念
1. **LoRA的本质**：通过低秩分解减少参数量
2. **梯度累积的作用**：模拟大batch，节省显存
3. **学习率调度的重要性**：warmup防止训练初期不稳定
4. **label mask的必要性**：只计算需要学习部分的loss

### 容易混淆的点
1. **batch_size vs 有效batch_size**：后者是前者×梯度累积步数
2. **LoRA rank的选择**：不是越大越好，要平衡效果和效率
3. **padding token的处理**：必须mask掉，否则影响训练
4. **save_steps vs eval_steps**：前者是保存频率，后者是评估频率

### 演示技巧
1. **边写边讲**：不要只是复制粘贴，要逐行解释
2. **及时测试**：每个模块写完后快速测试
3. **使用类比**：用日常概念解释技术术语
4. **展示结果**：最后的Web界面演示很重要

### 时间控制
- 如果时间紧张，可以简化logger.py和app.py的编写
- 重点是data_loader、model_loader、trainer三个核心模块
- Web演示必须保留，效果最直观

---

## 🎯 教学成功的标志

学生能够：
1. ✅ 理解SFT和LoRA的基本原理
2. ✅ 独立编写简单的训练脚本
3. ✅ 知道如何调整训练参数
4. ✅ 能够在自己的数据上尝试训练
5. ✅ 理解训练过程中的关键指标含义

---

## 📚 补充材料建议

课后提供给学生：
1. 完整的代码仓库
2. 训练好的checkpoint
3. 更多测试prompt列表
4. 参数调优的参考表格
5. 相关论文链接（LoRA、LIMA等）

祝教学顺利！🎉

