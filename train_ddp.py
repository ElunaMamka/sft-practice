"""
分布式SFT训练脚本（DDP版本）- 进阶教学
使用 PyTorch DistributedDataParallel 进行多GPU训练
"""

import json
import argparse
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

from data_loader import LimaDataset
from torch.utils.data import DataLoader
from trainer import Trainer


def setup_ddp():
    """初始化分布式环境"""
    # 从环境变量获取rank和world_size
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    
    # 初始化进程组
    dist.init_process_group(backend="nccl")
    
    # 设置当前进程使用的GPU
    torch.cuda.set_device(local_rank)
    
    return rank, local_rank, world_size


def cleanup_ddp():
    """清理分布式环境"""
    dist.destroy_process_group()


def create_ddp_dataloader(data_file, tokenizer, batch_size, max_length, rank, world_size):
    """创建支持DDP的数据加载器"""
    dataset = LimaDataset(data_file, tokenizer, max_length)
    
    # 创建分布式采样器
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,  # 使用分布式采样器
        num_workers=0,
        pin_memory=True
    )
    
    return dataloader


def main():
    parser = argparse.ArgumentParser(description='分布式SFT训练脚本')
    parser.add_argument('--config', type=str, default='config.json', help='配置文件')
    args = parser.parse_args()
    
    # 初始化DDP
    rank, local_rank, world_size = setup_ddp()
    
    # 只在主进程打印
    is_main = (rank == 0)
    
    if is_main:
        print("🚀 分布式训练 (DDP)")
        print(f"   使用 {world_size} 个GPU")
        print("="*60)
    
    # 加载配置
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    if is_main:
        print(f"\n📋 配置信息:")
        print(f"   模型: {config['model']['model_path']}")
        print(f"   每GPU batch size: {config['training']['batch_size']}")
        print(f"   总batch size: {config['training']['batch_size'] * world_size}")
        print(f"   LoRA rank: {config['lora']['r']}")
    
    # 1. 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config['model']['model_path'],
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 2. 加载模型到当前GPU
    if is_main:
        print(f"\n🤖 在GPU {local_rank}上加载模型...")
    
    model = AutoModelForCausalLM.from_pretrained(
        config['model']['model_path'],
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map={'': local_rank},  # 只使用当前GPU
        use_cache=False
    )
    
    # 3. 应用LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config['lora']['r'],
        lora_alpha=config['lora']['alpha'],
        lora_dropout=config['lora']['dropout'],
        target_modules=config['lora']['target_modules'],
        bias="none"
    )
    model = get_peft_model(model, lora_config)
    
    # 4. 包装为DDP模型
    model = DDP(model, device_ids=[local_rank])
    
    if is_main:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"✅ DDP模型创建完成")
        print(f"   总参数: {total_params / 1e6:.1f}M")
        print(f"   可训练参数: {trainable_params / 1e6:.1f}M ({100 * trainable_params / total_params:.2f}%)")
    
    # 5. 创建DDP数据加载器
    train_dataloader = create_ddp_dataloader(
        config['data']['train_file'],
        tokenizer,
        batch_size=config['training']['batch_size'],
        max_length=config['data']['max_length'],
        rank=rank,
        world_size=world_size
    )
    
    if is_main:
        print(f"\n📚 数据加载完成")
        print(f"   每GPU样本数: {len(train_dataloader.dataset) // world_size}")
        print(f"   总样本数: {len(train_dataloader.dataset)}")
    
    # 6. 创建训练器（只在主进程使用wandb）
    trainer = Trainer(
        model, 
        train_dataloader, 
        config, 
        use_wandb=(is_main and config.get('use_wandb', True))
    )
    
    # 7. 开始训练
    if is_main:
        print("\n" + "="*60)
        print("🚀 开始分布式训练")
        print("="*60)
    
    trainer.train()
    
    # 8. 清理
    cleanup_ddp()
    
    if is_main:
        print(f"\n✅ 分布式训练完成！")
        print(f"   模型保存在: {config['output']['output_dir']}")


if __name__ == '__main__':
    main()

