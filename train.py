"""
SFT训练主脚本（简化版）
"""

import json
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
import torch

from data_loader import create_dataloader
from trainer import Trainer


def main():
    # 解析参数
    parser = argparse.ArgumentParser(description='SFT训练脚本')
    parser.add_argument('--config', type=str, default='config.json', help='配置文件')
    args = parser.parse_args()
    
    # 加载配置
    print("🔧 加载配置文件...")
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    print(f"\n📋 配置信息:")
    print(f"   模型: {config['model']['model_path']}")
    print(f"   数据: {config['data']['train_file']}")
    print(f"   学习率: {config['training']['learning_rate']}")
    print(f"   Batch size: {config['training']['batch_size']}")
    print(f"   LoRA rank: {config['lora']['r']}")
    
    # 1. 加载tokenizer
    print("\n🔤 加载tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        config['model']['model_path'],
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 2. 加载模型
    print("\n🤖 加载模型...")
    model = AutoModelForCausalLM.from_pretrained(
        config['model']['model_path'],
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map='cuda:0',
        use_cache=False  # 训练时不需要cache，节省显存
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ 模型加载完成，参数量: {total_params / 1e6:.1f}M")
    
    # 3. 应用LoRA
    print("\n⚙️  配置LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config['lora']['r'],
        lora_alpha=config['lora']['alpha'],
        lora_dropout=config['lora']['dropout'],
        target_modules=config['lora']['target_modules'],
        bias="none"
    )
    model = get_peft_model(model, lora_config)
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ LoRA配置完成")
    print(f"   可训练参数: {trainable_params / 1e6:.1f}M ({100 * trainable_params / total_params:.2f}%)")
    
    # 4. 加载数据
    print("\n📚 加载数据...")
    train_dataloader = create_dataloader(
        config['data']['train_file'],
        tokenizer,
        batch_size=config['training']['batch_size'],
        max_length=config['data']['max_length']
    )
    
    # 5. 创建训练器
    print("\n🏃 初始化训练器...")
    trainer = Trainer(model, train_dataloader, config)
    
    # 6. 开始训练
    trainer.train()
    
    print(f"\n✅ 训练完成！模型保存在: {config['output']['output_dir']}")


if __name__ == '__main__':
    main()
