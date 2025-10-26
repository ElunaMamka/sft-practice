"""
模型加载模块（简化版）
功能：加载模型和应用LoRA
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType


def load_model_and_tokenizer(model_path: str):
    """
    加载模型和分词器
    Args:
        model_path: 模型路径
    Returns:
        model, tokenizer
    """
    print(f"🤖 加载模型: {model_path}")
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side='right'
    )
    
    # 确保有pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map='cuda:0'  # 只使用第一张卡
    )
    
    print(f"✅ 模型加载完成")
    print(f"   总参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    
    return model, tokenizer


def apply_lora(model: nn.Module, lora_config: dict) -> nn.Module:
    """
    应用LoRA到模型
    Args:
        model: 基础模型
        lora_config: LoRA配置
    Returns:
        应用LoRA后的模型
    """
    print("⚙️  应用LoRA配置...")
    
    # 创建LoRA配置
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_config['r'],
        lora_alpha=lora_config['alpha'],
        lora_dropout=lora_config['dropout'],
        target_modules=lora_config['target_modules'],
        bias="none"
    )
    
    # 应用LoRA
    model = get_peft_model(model, config)
    
    # 统计参数
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    
    print(f"✅ LoRA配置完成")
    print(f"   LoRA rank: {lora_config['r']}")
    print(f"   可训练参数: {trainable / 1e6:.1f}M ({100 * trainable / total:.2f}%)")
    
    return model
