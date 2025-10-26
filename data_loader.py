"""
数据加载模块（简化版）
功能：加载Lima数据集，构建训练数据
"""

import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from typing import List, Dict


class LimaDataset(Dataset):
    """Lima数据集类"""
    
    def __init__(self, data_file: str, tokenizer: AutoTokenizer, max_length: int = 2048):
        """
        初始化数据集
        Args:
            data_file: 数据文件路径
            tokenizer: 分词器
            max_length: 最大序列长度
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 加载数据
        print(f"📊 加载数据: {data_file}")
        self.data = []
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                self.data.append(json.loads(line))
        
        print(f"✅ 加载了 {len(self.data)} 条数据")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """获取一条数据"""
        item = self.data[idx]
        conversations = item['conversations']
        
        # 构建Qwen聊天格式
        if len(conversations) >= 2:
            user_msg = conversations[0]
            assistant_msg = conversations[1]
            text = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{assistant_msg}<|im_end|>\n"
        else:
            text = ""
        
        # 分词编码
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        
        # labels就是input_ids
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100  # padding位置不计算loss
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


def create_dataloader(data_file: str, tokenizer: AutoTokenizer, 
                     batch_size: int = 4, max_length: int = 2048) -> DataLoader:
    """创建数据加载器"""
    dataset = LimaDataset(data_file, tokenizer, max_length)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # 简化：不使用多进程
        pin_memory=True
    )
    
    return dataloader
