

# import necessary libraries
import json
import os
import torch
from torch.utils.data import Dataset,DataLoader
from transformers import AutoTokenizer
from typing import List,Dict


# DATASET CLASS


class LimaDataset(Dataset):

    def __init__(self,data_file:str,tokenizer:AutoTokenizer,max_length:int = 1024):
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.data = []
        # fill data
        print('数据路径: ',data_file)
        with open(data_file,'r') as f:
            for line in f:
                self.data.append(json.loads(line))

        print('数据长度: ',len(self.data))


    def __len__(self):
        return len(self.data)


    def __getitem__(self,index):
        
        item = self.data[index]
        conversations = item['conversations']
        
        if len(conversations) == 2:
            user_msg = conversations[0]
            assistant_msg = conversations[1]
            text = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{assistant_msg}<|im_end|>"
        else:
            text = ""

        encoding = self.tokenizer(
            text,
            max_length = self.max_length,
            padding = 'max_length',
            truncation = True,
            return_tensors = 'pt'
        )
        tokenized_tokens = self.tokenizer.tokenize(text)
        input_ids = encoding['input_ids']
        attention_mask = encoding['attention_mask']

        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        # 把text中属于{assistant_msg}前面的labels设置为-100
        labels[:tokenized_tokens.index('assistant')] = -100
        

        return {
            'input_ids': input_ids,
            # 'input_tokens':tokenizer.tokenize(text),
            'attention_mask': attention_mask,
            'labels': labels
        }


def create_dataloader(data_file:str,tokenizer:AutoTokenizer,max_length:int = 1024,batch_size:int = 2):
    dataset = LimaDataset(data_file = data_file,
                        tokenizer = tokenizer,
                        max_length = max_length)
    dataloader = DataLoader(
        dataset = dataset,
        batch_size = batch_size,
        shuffle = True,
        num_workers = 2,
        pin_memory = True,
    )
    return dataloader



if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
    dataset = LimaDataset(data_file = '/data/tianjh/work/dataset/lima/train.jsonl',
                        tokenizer = tokenizer,
                        max_length = 1024)
    print(len(dataset))
    print(dataset[0])
