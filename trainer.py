"""训练器模块（简化版）- 含WandB监控"""
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import os
import math
import wandb
import gc

class Trainer:
    def __init__(self, model, train_dataloader: DataLoader, config: dict, use_wandb: bool = True):
        self.model = model
        self.train_dataloader = train_dataloader
        self.config = config
        self.use_wandb = use_wandb
        self.num_epochs = config['training']['num_epochs']
        self.gradient_accumulation_steps = config['training']['gradient_accumulation_steps']
        self.max_grad_norm = config['training']['max_grad_norm']
        self.output_dir = config['output']['output_dir']
        self.optimizer = AdamW(model.parameters(), lr=config['training']['learning_rate'], weight_decay=config['training']['weight_decay'])
        num_training_steps = len(train_dataloader) * self.num_epochs // self.gradient_accumulation_steps
        self.scheduler = get_linear_schedule_with_warmup(self.optimizer, num_warmup_steps=config['training']['warmup_steps'], num_training_steps=num_training_steps)
        self.global_step = 0
        if self.use_wandb:
            wandb.init(project="sft-training", name=f"lora-r{config['lora']['r']}-lr{config['training']['learning_rate']}", config=config)
            wandb.watch(model, log='all', log_freq=10)
            print("✅ WandB已连接")
        print(f"✅ 训练器初始化完成，总训练步数: {num_training_steps}")
    
    def get_memory_stats(self):
        if not torch.cuda.is_available():
            return {}
        torch.cuda.empty_cache()
        gc.collect()
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        max_allocated = torch.cuda.max_memory_allocated() / 1024**3
        model_params_size = lora_params_size = frozen_params_size = 0
        for name, param in self.model.named_parameters():
            param_size = param.numel() * param.element_size() / 1024**3
            if param.requires_grad:
                if 'lora' in name.lower():
                    lora_params_size += param_size
                else:
                    model_params_size += param_size
            else:
                frozen_params_size += param_size
        trainable_params_size = model_params_size + lora_params_size
        optimizer_states_size = trainable_params_size * 2
        activations_size = max(0, allocated - frozen_params_size - trainable_params_size - optimizer_states_size)
        return {"memory/total_allocated_gb": allocated, "memory/total_reserved_gb": reserved, "memory/max_allocated_gb": max_allocated, "memory/frozen_params_gb": frozen_params_size, "memory/lora_params_gb": lora_params_size, "memory/trainable_params_gb": model_params_size, "memory/optimizer_states_gb": optimizer_states_size, "memory/activations_gradients_gb": activations_size, "memory/gpu_utilization_%": (allocated / (reserved + 1e-6)) * 100}
    
    def train(self):
        print("\n" + "="*60)
        print("🚀 开始训练")
        print("="*60)
        for epoch in range(self.num_epochs):
            print(f"\n📍 Epoch {epoch + 1}/{self.num_epochs}")
            if self.use_wandb and epoch == 0:
                mem_stats = self.get_memory_stats()
                wandb.log({"epoch_start_memory": mem_stats})
                print(f"💾 训练开始显存: {mem_stats['memory/total_allocated_gb']:.2f}GB")
                print(f"   - 冻结参数: {mem_stats['memory/frozen_params_gb']:.2f}GB")
                print(f"   - LoRA参数: {mem_stats['memory/lora_params_gb']:.2f}GB")
            epoch_metrics = self.train_epoch(epoch)
            if self.use_wandb:
                epoch_mem_stats = self.get_memory_stats()
                wandb.log({"epoch": epoch + 1, "epoch_avg_loss": epoch_metrics['avg_loss'], "epoch_avg_ppl": epoch_metrics['avg_ppl'], **epoch_mem_stats})
        self.save_model("final_model")
        if self.use_wandb:
            wandb.finish()
        print("\n" + "="*60)
        print("🎉 训练完成！")
        print("="*60)
    
    def train_epoch(self, epoch: int):
        self.model.train()
        epoch_loss = 0
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch + 1}")
        for batch_idx, batch in enumerate(progress_bar):
            batch = {k: v.to(self.model.device) for k, v in batch.items()}
            outputs = self.model(**batch)
            loss = outputs.loss / self.gradient_accumulation_steps
            loss.backward()
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                    self.global_step += 1
                step_loss = loss.item() * self.gradient_accumulation_steps
                ppl = math.exp(step_loss)
                    current_lr = self.scheduler.get_last_lr()[0]
                progress_bar.set_postfix({'loss': f'{step_loss:.4f}', 'ppl': f'{ppl:.2f}', 'lr': f'{current_lr:.2e}'})
                if self.use_wandb:
                    log_dict = {"train/loss": step_loss, "train/perplexity": ppl, "train/learning_rate": current_lr, "train/grad_norm": grad_norm.item(), "train/epoch": epoch + (batch_idx + 1) / len(self.train_dataloader), "train/step": self.global_step}
                    if self.global_step % 10 == 0:
                        mem_stats = self.get_memory_stats()
                        log_dict.update(mem_stats)
                    wandb.log(log_dict)
            epoch_loss += loss.item() * self.gradient_accumulation_steps
        avg_loss = epoch_loss / len(self.train_dataloader)
        avg_ppl = math.exp(avg_loss)
        print(f"✅ Epoch {epoch + 1} 完成 - Loss: {avg_loss:.4f}, PPL: {avg_ppl:.2f}")
        self.save_model(f"epoch_{epoch + 1}")
        return {'avg_loss': avg_loss, 'avg_ppl': avg_ppl}
    
    def save_model(self, name: str):
        save_path = os.path.join(self.output_dir, name)
        os.makedirs(save_path, exist_ok=True)
        # 处理DDP模型：需要通过.module访问原始模型
        model_to_save = self.model.module if hasattr(self.model, 'module') else self.model
        model_to_save.save_pretrained(save_path)
        print(f"💾 模型已保存: {save_path}")
