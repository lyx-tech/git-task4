import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns   
from tqdm.auto import tqdm
from time import time

def train_model(model, train_loader, val_loader, epochs=10, lr=1e-5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # 使用Adam优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,weight_decay=1e-6,eps=1e-8)
    # 改用余弦退火学习率
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',       # 监控loss下降
        factor=0.5,       # 学习率衰减系数
        patience=2       # 容忍2个epoch不下降
    )
    
    metrics = {
        'train_loss': [], 'val_loss': [],
        'train_f1': [], 'val_f1': [],
        'grad_mean': [], 'grad_std': [],
        'batch_loss': []
    }
    
    for epoch in range(epochs):
        model.train()
        epoch_train_loss, total_samples = 0.0, 0
        start_time = time()
        
        # 用于计算F1分数
        all_train_preds = []
        all_train_labels = []
        
        train_pbar = tqdm(train_loader, 
                         desc=f'Epoch {epoch+1}/{epochs} [Train]',
                         leave=False)
        
        for batch in train_pbar:
            words = batch['words'].to(device)
            tags = batch['tags'].to(device)
            mask = batch['mask'].to(device)
            lengths = batch['lengths'].to(device) if 'lengths' in batch else None
            
            optimizer.zero_grad()
            
            # LSTM-CRF前向传播返回的是损失（负对数似然）
            loss = model(words, lengths, tags)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            
            # 记录梯度统计
            grads = torch.cat([p.grad.view(-1) for p in model.parameters() if p.grad is not None])
            metrics['grad_mean'].append(grads.norm(2).item())
            metrics['grad_std'].append(grads.std().item())
            
            optimizer.step()
            
            # 预测并收集结果用于计算F1
            with torch.no_grad():
                preds = model.predict(words, lengths)
                # 展平预测和标签（忽略padding部分）
                for i in range(words.size(0)):
                    if lengths is not None:
                        valid_len = lengths[i].item()
                    else:
                        valid_len = mask[:, i].sum().item()
                    valid_len = min(valid_len, words.size(1))
                    all_train_preds.extend(preds[i][:valid_len])
                    all_train_labels.extend(tags[i,:valid_len].cpu().tolist())
                
                metrics['batch_loss'].append(loss.item())
                epoch_train_loss += loss.item() * words.size(0)
                total_samples += words.size(0)
            
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # 计算训练F1
        train_f1 = f1_score(all_train_labels, all_train_preds, average='macro')
        metrics['train_f1'].append(train_f1)
        metrics['train_loss'].append(epoch_train_loss / total_samples)
        
        # 验证阶段
        model.eval()
        val_loss, val_samples = 0.0, 0
        all_val_preds = []
        all_val_labels = []
        
        val_pbar = tqdm(val_loader, 
                       desc=f'Epoch {epoch+1}/{epochs} [Val]',
                       leave=False)
        
        with torch.no_grad():
            for batch in val_pbar:
                words = batch['words'].to(device)
                tags = batch['tags'].to(device)
                mask = batch['mask'].to(device)
                lengths = batch['lengths'].to(device) if 'lengths' in batch else None
                
                loss = model(words, lengths, tags)
                preds = model.predict(words, lengths)
                
                # 收集验证集结果
                for i in range(words.size(0)):
                    if lengths is not None:
                        valid_len = lengths[i].item()
                    else:
                        valid_len = mask[:, i].sum().item()
                    valid_len = min(valid_len, words.size(1))
                    all_val_preds.extend(preds[i][:valid_len])
                    all_val_labels.extend(tags[i,:valid_len].cpu().tolist())
                
                val_loss += loss.item() * words.size(0)
                val_samples += words.size(0)
                
                val_pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})
        
        # 计算验证F1
        val_f1 = f1_score(all_val_labels, all_val_preds, average='macro')
        metrics['val_f1'].append(val_f1)
        metrics['val_loss'].append(val_loss / val_samples)
        
        # 学习率调整
        scheduler.step(val_loss)
        
        # 打印epoch摘要
        epoch_time = time() - start_time
        print(f"\nEpoch {epoch+1}/{epochs} ({epoch_time:.1f}s)")
        print(f"Train Loss: {metrics['train_loss'][-1]:.4f} | F1: {metrics['train_f1'][-1]:.4f}")
        print(f"Val Loss: {metrics['val_loss'][-1]:.4f} | F1: {metrics['val_f1'][-1]:.4f}")
        print(f"Gradient Norm: {metrics['grad_mean'][-1]:.4f} ± {metrics['grad_std'][-1]:.4f}")
    
    return model, metrics

def plot_metrics(metrics):
    sns.set_style("whitegrid")
    plt.figure(figsize=(12, 8))
    
    # 1. 损失曲线
    plt.subplot(2, 1, 1)
    epochs = range(1, len(metrics['train_loss']) + 1)
    
    plt.plot(epochs, metrics['train_loss'], 'b-o', label='Train Loss')
    plt.plot(epochs, metrics['val_loss'], 'r-s', label='Val Loss')
    
    plt.title('Training and Validation Loss', fontsize=14, pad=15)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend()
    
    # 2. F1分数曲线
    plt.subplot(2, 1, 2)
    plt.plot(epochs, metrics['train_f1'], 'b-o', label='Train F1')
    plt.plot(epochs, metrics['val_f1'], 'r-s', label='Val F1')
    
    plt.title('Training and Validation F1 Score', fontsize=14, pad=15)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.legend()
    
    plt.tight_layout()
    plt.show()