import re
import json
import torch
import numpy as np
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

class NERDataProcessor:
    def __init__(self):
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.tag2idx = {}
        self.idx2tag = {}
        
    def build_vocab(self, sentences):
        # 构建词汇表
        for sentence in sentences:
            for word, tag in sentence:
                if word not in self.word2idx:
                    idx = len(self.word2idx)
                    self.word2idx[word] = idx
                    self.idx2word[idx] = word
        
        # 构建标签表
        all_tags = sorted({tag for sent in sentences for _, tag in sent})
        self.tag2idx = {tag: idx for idx, tag in enumerate(all_tags)}
        self.idx2tag = {idx: tag for tag, idx in self.tag2idx.items()}

    
    def load_glove_embeddings(self, glove_path, embedding_dim=100):
        # 加载GloVe词向量
        embeddings = {}
        with open(glove_path, 'r', encoding='utf-8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                vector = np.asarray(values[1:], dtype='float32')
                embeddings[word] = vector
        
        # 初始化嵌入矩阵
        vocab_size = len(self.word2idx)
        embedding_matrix = np.zeros((vocab_size, embedding_dim))
        
        for word, idx in self.word2idx.items():
            if word in embeddings:
                embedding_matrix[idx] = embeddings[word]
            elif word.lower() in embeddings:
                embedding_matrix[idx] = embeddings[word.lower()]
            else:
                # 对于未知词，使用随机初始化
                embedding_matrix[idx] = np.random.normal(scale=0.6, size=(embedding_dim,))
        
        return embedding_matrix
    
    def prepare_sequences(self, sentences):
        # 将句子转换为索引序列
        word_indices = []
        tag_indices = []
        
        for sentence in sentences:
            words = [self.word2idx.get(word, self.word2idx['<UNK>']) for word, _ in sentence]
            tags = [self.tag2idx.get(tag, self.tag2idx['O']) for _, tag in sentence] 
            word_indices.append(words)
            tag_indices.append(tags)
        
        return word_indices, tag_indices
    
class NERDataset(Dataset):
    def __init__(self, word_sequences, tag_sequences):
        self.word_sequences = word_sequences
        self.tag_sequences = tag_sequences
        
    def __len__(self):
        return len(self.word_sequences)
    
    def __getitem__(self, idx):
        return {
            'words': torch.tensor(self.word_sequences[idx], dtype=torch.long),
            'tags': torch.tensor(self.tag_sequences[idx], dtype=torch.long)
        }

def ner_collate_fn(batch):
    batch = [item for item in batch if len(item['words']) > 0]
    if not batch:
        raise ValueError("Empty batch detected!")
    
    lengths = [len(item['words']) for item in batch]
    lengths = torch.tensor(lengths, dtype=torch.long)
    max_len = max(lengths)
    
    # 统一使用配置的最大长度（或实际最大长度）
    max_len = min(max_len, 150)  
    
    # 改为 (batch_size, seq_len) 格式
    words = torch.zeros((len(batch), max_len), dtype=torch.long)
    tags = torch.zeros((len(batch), max_len), dtype=torch.long)
    masks = torch.zeros((len(batch), max_len), dtype=torch.uint8)
    
    for i, item in enumerate(batch):
        seq_len = min(lengths[i], max_len)
        words[i, :seq_len] = torch.as_tensor(item['words'][:seq_len])
        tags[i, :seq_len] = torch.as_tensor(item['tags'][:seq_len])
        masks[i, :seq_len] = 1
    
    return {
        'words': words,      # (batch_size, max_len)
        'tags': tags,        # (batch_size, max_len)
        'mask': masks,       # (batch_size, max_len)
        'lengths': lengths
    }