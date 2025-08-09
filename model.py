import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.nn.utils.rnn import pad_packed_sequence
from typing import Dict, List, Optional
from TorchCRF import CRF

class LSTM_CRF(nn.Module):
    def __init__(self, vocab_size, tag_to_index, embedding_size, hidden_size, max_length, vectors=None):
        # 调用父类的初始化函数
        super(LSTM_CRF, self).__init__()
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        # 标签到索引的映射字典
        self.tag_to_index = tag_to_index
        # 标签数量
        self.target_size = len(tag_to_index)
        print(f"Model initialization: Number of labels={self.target_size}")
        # 验证标签索引范围
        max_index = max(tag_to_index.values())
        assert max_index == self.target_size - 1, f"Maximum value of tag index{max_index}It does not match the number of tags{self.target_size}"
    
        # 初始化嵌入层，如果提供了预训练词向量，则使用预训练词向量进行初始化
        if vectors is None:
            self.embedding = nn.Embedding(vocab_size, embedding_size)
        else:
            self.embedding = nn.Embedding.from_pretrained(vectors)
        
        # 初始化嵌入层的权重，使用均匀分布[-0.1, 0.1]
        self.embedding.weight.data.uniform_(-0.1, 0.1) 
    
        # 初始化BiLSTM模型
        self.lstm = nn.LSTM(
            embedding_size,
            hidden_size//2,
            num_layers=1,
            bidirectional=True,
            dropout=0.3,
            batch_first=True
        )
    
        # 输出层初始化
        self.hidden_to_tag = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, self.target_size)
        )
    
        # 定义条件随机场层
        self.crf = CRF(self.target_size)
        with torch.no_grad():
            self.crf.transitions.data.zero_()  # 初始化CRF转移矩阵为0
    
        # 存储最大句子长度
        self.max_length = max_length
    
        # 对BiLSTM的输出进行LayerNorm归一化
        self.lstm_norm = nn.LayerNorm(hidden_size)
    
        # 对输出层的输出进行LayerNorm归一化
        self.tag_norm = nn.LayerNorm(self.target_size)
 
    def get_mask(self, length_list: List[int]) -> torch.Tensor:
        device = next(self.parameters()).device
        batch_size = len(length_list)
        max_len = max(length_list)
        mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
        for i, length in enumerate(length_list):
            mask[i, :length] = 1
        return mask  # (batch_size, seq_len)

    def LSTM_Layer(self, input_ids: torch.Tensor, length_list: List[int]) -> torch.Tensor:
        # 将输入ID嵌入到向量空间中
        embeds = self.embedding(input_ids)  # (batch_size, seq_len, embedding_size)
        # 注释：对输入ID进行嵌入操作，得到嵌入向量embeds
    
        # 找到长度列表中的最大值
        max_len = max(length_list)
    
        # 将嵌入向量打包成填充序列
        packed_input = pack_padded_sequence(
            embeds, 
            lengths=length_list, 
            batch_first=True, 
            enforce_sorted=False
        )
    
        # 通过LSTM网络处理填充序列
        packed_output, _ = self.lstm(packed_input)
    
        # 将填充序列解包成标准张量格式
        output, _ = pad_packed_sequence(
            packed_output,
            total_length=max_len, 
            batch_first=True
            
        )

        return output
    
    def CRF_layer(self, input, targets, length_list):
        """
        适配0.7.2版本的CRF层调用
        输入要求:
        - input: (seq_len, batch_size, num_tags)
        - targets: (seq_len, batch_size)
        - mask: (seq_len, batch_size)
        """
        mask = self.get_mask(length_list).transpose(0, 1) 
        return -self.crf(input, targets, mask)
 
    def forward(self, sentences, length_list, tags):
        # 将输入句子通过LSTM层处理
        lstm_out = self.LSTM_Layer(sentences, length_list)  # (seq_len, batch_size, hidden_size)
        # 将LSTM层的输出转换为标签特征
        features = self.hidden_to_tag(lstm_out)
        # 对标签特征进行归一化处理
        features = self.tag_norm(features)
        # 对特征进行转置，以便后续处理
        features = features.transpose(0, 1)
        # 对标签进行转置，以便后续处理
        tags = tags.transpose(0, 1)
        # 使用CRF层进行解码，得到最终的标签序列
        return self.CRF_layer(features, tags, length_list)
 
    def predict(self, sentences, length_list):
        lstm_out = self.LSTM_Layer(sentences, length_list) 
        features = self.hidden_to_tag(lstm_out)
        mask = self.get_mask(length_list)
        features = features.transpose(0, 1) 
        mask = mask.transpose(0, 1)
        return self.crf.decode(features, mask)