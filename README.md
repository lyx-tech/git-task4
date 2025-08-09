# 任务四：基于LSTM+CRF的序列标注

## 一、实验概述

### 1.1 实验背景

用LSTM+CRF来训练序列标注模型：以Named Entity Recognition为例。

### 1.2 实验目标

（1）利用LSTM+CRF模型实现命名实体识别（NER）任务

（2）了解F1等评价指标、无向图模型、CRF模型知识

## 二、实验设计与实现

### 2.1 数据预处理

#### 2.1.1 数据加载与采样

从CONLL 2003数据集中加载训练集、验证集和测试集。同时支持按比例采样数据，便于快速实验迭代。

#### 2.1.2 词汇表与标签表构建

基于训练数据构建词汇表（`word2idx`和`idx2word`）和标签表（`tag2idx`和`idx2tag`），其中词汇表包含`<PAD>`和`<UNK>`特殊标记，标签表支持BIO标注格式。

#### 2.1.3 词向量初始化

加载预训练的GloVe词向量（选择100维），覆盖词汇表中的单词。对于未登录词（OOV），使用随机初始化（正态分布，标准差为0.6）

#### 2.1.4 序列填充与批处理

将句子和标签转换为索引序列，并进行填充（`max_length=150`）。使用自定义的`ner_collate_fn`生成批次数据，包含词索引、标签索引、掩码和实际长度。

### 2.2 配置参数

采用全部数据（采样比例为1），训练轮次为50，学习率为0.001

```
class Config:
    # 模型参数
    embedding_dim = 100  # 词向量维度
    hidden_dim = 256     # 双向LSTM，实际每边为hidden_dim//2
    num_layers = 1       # 通常1层足够，CRF已经能捕捉复杂关系
    dropout = 0.3
    max_length = 150     # 最大序列长度

    # 训练参数
    epochs = 50
    batch_size = 64      
    learning_rate = 0.001
    SAMPLE_RATIO = 1   # 采样比例

    # 数据路径 
    train_file = "D:/000personal/dataset/Conll-2003/train.txt"
    dev_file = "D:/000personal/dataset/Conll-2003/dev.txt"
    test_file = "D:/000personal/dataset/Conll-2003/test.txt"
    glove_path = "D:/000personal/dataset/glove.6B.100d.txt/glove.6B.100d.txt"

    # 模型保存路径
    save_path = "D:/VSWorkSpace/Python/git-task4/output.pth"

    # 新增CRF相关配置
    use_crf = True       # 是否使用CRF层
    tag_scheme = "BIO"   # 标签方案
```

### 2.3 LSTM_CRF模型

- 本任务采用LSTM+CRF的混合架构进行序列标注，核心思想是通过BiLSTM捕捉输入序列的上下文特征，再通过CRF层建模标签间的依赖关系，从而解决命名实体识别（NER）任务。

- 具体地，模型首先通过嵌入层将词索引映射为稠密向量，再经双向LSTM（BiLSTM）编码上下文信息，输出每个位置的标签分布向量（发射分数）。这些发射分数与CRF层学习的标签转移概率矩阵共同作用：CRF通过全局归一化的条件随机场建模标签间依赖关系（如B-I-O的合法转移），并利用`Viterbi`算法解码出全局最优的标签序列。该架构结合了深度学习的特征提取能力与概率图模型的序列约束优势，显著提升了实体边界的识别精度。

#### 2.3.1 嵌入层

将输入的单词索引映射为稠密词向量，使用预训练的GloVe词向量初始化，未登录词（OOV）和 `<UNK>` 标记使用随机初始化。

```
# 初始化嵌入层，如果提供了预训练词向量，则使用预训练词向量进行初始化
if vectors is None:
    self.embedding = nn.Embedding(vocab_size, embedding_size)
else:
    self.embedding = nn.Embedding.from_pretrained(vectors)
# 初始化嵌入层的权重，使用均匀分布[-0.1, 0.1]
self.embedding.weight.data.uniform_(-0.1, 0.1) 
```

#### 2.3.2 BiLSTM层

编码输入序列的上下文信息，支持动态序列长度处理（避免无效计算）。

```
# 初始化BiLSTM模型
self.lstm = nn.LSTM(
    embedding_size,
    hidden_size//2,
    num_layers=1,
    bidirectional=True,
    dropout=0.3,
    batch_first=True
)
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
```

#### 2.3.3 输出层

将BiLSTM的输出转换为每个位置的标签分布（发射分数），使用 `GELU` 激活和 `LayerNorm` 归一化。

```
# 输出层初始化
self.hidden_to_tag = nn.Sequential(
    nn.Linear(hidden_size, hidden_size),
    nn.GELU(),
    nn.LayerNorm(hidden_size),
    nn.Linear(hidden_size, self.target_size)
)
# 计算发射分数(标签分布)
features = self.hidden_to_tag(lstm_out)
features = self.tag_norm(features)
```

#### 2.3.4 CRF层

采用0.7.2版本的CRF，学习标签间的转移概率，训练时计算负对数似然损失，预测时使用`Viterbi`解码最优标签序列。

```
# 定义条件随机场层
self.crf = CRF(self.target_size)
with torch.no_grad():
    self.crf.transitions.data.zero_()  # 初始化CRF转移矩阵为0
# 训练时计算损失（含转移约束）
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
# 预测时解码最优序列
def predict(self, sentences, length_list):
    lstm_out = self.LSTM_Layer(sentences, length_list) 
    features = self.hidden_to_tag(lstm_out)
    mask = self.get_mask(length_list)
    features = features.transpose(0, 1) 
    mask = mask.transpose(0, 1)
    return self.crf.decode(features, mask)
```

## 三、实验结果

训练损失从初始值快速下降，最终稳定在较低水平。训练集的F1分数从初始值逐步上升，最终达到较高水平（约0.98左右）。验证集的F1分数同样逐步上升，最后稳定在0.72左右。训练过程收敛良好，未出现剧烈波动。

![output](D:\VSWorkSpace\Python\git-task4\output.png)
