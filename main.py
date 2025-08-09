# main.py
import random
from sklearn.metrics import f1_score
import torch
from model import LSTM_CRF
from train import train_model, plot_metrics
from preprocessing import NERDataProcessor,NERDataset,ner_collate_fn
from tqdm.auto import tqdm
import os
from torch.utils.data import DataLoader

def evaluate_model(model, data_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            words = batch['words'].to(device)  # (seq_len, batch_size)
            tags = batch['tags'].to(device)    # (seq_len, batch_size)
            mask = batch['mask'].to(device)    # (seq_len, batch_size)
            lengths = batch['lengths'].to(device) if 'lengths' in batch else None
            
            # 计算损失
            loss = model(words, lengths, tags)
            batch_size = words.size(0)  # 获取当前实际batch大小
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            
            # 获取预测
            preds = model.predict(words, lengths)
            
            # 收集结果（忽略padding）
            for i in range(batch_size):  # 使用batch_size而不是words.size(1)
                if lengths is not None:
                    valid_len = min(lengths[i].item(), words.size(1))  # 不超过seq_len
                else:
                    valid_len = mask[:, i].sum().item()
                
                all_preds.extend(preds[i][:valid_len])
                all_labels.extend(tags[i,:valid_len].cpu().tolist())  # 注意tags维度
    
    # 计算F1分数
    f1 = f1_score(all_labels, all_preds, average='macro')
    avg_loss = total_loss / total_samples
    
    return avg_loss, f1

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

def main():
    # 初始化配置
    config = Config()
    
    # 修改后的数据加载函数，支持采样
    def load_conll_data_with_sample(file_path, sample_ratio=1.0):
        """
        加载CONLL数据并可选地进行采样
        """
        sentences = []
        current_sentence = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:  # 空行表示句子结束
                    if current_sentence:
                        sentences.append(current_sentence)
                        current_sentence = []
                else:
                    if line.startswith('-DOCSTART-'):  # 跳过文档起始标记
                        continue
                    parts = line.split()
                    if len(parts) < 4:  # 确保有足够的列
                        continue
                    word = parts[0]
                    tag = parts[-1]  # 最后一列是NER标签
                    current_sentence.append((word, tag))
        
        # 添加最后一个句子（如果文件不以空行结束）
        if current_sentence:
            sentences.append(current_sentence)
        
        # 采样逻辑
        if sample_ratio < 1.0:
            sample_size = max(1, int(len(sentences) * sample_ratio))
            sentences = random.sample(sentences, sample_size)
        
        # 添加标签检查
        all_tags = {tag for sent in sentences for _, tag in sent}
        print(f"\nfile [{file_path}] contains tag:", all_tags)
    
        # 检查无效标签（如空标签）
        if '' in all_tags:
            print("warn: found empty string tag")
    
        return sentences
    
    # 加载数据（可能被采样）
    print("Loading data...")
    train_sentences = load_conll_data_with_sample(config.train_file, config.SAMPLE_RATIO)
    dev_sentences = load_conll_data_with_sample(config.dev_file, config.SAMPLE_RATIO)
    test_sentences = load_conll_data_with_sample(config.test_file, config.SAMPLE_RATIO)
    
    # 初始化数据处理器
    processor = NERDataProcessor()
    
    # 构建词汇表和标签表（只在训练数据上构建）
    print("Building vocabulary...")
    processor.build_vocab(train_sentences)
    
    # 加载预训练词向量
    print("Loading GloVe embeddings...")
    embedding_matrix = processor.load_glove_embeddings(config.glove_path, config.embedding_dim)
    
    # 准备序列数据
    print("Preparing sequences...")
    train_word_seq, train_tag_seq = processor.prepare_sequences(train_sentences)
    dev_word_seq, dev_tag_seq = processor.prepare_sequences(dev_sentences)
    test_word_seq, test_tag_seq = processor.prepare_sequences(test_sentences)
    
    # 创建数据集
    train_dataset = NERDataset(train_word_seq, train_tag_seq)
    dev_dataset = NERDataset(dev_word_seq, dev_tag_seq)
    test_dataset = NERDataset(test_word_seq, test_tag_seq)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True, 
        collate_fn=ner_collate_fn
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=ner_collate_fn
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=ner_collate_fn
    )
    
    # 初始化模型
    print("Initializing model...")
    model = LSTM_CRF(
        vocab_size=len(processor.word2idx),
        tag_to_index=processor.tag2idx,
        embedding_size=config.embedding_dim,
        hidden_size=config.hidden_dim,
        max_length=config.max_length,
        vectors=torch.FloatTensor(embedding_matrix)
    )
    # 测试单个batch的维度
    test_batch = next(iter(train_loader))
    print("words shape:", test_batch['words'].shape)  
    print("tags shape:", test_batch['tags'].shape)    
    print("mask shape:", test_batch['mask'].shape)  
    # 训练模型
    print("Start training...")
    trained_model, metrics = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=dev_loader,
        epochs=config.epochs,
        lr=config.learning_rate
    )
    
    # 保存模型
    os.makedirs(os.path.dirname(config.save_path), exist_ok=True)
    torch.save(trained_model.state_dict(), config.save_path)
    print(f"Model saved to {config.save_path}")
    
    # 可视化训练过程
    plot_metrics(metrics)
    
    # 在测试集上评估
    print("\nEvaluating on test set...")
    test_loss, test_f1 = evaluate_model(trained_model, test_loader)
    print(f"Test Loss: {test_loss:.4f} | Test F1: {test_f1:.4f}")

if __name__ == "__main__":
    main()