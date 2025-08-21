import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from datasets import load_dataset
import numpy as np

class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def load_imdb_data(tokenizer, max_length=512, test_size=0.2):
    """Load and preprocess IMDB dataset"""
    print("Loading IMDB dataset...")
    
    # Load dataset
    dataset = load_dataset("imdb")
    
    # Extract train data
    train_texts = dataset['train']['text']
    train_labels = dataset['train']['label']
    
    # Extract test data
    test_texts = dataset['test']['text']
    test_labels = dataset['test']['label']
    
    # Create datasets
    train_dataset = SentimentDataset(
        texts=train_texts,
        labels=train_labels,
        tokenizer=tokenizer,
        max_length=max_length
    )
    
    test_dataset = SentimentDataset(
        texts=test_texts,
        labels=test_labels,
        tokenizer=tokenizer,
        max_length=max_length
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    return train_dataset, test_dataset

def create_data_loaders(train_dataset, test_dataset, batch_size=16, num_workers=4):
    """Create PyTorch data loaders"""
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    return train_loader, test_loader

def create_sample_data(tokenizer, max_length=512):
    """Create small sample dataset for quick testing"""
    sample_texts = [
        "This movie was absolutely fantastic! Great acting and plot.",
        "Terrible film, waste of time. Poor acting and boring story.",
        "Average movie, nothing special but watchable.",
        "Outstanding performance by the lead actor. Highly recommended!",
        "Disappointing sequel. The original was much better."
    ]
    
    sample_labels = [1, 0, 1, 1, 0]  # 1 = positive, 0 = negative
    
    dataset = SentimentDataset(
        texts=sample_texts,
        labels=sample_labels,
        tokenizer=tokenizer,
        max_length=max_length
    )
    
    return dataset