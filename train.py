import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from tqdm import tqdm
import argparse
import os

from model import create_model, get_tokenizer
from dataset import load_imdb_data, create_data_loaders, create_sample_data
from utils import set_seed, get_device, calculate_metrics, plot_training_history, EarlyStopping

def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}')
    
    for batch in progress_bar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        
        # Get predictions
        predictions = torch.argmax(logits, dim=-1)
        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        progress_bar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(train_loader)
    metrics = calculate_metrics(all_predictions, all_labels)
    
    return avg_loss, metrics

def evaluate(model, test_loader, criterion, device):
    """Evaluate model on test set"""
    model.eval()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Evaluating'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            
            predictions = torch.argmax(logits, dim=-1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(test_loader)
    metrics = calculate_metrics(all_predictions, all_labels)
    
    return avg_loss, metrics, all_predictions, all_labels

def main():
    parser = argparse.ArgumentParser(description='Train sentiment classifier')
    parser.add_argument('--model_name', default='bert-base-uncased', help='Pretrained model name')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=2e-5, help='Learning rate')
    parser.add_argument('--max_length', type=int, default=512, help='Max sequence length')
    parser.add_argument('--sample_data', action='store_true', help='Use sample data for quick testing')
    parser.add_argument('--freeze_layers', type=int, default=0, help='Number of layers to freeze')
    parser.add_argument('--save_path', default='./saved_model', help='Path to save model')
    
    args = parser.parse_args()
    
    # Set random seed
    set_seed(42)
    
    # Get device
    device = get_device()
    
    # Load tokenizer
    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = get_tokenizer(args.model_name)
    
    # Load data
    if args.sample_data:
        print("Using sample data for quick testing...")
        train_dataset = create_sample_data(tokenizer, args.max_length)
        test_dataset = create_sample_data(tokenizer, args.max_length)
    else:
        train_dataset, test_dataset = load_imdb_data(tokenizer, args.max_length)
    
    # Create data loaders
    train_loader, test_loader = create_data_loaders(
        train_dataset, test_dataset, args.batch_size
    )
    
    # Create model
    print(f"Creating model: {args.model_name}")
    model = create_model(args.model_name, num_classes=2, dropout_rate=0.3)
    
    # Freeze layers if specified
    if args.freeze_layers > 0:
        model.freeze_transformer_layers(args.freeze_layers)
    
    model.to(device)
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)
    
    # Early stopping
    early_stopping = EarlyStopping(patience=3, min_delta=0.001)
    
    # Training history
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    print(f"Starting training for {args.epochs} epochs...")
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Evaluate
        val_loss, val_metrics, _, _ = evaluate(model, test_loader, criterion, device)
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Store history
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_metrics['accuracy'])
        val_accuracies.append(val_metrics['accuracy'])
        
        # Print results
        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_metrics['accuracy']:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
        print(f"Val F1: {val_metrics['f1']:.4f}")
        
        # Early stopping check
        if early_stopping(val_loss, model):
            print(f"Early stopping triggered after epoch {epoch}")
            break
    
    # Final evaluation
    print("\nFinal evaluation on test set:")
    test_loss, test_metrics, predictions, labels = evaluate(
        model, test_loader, criterion, device
    )
    
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall: {test_metrics['recall']:.4f}")
    print(f"Test F1: {test_metrics['f1']:.4f}")
    
    # Save model
    os.makedirs(args.save_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(args.save_path, 'model.pt'))
    tokenizer.save_pretrained(args.save_path)
    
    # Plot training history
    if len(train_losses) > 1:
        plot_training_history(
            train_losses, val_losses, train_accuracies, val_accuracies,
            save_path=os.path.join(args.save_path, 'training_history.png')
        )
    
    print(f"\nModel saved to {args.save_path}")

if __name__ == "__main__":
    main()