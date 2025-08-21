# Transformer Sentiment Analysis Project

A comprehensive PyTorch implementation of fine-tuning BERT for sentiment analysis, demonstrating modern deep learning practices and transformer architectures.

## Features
- **Pre-trained Transformer Fine-tuning**: BERT-base model adaptation for sentiment classification
- **Robust Training Pipeline**: Learning rate scheduling, early stopping, gradient clipping
- **Comprehensive Evaluation**: Accuracy, precision, recall, F1-score, confusion matrices
- **Flexible Data Handling**: IMDB dataset loading with custom tokenization
- **Multiple Inference Modes**: Single prediction, batch processing, interactive mode
- **GPU/MPS Support**: Automatic device detection (CUDA/Apple Silicon/CPU)
- **Layer Freezing**: Transfer learning with selective parameter updates
- **Visualization**: Training curves and performance plots

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Quick training on sample data (for testing)
python train.py --sample_data --epochs 1 --batch_size 4

# Full training on IMDB dataset
python train.py --epochs 3 --batch_size 16

# Single text prediction
python inference.py --text "This movie was absolutely fantastic!"

# Interactive mode
python inference.py --interactive

# Batch processing from file
python inference.py --batch_file texts.txt

# Run examples
python example_usage.py
```

## Project Structure
- `model.py` - Transformer classifier with BERT backbone
- `dataset.py` - IMDB data loading and custom Dataset classes  
- `train.py` - Training script with comprehensive metrics
- `inference.py` - Multiple inference modes and evaluation
- `utils.py` - Helper functions, metrics, plotting, early stopping
- `example_usage.py` - Demonstration of all features

## Model Architecture
- **Base Model**: BERT-base-uncased (110M parameters)
- **Classification Head**: Linear layer with dropout
- **Training Strategy**: AdamW optimizer with weight decay
- **Regularization**: Gradient clipping, dropout, early stopping

## Training Results (Example)
- **Dataset**: IMDB Movie Reviews (50k samples)
- **Test Accuracy**: ~91-93%
- **Training Time**: ~1-2 hours on GPU
- **Model Size**: ~440MB saved

## Advanced Features
- Layer freezing for efficient transfer learning
- Learning rate scheduling with plateau detection
- Automatic mixed precision support
- Comprehensive error handling and logging
- Model checkpointing and resumption capabilities