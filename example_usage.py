#!/usr/bin/env python3
"""
Example usage of the Transformer Sentiment Analysis project.
This script demonstrates different ways to use the sentiment classifier.
"""

import os
import sys
from model import create_model, get_tokenizer
from dataset import create_sample_data, create_data_loaders
from utils import get_device, set_seed
from inference import SentimentPredictor

def quick_training_example():
    """Example of training on sample data"""
    print("=== Quick Training Example ===")
    
    # Set up
    set_seed(42)
    device = get_device()
    model_name = "bert-base-uncased"
    
    # Create tokenizer and sample data
    tokenizer = get_tokenizer(model_name)
    sample_dataset = create_sample_data(tokenizer, max_length=128)
    
    print(f"Sample dataset size: {len(sample_dataset)}")
    print("Sample texts:")
    for i in range(min(3, len(sample_dataset))):
        item = sample_dataset[i]
        # Decode first few tokens to show text preview
        tokens = item['input_ids'][:20]
        text_preview = tokenizer.decode(tokens, skip_special_tokens=True)
        label = "Positive" if item['labels'].item() == 1 else "Negative"
        print(f"  {i+1}. {text_preview}... -> {label}")

def inference_example():
    """Example of using trained model for inference"""
    print("\n=== Inference Example ===")
    
    # Check if model exists
    model_path = "./saved_model"
    if not os.path.exists(model_path):
        print("No trained model found. Please run training first:")
        print("python train.py --sample_data --epochs 1")
        return
    
    try:
        # Load predictor
        predictor = SentimentPredictor(model_path)
        
        # Example predictions
        test_texts = [
            "I absolutely love this product!",
            "This is terrible, worst purchase ever.",
            "It's okay, nothing special.",
            "Amazing quality and fast delivery!",
            "Poor customer service and broken item."
        ]
        
        print("Making predictions on sample texts:")
        for text in test_texts:
            result = predictor.predict(text, return_probabilities=True)
            print(f"\nText: {text}")
            print(f"Prediction: {result['sentiment']} (confidence: {result['confidence']:.3f})")
            print(f"Probabilities: Pos={result['probabilities']['positive']:.3f}, "
                  f"Neg={result['probabilities']['negative']:.3f}")
            
    except Exception as e:
        print(f"Error during inference: {e}")
        print("The model might not be properly trained. Try training first.")

def batch_inference_example():
    """Example of batch inference"""
    print("\n=== Batch Inference Example ===")
    
    model_path = "./saved_model"
    if not os.path.exists(model_path):
        print("No trained model found. Skipping batch inference example.")
        return
    
    try:
        predictor = SentimentPredictor(model_path)
        
        # Create test file
        test_file = "example_texts.txt"
        sample_texts = [
            "This movie exceeded all my expectations!",
            "Boring plot and terrible acting.",
            "Decent film, worth watching once.",
            "Masterpiece of cinema!",
            "Complete waste of time and money.",
            "Average movie with some good moments.",
            "Outstanding performance by the cast!",
            "Disappointing sequel to a great original."
        ]
        
        with open(test_file, 'w') as f:
            for text in sample_texts:
                f.write(text + '\n')
        
        print(f"Created {test_file} with {len(sample_texts)} sample texts")
        
        # Batch prediction
        results = predictor.predict_batch(sample_texts)
        
        print("\nBatch prediction results:")
        positive_count = 0
        for i, result in enumerate(results, 1):
            print(f"{i}. {result['sentiment']} ({result['confidence']:.3f}) - {result['text'][:50]}...")
            if result['sentiment'] == 'Positive':
                positive_count += 1
        
        print(f"\nSummary: {positive_count}/{len(results)} positive, "
              f"{len(results)-positive_count}/{len(results)} negative")
        
        # Clean up
        os.remove(test_file)
        
    except Exception as e:
        print(f"Error during batch inference: {e}")

def model_architecture_example():
    """Example showing model architecture details"""
    print("\n=== Model Architecture Example ===")
    
    set_seed(42)
    device = get_device()
    
    # Create model
    model = create_model(model_name="bert-base-uncased", num_classes=2, dropout_rate=0.3)
    model.to(device)
    
    print(f"Model: {model.__class__.__name__}")
    print(f"Base model: {model.model_name}")
    print(f"Hidden size: {model.config.hidden_size}")
    print(f"Number of classes: {model.num_classes}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Show layer freezing example
    print("\nLayer freezing example:")
    print(f"Before freezing - Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    model.freeze_transformer_layers(6)
    frozen_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"After freezing 6 layers - Trainable params: {frozen_trainable:,}")
    
    model.unfreeze_all_layers()
    unfrozen_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"After unfreezing - Trainable params: {unfrozen_trainable:,}")

def main():
    """Run all examples"""
    print("Transformer Sentiment Analysis - Example Usage")
    print("=" * 50)
    
    # Run examples
    quick_training_example()
    model_architecture_example()
    inference_example()
    batch_inference_example()
    
    print("\n" + "=" * 50)
    print("Examples completed!")
    print("\nTo get started:")
    print("1. Install requirements: pip install -r requirements.txt")
    print("2. Train model: python train.py --sample_data --epochs 1")
    print("3. Run inference: python inference.py --text 'Your text here'")
    print("4. Interactive mode: python inference.py --interactive")

if __name__ == "__main__":
    main()