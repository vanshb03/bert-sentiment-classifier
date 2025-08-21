import torch
import torch.nn.functional as F
import argparse
import os
from transformers import AutoTokenizer

from model import create_model
from utils import get_device, set_seed

class SentimentPredictor:
    def __init__(self, model_path, device=None):
        self.device = device or get_device()
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Load model
        self.model = create_model()
        self.model.load_state_dict(torch.load(
            os.path.join(model_path, 'model.pt'), 
            map_location=self.device
        ))
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Model loaded from {model_path}")
    
    def predict(self, text, return_probabilities=False):
        """Predict sentiment for a single text"""
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=512,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probabilities = F.softmax(logits, dim=-1)
            prediction = torch.argmax(logits, dim=-1).item()
        
        sentiment = "Positive" if prediction == 1 else "Negative"
        confidence = probabilities[0][prediction].item()
        
        if return_probabilities:
            return {
                'sentiment': sentiment,
                'confidence': confidence,
                'probabilities': {
                    'negative': probabilities[0][0].item(),
                    'positive': probabilities[0][1].item()
                }
            }
        else:
            return sentiment, confidence
    
    def predict_batch(self, texts, batch_size=32):
        """Predict sentiment for multiple texts"""
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize batch
            encoding = self.tokenizer(
                batch_texts,
                truncation=True,
                padding='max_length',
                max_length=512,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            with torch.no_grad():
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
                probabilities = F.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1)
            
            for j, (pred, probs) in enumerate(zip(predictions, probabilities)):
                sentiment = "Positive" if pred.item() == 1 else "Negative"
                confidence = probs[pred].item()
                
                results.append({
                    'text': batch_texts[j],
                    'sentiment': sentiment,
                    'confidence': confidence
                })
        
        return results

def interactive_mode(predictor):
    """Interactive prediction mode"""
    print("\n=== Interactive Sentiment Analysis ===")
    print("Enter text to analyze (type 'quit' to exit):")
    
    while True:
        text = input("\n> ").strip()
        
        if text.lower() in ['quit', 'exit', 'q']:
            break
        
        if not text:
            continue
        
        result = predictor.predict(text, return_probabilities=True)
        
        print(f"Sentiment: {result['sentiment']}")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Probabilities - Positive: {result['probabilities']['positive']:.3f}, "
              f"Negative: {result['probabilities']['negative']:.3f}")

def demo_predictions(predictor):
    """Run demo predictions on sample texts"""
    demo_texts = [
        "This movie was absolutely fantastic! Amazing acting and storyline.",
        "Terrible film, complete waste of time. Boring and poorly made.",
        "The movie was okay, nothing special but watchable.",
        "Outstanding performance by the lead actor. Highly recommended!",
        "Disappointing sequel. The original was much better.",
        "Mixed feelings about this one. Some good parts, some bad.",
        "Masterpiece! This is cinema at its finest.",
        "Awful acting and terrible script. Avoid at all costs."
    ]
    
    print("\n=== Demo Predictions ===")
    results = predictor.predict_batch(demo_texts)
    
    for result in results:
        print(f"\nText: {result['text'][:60]}...")
        print(f"Sentiment: {result['sentiment']} (Confidence: {result['confidence']:.3f})")

def main():
    parser = argparse.ArgumentParser(description='Sentiment Analysis Inference')
    parser.add_argument('--model_path', default='./saved_model', help='Path to saved model')
    parser.add_argument('--text', type=str, help='Text to analyze')
    parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    parser.add_argument('--demo', action='store_true', help='Run demo predictions')
    parser.add_argument('--batch_file', type=str, help='File with texts to analyze (one per line)')
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        print(f"Error: Model not found at {args.model_path}")
        print("Please train a model first using train.py")
        return
    
    # Load predictor
    try:
        predictor = SentimentPredictor(args.model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Single text prediction
    if args.text:
        result = predictor.predict(args.text, return_probabilities=True)
        print(f"\nText: {args.text}")
        print(f"Sentiment: {result['sentiment']}")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Probabilities - Positive: {result['probabilities']['positive']:.3f}, "
              f"Negative: {result['probabilities']['negative']:.3f}")
    
    # Batch file prediction
    elif args.batch_file:
        if not os.path.exists(args.batch_file):
            print(f"Error: File {args.batch_file} not found")
            return
        
        with open(args.batch_file, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
        
        print(f"\nAnalyzing {len(texts)} texts from {args.batch_file}...")
        results = predictor.predict_batch(texts)
        
        # Save results
        output_file = args.batch_file.replace('.txt', '_results.txt')
        with open(output_file, 'w', encoding='utf-8') as f:
            for result in results:
                f.write(f"{result['sentiment']}\t{result['confidence']:.3f}\t{result['text']}\n")
        
        print(f"Results saved to {output_file}")
        
        # Print summary
        positive_count = sum(1 for r in results if r['sentiment'] == 'Positive')
        print(f"\nSummary:")
        print(f"Positive: {positive_count}/{len(results)} ({positive_count/len(results)*100:.1f}%)")
        print(f"Negative: {len(results)-positive_count}/{len(results)} ({(len(results)-positive_count)/len(results)*100:.1f}%)")
    
    # Demo mode
    elif args.demo:
        demo_predictions(predictor)
    
    # Interactive mode
    elif args.interactive:
        interactive_mode(predictor)
    
    # Default: show help
    else:
        print("No input provided. Use one of the following options:")
        print("  --text 'Your text here'     Analyze single text")
        print("  --interactive               Interactive mode")
        print("  --demo                      Run demo predictions")
        print("  --batch_file file.txt       Analyze texts from file")
        print("\nExample: python inference.py --text 'This movie was great!'")

if __name__ == "__main__":
    main()