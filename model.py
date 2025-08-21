import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoConfig

class SentimentClassifier(nn.Module):
    def __init__(self, model_name="bert-base-uncased", num_classes=2, dropout_rate=0.3):
        super(SentimentClassifier, self).__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        
        # Load pre-trained transformer
        self.config = AutoConfig.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name)
        
        # Classification head
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.config.hidden_size, num_classes)
        
        # Initialize weights for classification head
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        # Get transformer outputs
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # Use [CLS] token representation
        pooled_output = outputs.pooler_output
        
        # Apply dropout and classification
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        return logits
    
    def freeze_transformer_layers(self, num_layers_to_freeze=6):
        """Freeze bottom transformer layers for transfer learning"""
        modules_to_freeze = []
        
        # Freeze embeddings
        modules_to_freeze.append(self.transformer.embeddings)
        
        # Freeze specified number of encoder layers
        for i in range(num_layers_to_freeze):
            if i < len(self.transformer.encoder.layer):
                modules_to_freeze.append(self.transformer.encoder.layer[i])
        
        for module in modules_to_freeze:
            for param in module.parameters():
                param.requires_grad = False
        
        print(f"Froze {len(modules_to_freeze)} transformer modules")
    
    def unfreeze_all_layers(self):
        """Unfreeze all parameters for full fine-tuning"""
        for param in self.parameters():
            param.requires_grad = True
        print("Unfroze all model parameters")

def create_model(model_name="bert-base-uncased", num_classes=2, dropout_rate=0.3):
    """Factory function to create sentiment classifier"""
    return SentimentClassifier(
        model_name=model_name,
        num_classes=num_classes,
        dropout_rate=dropout_rate
    )

def get_tokenizer(model_name="bert-base-uncased"):
    """Get corresponding tokenizer for the model"""
    return AutoTokenizer.from_pretrained(model_name)