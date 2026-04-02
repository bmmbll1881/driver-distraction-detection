"""
CLIP Zero-Shot Inference Model
"""
import torch
import torch.nn as nn
import clip
from typing import List


class CLIPZeroShot(nn.Module):
    """
    Zero-shot inference using pretrained CLIP model
    """
    
    def __init__(
        self,
        model_name: str = "ViT-B/32",
        class_names: List[str] = None,
        prompt_template: str = "a photo of a driver {}",
        device: str = "cuda"
    ):
        """
        Args:
            model_name: CLIP model name (e.g., "ViT-B/32", "RN50")
            class_names: List of class names
            prompt_template: Template for text prompts (use {} for class name)
            device: Device to run model on
        """
        super().__init__()
        
        self.device = device
        self.class_names = class_names
        self.prompt_template = prompt_template
        
        # Load CLIP model
        print(f"Loading CLIP model: {model_name}")
        self.clip_model, self.preprocess = clip.load(model_name, device=device)
        self.clip_model.eval()
        
        # Freeze all parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        # Prepare text features
        if class_names is not None:
            self.text_features = self._prepare_text_features()
        else:
            self.text_features = None
    
    def _prepare_text_features(self):
        """Prepare text features for all classes"""
        # Create text prompts
        prompts = [self.prompt_template.format(name) for name in self.class_names]
        
        # Tokenize
        text_tokens = clip.tokenize(prompts).to(self.device)
        
        # Encode text
        with torch.no_grad():
            text_features = self.clip_model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features
    
    def forward(self, images):
        """
        Forward pass
        
        Args:
            images: Batch of images [B, 3, H, W]
        
        Returns:
            logits: Classification logits [B, num_classes]
        """
        # Encode images
        with torch.no_grad():
            image_features = self.clip_model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        # Compute similarity
        logits = 100.0 * image_features @ self.text_features.T
        
        return logits
    
    def predict(self, images):
        """
        Predict class labels
        
        Args:
            images: Batch of images [B, 3, H, W]
        
        Returns:
            predictions: Predicted class indices [B]
            probabilities: Class probabilities [B, num_classes]
        """
        logits = self.forward(images)
        probabilities = logits.softmax(dim=-1)
        predictions = logits.argmax(dim=-1)
        
        return predictions, probabilities
    
    def set_class_names(self, class_names: List[str]):
        """Update class names and recompute text features"""
        self.class_names = class_names
        self.text_features = self._prepare_text_features()
    
    def set_prompt_template(self, template: str):
        """Update prompt template and recompute text features"""
        self.prompt_template = template
        if self.class_names is not None:
            self.text_features = self._prepare_text_features()


if __name__ == "__main__":
    # Test CLIP zero-shot model
    class_names = [
        "safe driving",
        "texting right",
        "talking on the phone right",
        "texting left",
        "talking on the phone left",
        "operating the radio",
        "drinking",
        "reaching behind",
        "hair and makeup",
        "talking to passenger"
    ]
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create model
    model = CLIPZeroShot(
        model_name="ViT-B/32",
        class_names=class_names,
        prompt_template="a photo of a driver {}",
        device=device
    )
    
    # Test forward pass
    dummy_images = torch.randn(4, 3, 224, 224).to(device)
    logits = model(dummy_images)
    print(f"Logits shape: {logits.shape}")
    
    predictions, probabilities = model.predict(dummy_images)
    print(f"Predictions: {predictions}")
    print(f"Probabilities shape: {probabilities.shape}")
