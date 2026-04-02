
"""
CoOp: Context Optimization for Prompt Learning
Reference: https://arxiv.org/abs/2109.01134
"""
import os
import torch
import torch.nn as nn
import clip
from typing import List, Optional


class CoOpCLIP(nn.Module):
    """
    CoOp: Learning to Prompt for Vision-Language Models

    Key idea: Replace hand-crafted prompts with learnable context vectors
    Prompt format: [V1] [V2] ... [VM] [CLASS]
    where [V1], [V2], ..., [VM] are learnable context vectors
    """

    def __init__(
            self,
            model_name: str = "ViT-B/32",
            class_names: List[str] = None,
            n_ctx: int = 4,
            ctx_init: str = "",
            class_specific_context: bool = False,
            device: str = "cuda",
            clip_model_path: Optional[str] = None,
            coop_checkpoint_path: Optional[str] = None
    ):
        """
        Args:
            model_name: CLIP model name
            class_names: List of class names
            n_ctx: Number of context tokens
            ctx_init: Initialization text for context (empty for random init)
            class_specific_context: Whether to use class-specific context
            device: Device to run model on
        """
        super().__init__()

        self.device = device
        self.class_names = class_names
        self.n_ctx = n_ctx
        self.class_specific_context = class_specific_context

        if clip_model_path and os.path.exists(clip_model_path):
            print(f"Loading local CLIP model from: {clip_model_path}")
            try:
                # 只尝试加载 CLIP 模型
                self.clip_model, self.preprocess = clip.load(model_name, device="cpu")
                checkpoint = torch.load(clip_model_path, map_location="cpu", weights_only=False)

                # 尝试加载 CLIP 模型权重
                if isinstance(checkpoint, dict):
                    if 'clip_model' in checkpoint:
                        # 完整的 CLIP 模型
                        self.clip_model = checkpoint['clip_model']
                    elif 'state_dict' in checkpoint:
                        # CLIP 权重
                        self.clip_model.load_state_dict(checkpoint['state_dict'])
                    else:
                        # 可能不是 CLIP 权重
                        raise ValueError("Not a CLIP model checkpoint")
                else:
                    # 直接是模型对象
                    self.clip_model = checkpoint

                print("✓ Local CLIP model loaded successfully")

            except Exception as e:
                print(f"✗ Not a CLIP model or failed to load: {e}")
                print(f"Using original CLIP model: {model_name}")
                self.clip_model, self.preprocess = clip.load(model_name, device=device)
        else:
            print(f"Loading original CLIP model: {model_name}")
            self.clip_model, self.preprocess = clip.load(model_name, device=device)

        # 确保模型在正确的设备上
        self.clip_model = self.clip_model.to(device)

        # Freeze CLIP parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False

        # Get text encoder dimensions
        self.dtype = self.clip_model.dtype
        self.ctx_dim = self.clip_model.ln_final.weight.shape[0]

        # Initialize context vectors
        if ctx_init:
            # Initialize from text
            ctx_init_tokens = clip.tokenize(ctx_init).to(device)
            with torch.no_grad():
                embedding = self.clip_model.token_embedding(ctx_init_tokens).type(self.dtype)
            ctx_vectors = embedding[0, 1:1 + n_ctx, :]
            print(f"Context initialized from: '{ctx_init}'")
        else:
            # Random initialization
            ctx_vectors = torch.empty(n_ctx, self.ctx_dim, dtype=self.dtype, device=device)
            nn.init.normal_(ctx_vectors, std=0.02)
            print(f"Context randomly initialized")

        # Make context learnable
        if class_specific_context:
            # Different context for each class
            print(f"Using class-specific context")
            self.ctx = nn.Parameter(ctx_vectors.unsqueeze(0).repeat(len(class_names), 1, 1))
        else:
            # Shared context for all classes
            print(f"Using shared context")
            self.ctx = nn.Parameter(ctx_vectors)

        # Prepare class token embeddings
        self._prepare_class_tokens()

        print(f"CoOp initialized with {n_ctx} context tokens")
        print(f"Context shape: {self.ctx.shape}")
        print(f"Context requires_grad: {self.ctx.requires_grad}")
        print(f"Learnable parameters: {sum(p.numel() for p in self.parameters() if p.requires_grad)}")

    def _prepare_class_tokens(self):
        """Prepare class name token embeddings"""
        # Tokenize class names
        prompts = [f"a photo of a driver {name}" for name in self.class_names]
        prompts_tokens = clip.tokenize(prompts).to(self.device)

        # Get token embeddings
        with torch.no_grad():
            embedding = self.clip_model.token_embedding(prompts_tokens).type(self.dtype)

        # Extract class name tokens (skip SoT and context positions)
        # Format: [SoT] [ctx1] [ctx2] ... [ctxM] [class tokens...] [EoT] [PAD]...
        token_prefix = embedding[:, :1, :]  # SoT token
        token_suffix = embedding[:, 1 + self.n_ctx:, :]  # class tokens + EoT

        # 存储到缓冲区
        self.register_buffer("token_prefix", token_prefix)
        self.register_buffer("token_suffix", token_suffix)

        # 确保在正确的设备上
        self.token_prefix = self.token_prefix.to(self.device)
        self.token_suffix = self.token_suffix.to(self.device)

    def construct_prompts(self):
        """
        Construct prompts with learnable context

        Returns:
            prompts: Prompt embeddings [num_classes, seq_len, ctx_dim]
        """
        ctx = self.ctx

        if ctx.dim() == 2:
            # Shared context: [n_ctx, ctx_dim]
            # Expand to [num_classes, n_ctx, ctx_dim]
            ctx = ctx.unsqueeze(0).expand(len(self.class_names), -1, -1)

        # Concatenate: [SoT] + [context] + [class tokens + EoT]
        prefix = self.token_prefix
        suffix = self.token_suffix

        prompts = torch.cat([prefix, ctx, suffix], dim=1)

        return prompts

    def encode_text(self, prompts):
        """
        Encode text prompts using CLIP text encoder

        Args:
            prompts: Prompt embeddings [num_classes, seq_len, ctx_dim]

        Returns:
            text_features: Normalized text features [num_classes, feature_dim]
        """
        # 获取文本编码器
        text_encoder = self.clip_model.transformer

        x = prompts + self.clip_model.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # [seq_len, batch, dim]

        # 通过transformer
        x = text_encoder(x)
        x = x.permute(1, 0, 2)  # [batch, seq_len, dim]

        # 应用层归一化
        x = self.clip_model.ln_final(x).type(self.dtype)

        # 关键修复：正确获取EoT token的特征
        # CLIP中，EoT token是序列的最后一个token
        x = x[:, -1, :]  # 取最后一个token（EoT）

        # 投影到输出空间
        text_features = x @ self.clip_model.text_projection

        # 归一化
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
        image_features = self.clip_model.encode_image(images)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # Construct prompts with learnable context
        prompts = self.construct_prompts()

        # Encode text
        text_features = self.encode_text(prompts)

        # Compute similarity
        logits = 10.0 * image_features @ text_features.T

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


def test_model():
    """测试模型功能"""
    print("Testing CoOp model...")

    class_names = ["safe", "text right", "phone left"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create model
    model = CoOpCLIP(
        model_name="ViT-B/32",
        class_names=class_names,
        n_ctx=4,
        ctx_init="",
        class_specific_context=False,
        device=device
    )

    # Test forward pass
    dummy_images = torch.randn(2, 3, 224, 224).to(device)
    with torch.no_grad():
        model.eval()
        logits = model(dummy_images)
        print(f"Logits shape: {logits.shape}")
        print(f"Logits mean: {logits.mean().item():.4f}")

        probs = logits.softmax(dim=-1)
        print(f"Probability sum check:")
        print(f"  Sample 1 sum: {probs[0].sum().item():.4f}")
        print(f"  Sample 2 sum: {probs[1].sum().item():.4f}")

    # Test gradient
    model.train()
    dummy_labels = torch.tensor([0, 1], device=device)
    criterion = torch.nn.CrossEntropyLoss()

    logits = model(dummy_images)
    loss = criterion(logits, dummy_labels)
    loss.backward()

    if model.ctx.grad is not None:
        print(f"Gradient check: OK (norm: {model.ctx.grad.norm().item():.6f})")
    else:
        print(f"Gradient check: FAILED")

    print("Test completed!")


if __name__ == "__main__":
    test_model()