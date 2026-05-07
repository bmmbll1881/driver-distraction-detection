"""
CoCoOp: Conditional Context Optimization for Prompt Learning
Reference: https://arxiv.org/abs/2203.05557
Vectorized forward pass for efficiency.
Support class-specific static context (shape [num_classes, n_ctx, ctx_dim]).
"""
import os
import torch
import torch.nn as nn
import clip
from typing import List, Optional


class MetaNet(nn.Module):
    """轻量级元网络，生成实例条件偏置，最后一层小初始化"""
    def __init__(self, vis_dim: int, hidden_dim: int, ctx_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vis_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, ctx_dim)
        )
        # 对最后一层进行小权重初始化，使初始输出接近 0
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class CoCoOpCLIP(nn.Module):
    """
    CoCoOp: 动态提示学习 (向量化实现)
    提示格式: [SoT] [V1(x)] [V2(x)] ... [VM(x)] [CLASS] [EoT]
    静态上下文为类别特定: shape [num_classes, n_ctx, ctx_dim]
    动态偏置对所有类别共享: shape [B, 1, ctx_dim] 广播到所有上下文位置和类别
    """

    def __init__(
            self,
            model_name: str = "ViT-B/32",
            class_names: List[str] = None,
            n_ctx: int = 8,
            ctx_init: str = "",
            meta_net_hidden_dim: int = 128,
            device: str = "cuda",
            clip_model_path: Optional[str] = None
    ):
        super().__init__()
        self.device = device
        self.class_names = class_names
        self.n_ctx = n_ctx
        self.num_classes = len(class_names)

        # 1. 加载 CLIP 模型
        if clip_model_path and os.path.exists(clip_model_path):
            print(f"Loading local CLIP model from: {clip_model_path}")
            self.clip_model, _ = clip.load(model_name, device="cpu")
            checkpoint = torch.load(clip_model_path, map_location="cpu", weights_only=False)
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                self.clip_model.load_state_dict(checkpoint['state_dict'])
            elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.clip_model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.clip_model = checkpoint
        else:
            print(f"Loading original CLIP model: {model_name}")
            self.clip_model, _ = clip.load(model_name, device=device)

        self.clip_model = self.clip_model.to(device)
        # 冻结 CLIP 全部参数
        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.dtype = self.clip_model.dtype
        self.ctx_dim = self.clip_model.ln_final.weight.shape[0]      # 文本特征维度
        self.vis_dim = self.clip_model.visual.output_dim            # 图像特征维度

        # 2. 初始化静态上下文向量 (类别特定)
        if ctx_init:
            # 注意：ctx_init 将用于初始化所有类别共享的基础文本？不，这里我们仍采用随机初始化或从 CoOp 加载
            # 为了简单，不使用文本初始化，直接随机
            print(f"ctx_init provided but not used for class-specific context; using random init")
            ctx_vectors = torch.empty(self.num_classes, n_ctx, self.ctx_dim, dtype=self.dtype, device=device)
            nn.init.normal_(ctx_vectors, std=0.02)
        else:
            ctx_vectors = torch.empty(self.num_classes, n_ctx, self.ctx_dim, dtype=self.dtype, device=device)
            nn.init.normal_(ctx_vectors, std=0.02)
            print(f"Class-specific context randomly initialized")
        self.ctx = nn.Parameter(ctx_vectors)          # 可学习的静态上下文 [num_classes, n_ctx, ctx_dim]

        # 3. 元网络：生成条件偏置 π(x)（共享偏置，加到所有类别的所有上下文位置）
        self.meta_net = MetaNet(
            vis_dim=self.vis_dim,
            hidden_dim=meta_net_hidden_dim,
            ctx_dim=self.ctx_dim
        ).to(device).to(self.dtype)

        # 4. 准备类 token 前缀和后缀
        self._prepare_class_tokens()

        print(f"CoCoOp initialized with {n_ctx} context tokens (class-specific context)")
        print(f"MetaNet hidden dim: {meta_net_hidden_dim}")
        print(f"Learnable parameters: {sum(p.numel() for p in self.parameters() if p.requires_grad)}")

    def _prepare_class_tokens(self):
        """提取 SoT 和 类 token + EoT 的嵌入，固定不变"""
        prompts = [f"a photo of a driver {name}" for name in self.class_names]
        prompts_tokens = clip.tokenize(prompts).to(self.device)
        with torch.no_grad():
            embedding = self.clip_model.token_embedding(prompts_tokens).type(self.dtype)

        # token_prefix: [num_classes, 1, ctx_dim]  (SoT)
        # token_suffix: [num_classes, suffix_len, ctx_dim] (class tokens + EoT)
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + self.n_ctx:, :])

    def _encode_text(self, prompts):
        """
        编码文本提示，返回归一化特征
        prompts: [batch, seq_len, ctx_dim]  (batch 可以是 batch*num_classes)
        返回: [batch, feat_dim]
        """
        seq_len = prompts.shape[1]
        pos = self.clip_model.positional_embedding[:seq_len, :].type(self.dtype)
        x = prompts.to(self.dtype) + pos
        x = x.permute(1, 0, 2)                     # [seq_len, batch, dim]
        x = self.clip_model.transformer(x)
        x = x.permute(1, 0, 2)                    # [batch, seq_len, dim]
        x = self.clip_model.ln_final(x).type(self.dtype)

        # 取序列最后一个 token（EoT）
        x = x[:, -1, :]                           # [batch, dim]
        text_features = x @ self.clip_model.text_projection
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features

    def forward(self, images):
        """
        images: [batch_size, 3, H, W]
        返回 logits: [batch_size, num_classes]
        """
        batch_size = images.shape[0]

        # 1. 提取图像特征并归一化
        image_features = self.clip_model.encode_image(images)           # [B, vis_dim]
        image_features_norm = image_features / image_features.norm(dim=-1, keepdim=True)

        # 2. 通过元网络生成条件偏置 π(x)，并缩放至极小幅度 (0.001)
        bias = self.meta_net(image_features)                            # [B, ctx_dim]
        bias = bias * 0.001                                             # 缩放至与静态上下文量级相当
        bias = bias.unsqueeze(1).unsqueeze(1)                           # [B, 1, 1, ctx_dim]  广播到类别和上下文位置

        # 3. 动态上下文: V_i,c(x) = V_i,c + π(x)   (V_i,c 是第i个类别的第c个上下文token)
        ctx_base = self.ctx.unsqueeze(0)                                # [1, num_classes, n_ctx, ctx_dim]
        ctx_dynamic = ctx_base + bias                                   # [B, num_classes, n_ctx, ctx_dim]

        # 4. 向量化构造所有样本的提示
        prefix = self.token_prefix.unsqueeze(0).expand(batch_size, -1, -1, -1)   # [B, C, 1, ctx_dim]
        suffix = self.token_suffix.unsqueeze(0).expand(batch_size, -1, -1, -1)   # [B, C, Ls, ctx_dim]

        prompts = torch.cat([prefix, ctx_dynamic, suffix], dim=2)        # [B, C, seq_len, ctx_dim]

        # 5. 合并 batch 和 class 维度，一次性编码文本
        B, C, L, D = prompts.shape
        prompts_flat = prompts.view(B * C, L, D)                        # [B*C, seq_len, ctx_dim]
        text_features = self._encode_text(prompts_flat)                 # [B*C, feat_dim]
        text_features = text_features.view(B, C, -1)                    # [B, C, feat_dim]

        # 6. 计算相似度（使用修正后的 logit_scale=10.0）
        logits = 10.0 * torch.bmm(image_features_norm.unsqueeze(1), text_features.permute(0, 2, 1)).squeeze(1)
        return logits

    def predict(self, images):
        """返回预测类别和概率"""
        with torch.no_grad():
            logits = self.forward(images)
            probs = logits.softmax(dim=-1)
            preds = logits.argmax(dim=-1)
        return preds, probs


def test_model():
    """简单测试向量化版本"""
    class_names = ["safe", "text right", "phone left"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CoCoOpCLIP(
        model_name="ViT-B/32",
        class_names=class_names,
        n_ctx=8,
        meta_net_hidden_dim=128,
        device=device
    )
    dummy = torch.randn(4, 3, 224, 224).to(device)
    logits = model(dummy)
    print(f"Logits shape: {logits.shape} (expected [4, 3])")
    loss = nn.CrossEntropyLoss()(logits, torch.tensor([0, 1, 2, 0]).to(device))
    loss.backward()
    print("Gradient test passed." if model.ctx.grad is not None else "Gradient test failed.")


if __name__ == "__main__":
    test_model()