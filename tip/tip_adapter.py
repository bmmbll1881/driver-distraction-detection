import torch
import torch.nn as nn
import torch.nn.functional as F
import clip

class TipAdapter(nn.Module):
    """
    Tip-Adapter: Training-free Adaption of CLIP for Few-shot Classification
    以及 Tip-Adapter-F (Fine-tuned version)
    """
    def __init__(self, clip_model, cache_keys, cache_values, alpha=1.0, beta=5.5):
        super().__init__()
        self.clip_model = clip_model
        
        # Cache Model (Key-Value Cache)
        # cache_keys: [num_shots * num_classes, feature_dim]
        # cache_values: [num_shots * num_classes, num_classes] (one-hot)
        self.register_buffer('cache_keys', F.normalize(cache_keys, dim=-1))
        self.register_buffer('cache_values', cache_values)
        
        # 超参数
        self.alpha = alpha # 残差系数
        self.beta = beta   # 锐度系数 (Scale for RBF kernel)
        
        # 可学习的残差权重 (用于 Tip-Adapter-F)
        self.adapter_weights = nn.Parameter(torch.ones(cache_keys.shape[0]))

    def forward(self, image_features, text_features):
        """
        image_features: [batch_size, feature_dim]
        text_features: [num_classes, feature_dim]
        """
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        
        # 1. 原始 CLIP 预测 (Zero-shot logits)
        logits_clip = 100. * image_features @ text_features.t()
        
        # 2. Cache Model 预测 (RBF Kernel)
        # 计算余弦相似度
        affinity = image_features @ self.cache_keys.t()
        # 应用 RBF 核: exp(-beta * (1 - affinity))
        cache_logits = torch.exp(-self.beta * (1 - affinity))
        
        # 如果是微调版本，应用权重
        # cache_logits = cache_logits * self.adapter_weights
        
        logits_cache = cache_logits @ self.cache_values
        
        # 3. 残差融合
        final_logits = logits_clip + self.alpha * logits_cache
        
        return final_logits

def build_cache_model(clip_model, train_loader, device):
    """
    构建 Tip-Adapter 所需的 Key-Value Cache
    """
    clip_model.eval()
    cache_keys = []
    cache_values = []
    
    print("Building Cache Model...")
    with torch.no_grad():
        for images, labels in train_loader:
            images = images.to(device)
            image_features = clip_model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            
            cache_keys.append(image_features)
            
            # One-hot labels
            num_classes = 10 # State Farm classes
            oh_labels = F.one_hot(labels, num_classes).float()
            cache_values.append(oh_labels)
            
    cache_keys = torch.cat(cache_keys, dim=0)
    cache_values = torch.cat(cache_values, dim=0)
    
    return cache_keys, cache_values
