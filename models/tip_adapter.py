import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

class TipAdapter(nn.Module):
    """
    与 CoCoOp 融合
    """
    def __init__(self, clip_model, cache_keys, cache_values, alpha=0.8, beta=5.5):
        super().__init__()
        self.clip_model = clip_model
        self.alpha = alpha
        self.beta = beta

        dtype = self.clip_model.dtype
        self.register_buffer('cache_keys', F.normalize(cache_keys.to(dtype), dim=-1))
        self.register_buffer('cache_values', cache_values.to(dtype))

    @torch.no_grad()
    def get_cache_logits(self, images):
        image_feats = self.clip_model.encode_image(images)
        image_feats = image_feats.to(self.cache_keys.dtype)
        image_feats = F.normalize(image_feats, dim=-1)

        affinity = image_feats @ self.cache_keys.t()
        cache_weights = torch.exp(-self.beta * (1 - affinity))
        cache_logits = (cache_weights @ self.cache_values)
        return cache_logits

    def forward(self, images, text_features=None):
        cache_logits = self.get_cache_logits(images)
        return cache_logits

def build_cache_model(
    cocoop_model,
    train_loader,
    device,
    num_classes=10,
    max_samples_per_class=None
):
    clip_model = cocoop_model.clip_model
    clip_model.eval()
    dtype = clip_model.dtype

    class_counts = torch.zeros(num_classes, dtype=torch.long, device=device)
    cache_keys = []
    cache_values = []

    print("Building cache model from training set...")
    with torch.no_grad():
        for batch in tqdm(train_loader, desc="Extracting features"):
            if len(batch) == 2:
                images, labels = batch
            else:
                images, labels, _ = batch

            images = images.to(device)
            labels = labels.to(device)

            if max_samples_per_class is not None:
                keep_mask = torch.zeros_like(labels, dtype=torch.bool)
                for c in range(num_classes):
                    c_mask = (labels == c)
                    if not c_mask.any():
                        continue
                    need = max_samples_per_class - class_counts[c]
                    if need <= 0:
                        continue
                    valid_idx = torch.where(c_mask)[0][:need]
                    keep_mask[valid_idx] = True
                    class_counts[c] += len(valid_idx)

                if not keep_mask.any():
                    continue
                images = images[keep_mask]
                labels = labels[keep_mask]

            feats = clip_model.encode_image(images)
            feats = feats.to(dtype)
            feats = F.normalize(feats, dim=-1)
            cache_keys.append(feats)

            oh = F.one_hot(labels, num_classes).float().to(dtype)
            cache_values.append(oh)

    cache_keys = torch.cat(cache_keys, dim=0)
    cache_values = torch.cat(cache_values, dim=0)
    print(f"Cache built: {cache_keys.shape[0]} samples, feature dim {cache_keys.shape[1]}")
    return cache_keys, cache_values