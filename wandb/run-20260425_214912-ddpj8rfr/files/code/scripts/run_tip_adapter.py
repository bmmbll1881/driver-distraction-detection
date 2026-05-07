import sys
import torch
import yaml
import wandb
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from models.cocoop import CoCoOpCLIP
from models.tip_adapter import TipAdapter, build_cache_model
from data import build_dataloader
from engine.evaluator import evaluate_model
from utils import setup_logger
import clip
import torch.nn as nn


def weighted_fusion_logits(logits_cocoop, logits_cache, alpha=0.7):
    # 加权融合
    return alpha * logits_cocoop + (1 - alpha) * logits_cache


class FusionWrapper(nn.Module):
    def __init__(self, cocoop, tip, alpha, text_features):
        super().__init__()
        self.cocoop = cocoop
        self.tip = tip
        self.alpha = alpha
        self.text_features = text_features

    def forward(self, images):
        logits_cocoop = self.cocoop(images)
        logits_cache = self.tip(images, self.text_features)
        return self.alpha * logits_cocoop + (1 - self.alpha) * logits_cache


def main():
    config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    device = config['clip']['device']
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    logger = setup_logger("Tip-Adapter-Fusion", log_file="outputs/logs/tip_fusion.log")
    logger.info(f"Using device: {device}")

    use_wandb = config['wandb'].get('enabled', False)
    if use_wandb:
        run_name = f"tip_fusion-{config['cocoop']['n_ctx']}ctx"
        wandb.init(
            project=config['wandb']['project'],
            entity=config['wandb']['entity'] if config['wandb']['entity'] else None,
            name=run_name,
            config=config,
            tags=['tip_adapter', 'fusion'] + config['wandb'].get('tags', []),
            mode='online' if not config['wandb'].get('offline_mode', False) else 'offline',
            notes="Tip-Adapter fusion with CoCoOp",
            save_code=config['wandb'].get('save_code', True)
        )
        logger.info("WandB initialized")

    # 1. 加载 CoCoOp 模型
    logger.info("Loading CoCoOp model from checkpoint...")
    model = CoCoOpCLIP(
        model_name=config['clip']['model_name'],
        class_names=config['data']['class_names'],
        n_ctx=config['cocoop']['n_ctx'],
        ctx_init=config['cocoop']['ctx_init'],
        meta_net_hidden_dim=config['cocoop']['meta_net_hidden_dim'],
        device=device
    )
    ckpt_path = Path(config['output']['checkpoint_dir']) / "cocoop_best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.to(device)
    model.eval()
    logger.info("CoCoOp model loaded successfully")

    # 2. 数据加载
    train_loader = build_dataloader(
        root_dir=str(Path(config['data']['root_dir']) / config['data']['train_dir']),
        class_names=config['data']['class_names'],
        batch_size=32,
        is_train=False,
        samples_per_class=-1,
        num_workers=config['train']['num_workers'],
        pin_memory=config['train']['pin_memory'],
        seed=config['train']['seed']
    )
    val_loader = build_dataloader(
        root_dir=str(Path(config['data']['root_dir']) / config['data']['val_dir']),
        class_names=config['data']['class_names'],
        batch_size=config['eval']['batch_size'],
        is_train=False,
        samples_per_class=-1,
        num_workers=config['train']['num_workers'],
        pin_memory=config['train']['pin_memory'],
        seed=config['train']['seed']
    )
    logger.info(f"Training samples for cache: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")

    # 3. 构建缓存 
    cache_keys, cache_values = build_cache_model(
        model, train_loader, device,
        num_classes=len(config['data']['class_names']),
        max_samples_per_class=300  # 减少噪声，涨点关键
    )

    # beta 
    tip_adapter = TipAdapter(model.clip_model, cache_keys, cache_values, beta=3.5)
    tip_adapter.to(device)
    tip_adapter.eval()

    # 4. 文本特征
    class_names = config['data']['class_names']
    template = "a photo of a driver {}"
    prompts = [template.format(c) for c in class_names]
    text_tokens = clip.tokenize(prompts).to(device)
    with torch.no_grad():
        text_features = model.clip_model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    # 5. 搜索 alpha 
    alphas = [0.40, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
    best_alpha = alphas[0]
    best_acc = 0.0
    alpha_results = {}

    logger.info("Searching best alpha on validation set...")
    with torch.no_grad():
        for alpha in alphas:
            correct = 0
            total = 0
            for images, labels, _ in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                logits_cocoop = model(images)
                logits_cache = tip_adapter(images, text_features)
                fused = weighted_fusion_logits(logits_cocoop, logits_cache, alpha)
                preds = fused.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
            acc = 100.0 * correct / total
            logger.info(f"Alpha={alpha}, Validation Accuracy: {acc:.2f}%")
            alpha_results[alpha] = acc
            if use_wandb:
                wandb.log({"alpha": alpha, "val_accuracy": acc})
            if acc > best_acc:
                best_acc = acc
                best_alpha = alpha

    logger.info(f"Best alpha: {best_alpha}, Best validation accuracy: {best_acc:.2f}%")
    if use_wandb:
        wandb.log({"best_alpha": best_alpha, "best_val_accuracy": best_acc})

    # 6. 最终评估
    fusion_model = FusionWrapper(model, tip_adapter, best_alpha, text_features).to(device)
    final_results = evaluate_model(
        model=fusion_model,
        dataloader=val_loader,
        device=device,
        class_names=class_names,
        top_k=config['eval']['top_k'],
        use_wandb=use_wandb,
        split_name='val'
    )
    logger.info(f"Final Fusion Validation Accuracy: {final_results['accuracy']:.2f}%")
    logger.info(f"Top-5: {final_results['top_5_accuracy']:.2f}%")

    if use_wandb:
        wandb.log({
            "final_val_accuracy": final_results['accuracy'],
            "final_top5_accuracy": final_results['top_5_accuracy'],
            "final_f1_macro": final_results['f1_macro']
        })
        wandb.finish()


if __name__ == "__main__":
    main()