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
import json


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
    # 加载配置
    config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    device = config['clip']['device']
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    logger = setup_logger("Test-Evaluation", log_file="outputs/logs/test_eval.log")
    logger.info(f"Using device: {device}")

    # wandb 初始化
    use_wandb = config['wandb'].get('enabled', False)
    if use_wandb:
        run_name = f"test_fusion-{config['cocoop']['n_ctx']}ctx"
        wandb.init(
            project=config['wandb']['project'],
            entity=config['wandb']['entity'] if config['wandb']['entity'] else None,
            name=run_name,
            config=config,
            tags=['tip_adapter', 'fusion', 'test'] + config['wandb'].get('tags', []),
            mode='online' if not config['wandb'].get('offline_mode', False) else 'offline',
            notes="Test set evaluation with CoCoOp + Tip-Adapter fusion",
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

    # 2. 构建 Tip-Adapter 缓存（使用训练集）
    logger.info("Building Tip-Adapter cache from training set...")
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
    cache_keys, cache_values = build_cache_model(
        model, train_loader, device,
        num_classes=len(config['data']['class_names']),
        max_samples_per_class=300   
    )
    tip_adapter = TipAdapter(model.clip_model, cache_keys, cache_values, beta=3.5)
    tip_adapter.to(device)
    tip_adapter.eval()
    logger.info("Tip-Adapter cache built")

    # 3. 文本特征
    class_names = config['data']['class_names']
    template = "a photo of a driver {}"
    prompts = [template.format(c) for c in class_names]
    text_tokens = clip.tokenize(prompts).to(device)
    with torch.no_grad():
        text_features = model.clip_model.encode_text(text_tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    # 4. 加载测试集（AUCDD-V2 test）
    test_root = Path("datasets/auc.distracted.driver.dataset_v2/test")
    if not test_root.exists():
        raise FileNotFoundError(f"Test set not found: {test_root}")

    test_loader = build_dataloader(
        root_dir=str(test_root),
        class_names=class_names,
        batch_size=config['eval']['batch_size'],
        is_train=False,
        samples_per_class=-1,
        num_workers=config['train']['num_workers'],
        pin_memory=config['train']['pin_memory'],
        seed=config['train']['seed']
    )
    logger.info(f"Test samples: {len(test_loader.dataset)}")

    # 5. 使用验证集上搜索到的最佳 alpha
    best_alpha = 0.85   
    fusion_model = FusionWrapper(model, tip_adapter, best_alpha, text_features).to(device)

    # 6. 在测试集上评估
    logger.info("Evaluating on test set...")
    test_results = evaluate_model(
        model=fusion_model,
        dataloader=test_loader,
        device=device,
        class_names=class_names,
        top_k=config['eval']['top_k'],
        use_wandb=use_wandb,
        split_name='test'
    )

    logger.info(f"Test Accuracy: {test_results['accuracy']:.2f}%")
    logger.info(f"Test Top-5: {test_results['top_5_accuracy']:.2f}%")
    logger.info(f"Test F1-macro: {test_results['f1_macro']:.4f}")

    # 记录到 wandb（如果启用）
    if use_wandb:
        wandb.log({
            "test_accuracy": test_results['accuracy'],
            "test_top5_accuracy": test_results['top_5_accuracy'],
            "test_f1_macro": test_results['f1_macro']
        })
        wandb.finish()

    # 保存结果到 JSON
    results_file = Path(config['output']['results_dir']) / "test_results.json"
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, 'w') as f:
        json.dump(test_results, f, indent=2, default=str)
    logger.info(f"Test results saved to {results_file}")


if __name__ == "__main__":
    main()