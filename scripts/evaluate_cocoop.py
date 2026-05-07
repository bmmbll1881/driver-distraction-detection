import sys
import torch
import yaml
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from models.cocoop import CoCoOpCLIP   # 确保路径正确
from data import build_dataloader
from engine.evaluator import evaluate_model
from utils import setup_logger
import json


def main():
    # 加载配置
    config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    device = config['clip']['device']
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    logger = setup_logger("CoCoOp-Eval", log_file="outputs/logs/cocoop_eval.log")
    logger.info(f"Using device: {device}")

    # 加载 CoCoOp 模型（纯，不含 Tip-Adapter）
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

    # 测试集
    test_root = Path("datasets/auc.distracted.driver.dataset_v2/test")
    if not test_root.exists():
        raise FileNotFoundError(f"Test set not found: {test_root}")

    test_loader = build_dataloader(
        root_dir=str(test_root),
        class_names=config['data']['class_names'],
        batch_size=config['eval']['batch_size'],
        is_train=False,
        samples_per_class=-1,
        num_workers=config['train']['num_workers'],
        pin_memory=config['train']['pin_memory'],
        seed=config['train']['seed']
    )
    logger.info(f"Test samples: {len(test_loader.dataset)}")

    # 评估
    logger.info("Evaluating CoCoOp on test set...")
    results = evaluate_model(
        model=model,
        dataloader=test_loader,
        device=device,
        class_names=config['data']['class_names'],
        top_k=config['eval']['top_k'],
        use_wandb=False,
        split_name='test'
    )

    logger.info(f"CoCoOp Test Accuracy: {results['accuracy']:.2f}%")
    logger.info(f"Top-5: {results['top_5_accuracy']:.2f}%")
    logger.info(f"F1-macro: {results['f1_macro']:.4f}")

    # 保存结果
    results_file = Path(config['output']['results_dir']) / "cocoop_test_results.json"
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results saved to {results_file}")


if __name__ == "__main__":
    main()