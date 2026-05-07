import sys
import torch
import yaml
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from models import CoOpCLIP
from data import build_dataloader
from engine.evaluator import evaluate_model
from utils import setup_logger
import json

def main():
    # 1. 加载配置
    config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    device = config['clip']['device']
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    logger = setup_logger("Test-CoOp", log_file="outputs/logs/test_coop.log")
    logger.info(f"Using device: {device}")

    # 2. 初始化 CoOp 模型
    # 关键点: class_specific_context=False
    logger.info("Loading CoOp model structure...")
    model = CoOpCLIP(
        model_name=config['clip']['model_name'],
        class_names=config['data']['class_names'],
        n_ctx=config['coop']['n_ctx'],
        ctx_init=config['coop']['ctx_init'],
        class_specific_context=False, # CoOp 模式
        device=device
    )

    # 3. 加载检查点
    ckpt_path = Path(config['output']['checkpoint_dir']) / "coop_best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"CoOp Checkpoint not found: {ckpt_path}")
    
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.to(device)
    model.eval()
    logger.info("CoOp model loaded successfully")

    # 4. 加载测试集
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
        pin_memory=config['train']['pin_memory']
    )
    logger.info(f"Test samples: {len(test_loader.dataset)}")

    # 5. 评估
    logger.info("Running CoOp evaluation...")
    results = evaluate_model(
        model=model,
        dataloader=test_loader,
        device=device,
        class_names=config['data']['class_names'],
        top_k=config['eval']['top_k'],
        use_wandb=False,
        split_name='test_coop'
    )

    # 6. 输出结果
    logger.info(f"CoOp Test Accuracy: {results['accuracy']:.2f}%")
    logger.info(f"Test Top-5: {results['top_5_accuracy']:.2f}%")
    logger.info(f"Test F1-macro: {results['f1_macro']:.4f}")

    # 7. 保存结果
    results_file = Path(config['output']['results_dir']) / "coop_results.json"
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results saved to {results_file}")

if __name__ == "__main__":
    main()