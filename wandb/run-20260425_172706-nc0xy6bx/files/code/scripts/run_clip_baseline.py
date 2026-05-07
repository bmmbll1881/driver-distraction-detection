"""
CLIP Zero-Shot Baseline Evaluation
"""
import os
import sys
import yaml
import torch
import random
import numpy as np
import wandb
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import CLIPZeroShot
from data import build_dataloader
from engine import evaluate_model
from engine.evaluator import evaluate_zero_shot
from utils import setup_logger


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    # Load configuration
    config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Setup
    set_seed(config['train']['seed'])
    device = config['clip']['device'] if torch.cuda.is_available() else 'cpu'
    
    # Setup logger
    log_dir = Path(config['output']['log_dir'])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger('clip_baseline', log_file=str(log_dir / 'clip_baseline.log'))
    
    logger.info("="*60)
    logger.info("CLIP Zero-Shot Baseline Evaluation")
    logger.info("="*60)
    logger.info(f"Device: {device}")
    logger.info(f"Model: {config['clip']['model_name']}")
    
    # Initialize wandb
    if config['wandb']['enabled']:
        run_name = f"coop-ctx{config['coop']['n_ctx']}-lr{config['coop']['learning_rate']}"
        wandb.init(
            project=config['wandb']['project'],
            entity=config['wandb']['entity'],
            name=run_name,
            config=config,
            tags=['coop', 'training'] + config['wandb']['tags'],
            mode='online',  # 直接设置为online，不读取配置
            notes=config['wandb'].get('notes', ''),
            save_code=config['wandb'].get('save_code', True)
        )
        logger.info("WandB initialized in online mode")

    # Build validation dataloader
    logger.info("\nLoading validation dataset...")
    val_root = Path(config['data']['root_dir']) / config['data']['val_dir']

    val_loader = build_dataloader(
        root_dir=str(val_root),
        class_names=config['data']['class_names'],
        batch_size=config['eval']['batch_size'],
        is_train=False,
        samples_per_class=config['data']['samples_per_class']['val'],
        num_workers=config['train']['num_workers'],
        pin_memory=config['train']['pin_memory'],
        seed=config['train']['seed']
    )

    logger.info(f"Validation samples: {len(val_loader.dataset)}")

    # Create model
    logger.info("\nCreating CLIP zero-shot model...")
    model = CLIPZeroShot(
        model_name=config['clip']['model_name'],
        class_names=config['data']['class_names'],
        prompt_template=config['prompt']['templates'][config['prompt']['template_idx']],
        device=device
    )

    # Evaluate with multiple templates
    logger.info("\nEvaluating with multiple prompt templates...")
    results = evaluate_zero_shot(
        model=model,
        dataloader=val_loader,
        device=device,
        class_names=config['data']['class_names'],
        prompt_templates=config['prompt']['templates'],
        use_wandb=config['wandb']['enabled']
    )

    # Save results
    results_dir = Path(config['output']['log_dir']) / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)

    import json
    results_file = results_dir / 'clip_baseline_results.json'

    # Convert numpy arrays to lists for JSON serialization
    json_results = {}
    for template, metrics in results.items():
        json_results[template] = {
            'accuracy': float(metrics['accuracy']),
            'f1_macro': float(metrics['f1_macro']),
            'f1_weighted': float(metrics['f1_weighted']),
            'per_class_accuracy': metrics['per_class_accuracy'].tolist()
        }

    with open(results_file, 'w') as f:
        json.dump(json_results, f, indent=2)

    logger.info(f"\nResults saved to {results_file}")

    # Finish wandb
    if config['wandb']['enabled']:
        wandb.finish()

    logger.info("\nEvaluation completed!")


if __name__ == "__main__":
    main()