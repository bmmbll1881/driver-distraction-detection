"""
Train CoCoOp (Conditional Context Optimization) Model
"""
import os
import sys
import yaml
import torch
import torch.nn as nn
import random
import numpy as np
import wandb
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import CoCoOpCLIP
from data import build_dataloader
from engine import train_epoch, validate
from engine.trainer import save_checkpoint, load_checkpoint
from engine.evaluator import evaluate_model
from utils import setup_logger


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_optimizer(model, config):
    """Build optimizer"""
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config['cocoop']['learning_rate'],
        momentum=config['cocoop']['momentum'],
        weight_decay=config['cocoop']['weight_decay']
    )
    return optimizer


def build_scheduler(optimizer, config, num_batches):
    """Build learning rate scheduler with warmup"""
    warmup_steps = config['cocoop']['warmup_epochs'] * num_batches
    total_steps = config['cocoop']['epochs'] * num_batches

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        else:
            return 0.5 * (1 + np.cos(np.pi * (step - warmup_steps) / (total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return scheduler


def main():
    # Load configuration
    config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Setup
    set_seed(config['train']['seed'])
    device = config['clip']['device'] if torch.cuda.is_available() else 'cpu'

    # Setup logger
    log_dir = Path(config['output']['log_dir'])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger('cocoop_training', log_file=str(log_dir / 'cocoop_training.log'))

    logger.info("=" * 60)
    logger.info("CoCoOp Training")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    logger.info(f"Model: {config['clip']['model_name']}")
    logger.info(f"Context length: {config['cocoop']['n_ctx']}")
    logger.info(f"Meta-Net hidden dim: {config['cocoop']['meta_net_hidden_dim']}")
    logger.info(f"Learning rate: {config['cocoop']['learning_rate']}")
    logger.info(f"Epochs: {config['cocoop']['epochs']}")
    logger.info(f"Batch size: {config['cocoop']['batch_size']}")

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

    # Build dataloaders
    logger.info("\nLoading datasets...")
    train_root = Path(config['data']['root_dir']) / config['data']['train_dir']
    val_root = Path(config['data']['root_dir']) / config['data']['val_dir']

    train_loader = build_dataloader(
        root_dir=str(train_root),
        class_names=config['data']['class_names'],
        batch_size=config['cocoop']['batch_size'],
        is_train=True,
        samples_per_class=config['data']['samples_per_class']['train'],
        num_workers=config['train']['num_workers'],
        pin_memory=config['train']['pin_memory'],
        seed=config['train']['seed']
    )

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

    logger.info(f"Training samples: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")

    # Create model
    logger.info("\nCreating CoCoOp model...")
    model = CoCoOpCLIP(
        model_name=config['clip']['model_name'],
        class_names=config['data']['class_names'],
        n_ctx=config['cocoop']['n_ctx'],
        ctx_init=config['cocoop']['ctx_init'],
        meta_net_hidden_dim=config['cocoop']['meta_net_hidden_dim'],
        device=device
    )

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Optimizer and scheduler
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config, len(train_loader))

    # Training loop
    logger.info("\nStarting training...")
    best_acc = 0.0
    checkpoint_dir = Path(config['output']['checkpoint_dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config['cocoop']['epochs'] + 1):
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Epoch {epoch}/{config['cocoop']['epochs']}")
        logger.info(f"{'=' * 60}")

        # Train
        train_metrics = train_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            print_freq=config['train']['print_freq'],
            use_wandb=config['wandb']['enabled'],
            log_interval=config['wandb'].get('log_interval', 10)  # 传递日志间隔
        )

        logger.info(f"Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.2f}%")

        # Update learning rate
        for _ in range(len(train_loader)):
            scheduler.step()

        # Validate
        if epoch % config['train']['eval_freq'] == 0:
            val_metrics = validate(
                model=model,
                dataloader=val_loader,
                criterion=criterion,
                device=device,
                epoch=epoch,
                top_k=config['eval']['top_k'],
                use_wandb=config['wandb']['enabled']
            )

            logger.info(f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.2f}%")

            # Save best model
            if val_metrics['accuracy'] > best_acc:
                best_acc = val_metrics['accuracy']
                save_path = checkpoint_dir / 'cocoop_best.pth'
                save_checkpoint(model, optimizer, epoch, val_metrics, str(save_path))
                logger.info(f"New best model saved! Accuracy: {best_acc:.2f}%")

                if config['wandb']['enabled']:
                    wandb.run.summary['best_val_acc'] = best_acc

        # Save checkpoint periodically
        if epoch % config['train']['save_freq'] == 0:
            save_path = checkpoint_dir / f'cocoop_epoch_{epoch}.pth'
            save_checkpoint(model, optimizer, epoch, train_metrics, str(save_path))

    # Final evaluation on validation set
    logger.info("\n" + "=" * 60)
    logger.info("Final Evaluation")
    logger.info("=" * 60)

    # Load best model
    best_checkpoint = checkpoint_dir / 'cocoop_best.pth'
    if best_checkpoint.exists():
        load_checkpoint(model, None, str(best_checkpoint), device)

    final_results = evaluate_model(
        model=model,
        dataloader=val_loader,
        device=device,
        class_names=config['data']['class_names'],
        top_k=config['eval']['top_k'],
        use_wandb=config['wandb']['enabled'],
        split_name='val'
    )

    logger.info(f"\nFinal Validation Accuracy: {final_results['accuracy']:.2f}%")
    logger.info(f"Best Validation Accuracy: {best_acc:.2f}%")

    # Finish wandb
    if config['wandb']['enabled']:
        wandb.finish()

    logger.info("\nTraining completed!")


if __name__ == "__main__":
    main()