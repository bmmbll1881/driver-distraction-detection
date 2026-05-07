"""
Train CoOp (Context Optimization) Model
"""
import math
import os
import sys
import datetime
import yaml
import torch
import torch.nn as nn
import random
import numpy as np
import wandb
from pathlib import Path
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import CoOpCLIP
from data import build_dataloader
from engine import train_epoch, validate
from engine.trainer import save_checkpoint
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


def build_optimizer(model, config, logger=None):
    """使用AdamW优化器 - 适合CoOp训练"""
    # 只优化上下文参数
    if hasattr(model, 'ctx'):
        params = [{'params': model.ctx}]
        if logger:
            logger.info(f"Optimizing context parameters: {model.ctx.shape}")
    else:
        params = model.parameters()
        if logger:
            logger.warning("No 'ctx' parameter found, optimizing all parameters")

    # 使用更稳定的优化器参数
    optimizer = torch.optim.AdamW(
        params,
        lr=config['coop']['learning_rate'],
        weight_decay=config['coop']['weight_decay'],
        betas=(0.9, 0.98),  # 更稳定的beta参数
        eps=1e-6  # 更小的epsilon防止数值问题
    )

    if logger:
        logger.info(f"Optimizer: AdamW, lr={config['coop']['learning_rate']}, "
                    f"weight_decay={config['coop']['weight_decay']}")

    return optimizer


def build_scheduler(optimizer, config, num_batches, logger=None, start_epoch=1):
    """构建学习率调度器 - 支持从指定epoch开始"""
    warmup_epochs = config['coop'].get('warmup_epochs', 10)
    total_epochs = config['coop']['epochs']

    if logger:
        logger.info(f"Total epochs: {total_epochs}")
        logger.info(f"Warmup epochs: {warmup_epochs}")
        logger.info(f"Starting from epoch: {start_epoch}")
        logger.info("Using fixed learning rate during warmup, then cosine annealing")

    def lr_lambda(epoch):
        # 调整epoch编号（从start_epoch开始）
        current_epoch = epoch + start_epoch - 1

        # 使用固定学习率进行warmup
        if current_epoch <= warmup_epochs:
            return 1.0  # 固定学习率
        else:
            # 余弦退火阶段
            progress = (current_epoch - warmup_epochs) / (total_epochs - warmup_epochs)
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    return scheduler


def load_checkpoint_safe(model, checkpoint_path, device, logger):
    """安全地加载检查点，支持恢复训练"""
    try:
        if not Path(checkpoint_path).exists():
            logger.warning(f"Checkpoint file not found: {checkpoint_path}")
            return None, 1, 0.0

        checkpoint = torch.load(checkpoint_path, map_location=device)

        if 'model_state_dict' not in checkpoint:
            logger.warning("Checkpoint does not contain model_state_dict")
            return None, 1, 0.0

        # 检查上下文参数是否匹配
        if 'ctx' in checkpoint['model_state_dict'] and hasattr(model, 'ctx'):
            checkpoint_ctx_shape = checkpoint['model_state_dict']['ctx'].shape
            current_ctx_shape = model.ctx.shape

            if checkpoint_ctx_shape != current_ctx_shape:
                logger.warning(f"Context shape mismatch. Checkpoint: {checkpoint_ctx_shape}, "
                               f"Current: {current_ctx_shape}")
                return None, 1, 0.0

        # 加载模型参数
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)

        # 获取训练状态
        start_epoch = checkpoint.get('epoch', 1) + 1
        best_acc = checkpoint.get('metrics', {}).get('accuracy', 0.0)

        logger.info(f" Successfully loaded checkpoint from {checkpoint_path}")
        logger.info(f"  Previous training stopped at epoch {checkpoint.get('epoch', 1)}")
        logger.info(f"  Previous best accuracy: {best_acc:.2f}%")
        logger.info(f"  Resuming training from epoch {start_epoch}")

        return checkpoint, start_epoch, best_acc

    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}")
        return None, 1, 0.0


def train_epoch_simple(model, dataloader, criterion, optimizer, device, epoch, grad_clip, logger=None):
    """简化的训练epoch函数，每个epoch只输出一次"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    nan_batch_count = 0

    for batch_idx, batch in enumerate(dataloader):
        if len(batch) == 2:
            images, labels = batch
        elif len(batch) == 3:
            images, labels, _ = batch

        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)

        # 检查loss是否为nan
        if torch.isnan(loss) or torch.isinf(loss):
            nan_batch_count += 1
            continue

        loss.backward()

        # 梯度裁剪
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += loss.item()
        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    if nan_batch_count > 0 and logger:
        logger.warning(f"Epoch {epoch}: Skipped {nan_batch_count} batches due to NaN/Inf loss")

    effective_batches = len(dataloader) - nan_batch_count
    if effective_batches > 0:
        avg_loss = total_loss / effective_batches
    else:
        avg_loss = float('nan')

    accuracy = 100. * correct / total if total > 0 else 0

    return {'loss': avg_loss, 'accuracy': accuracy, 'nan_batches': nan_batch_count}


def ask_wandb_choice():
    """询问是否使用wandb"""
    while True:
        choice = input("是否使用wandb记录训练过程？ (y/n): ").strip().lower()
        if choice in ['y', 'yes']:
            return True
        elif choice in ['n', 'no']:
            return False
        else:
            print("请输入 'y' 或 'n'")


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
    logger = setup_logger('coop_training', log_file=str(log_dir / 'coop_training.log'))

    logger.info("=" * 60)
    logger.info("CoOp Training")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    logger.info(f"Model: {config['clip']['model_name']}")
    logger.info(f"Context length: {config['coop']['n_ctx']}")
    logger.info(f"Learning rate: {config['coop']['learning_rate']}")
    logger.info(f"Epochs: {config['coop']['epochs']}")
    logger.info(f"Batch size: {config['coop']['batch_size']}")
    logger.info(f"Resume training: {config['model'].get('resume_training', False)}")

    # 询问用户是否使用wandb
    use_wandb = False
    if config['wandb']['enabled']:
        print("\n" + "=" * 60)
        print("wandb配置检测")
        print("=" * 60)
        use_wandb = ask_wandb_choice()

        if use_wandb:
            run_name = f"coop-ctx{config['coop']['n_ctx']}-lr{config['coop']['learning_rate']}"
            wandb.init(
                project=config['wandb']['project'],
                entity=config['wandb']['entity'] if config['wandb']['entity'] else None,
                name=run_name,
                config=config,
                tags=['coop', 'training'] + config['wandb']['tags'],
                mode='online',
                notes=config['wandb'].get('notes', ''),
                save_code=config['wandb'].get('save_code', True)
            )
            logger.info("WandB initialized")
        else:
            logger.info("WandB disabled by user choice")
            # 将config中的wandb enabled设置为False，避免其他地方误用
            config['wandb']['enabled'] = False
    else:
        logger.info("WandB disabled in config")

    # Build dataloaders
    logger.info("\nLoading datasets...")
    train_root = Path(config['data']['root_dir']) / config['data']['train_dir']
    val_root = Path(config['data']['root_dir']) / config['data']['val_dir']

    train_loader = build_dataloader(
        root_dir=str(train_root),
        class_names=config['data']['class_names'],
        batch_size=config['coop']['batch_size'],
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
    logger.info("\nCreating CoOp model...")
    model = CoOpCLIP(
        model_name=config['clip']['model_name'],
        class_names=config['data']['class_names'],
        n_ctx=config['coop']['n_ctx'],
        ctx_init=config['coop']['ctx_init'],
        class_specific_context=config['coop']['class_specific_context'],
        device=device
    )

    # -------------------- 新增：加载全局最佳模型准确率 --------------------
    checkpoint_dir = Path(config['output']['checkpoint_dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = checkpoint_dir / 'coop_best.pth'
    global_best_acc = 0.0
    if best_model_path.exists():
        try:
            best_checkpoint = torch.load(best_model_path, map_location=device)
            if 'metrics' in best_checkpoint and 'accuracy' in best_checkpoint['metrics']:
                global_best_acc = best_checkpoint['metrics']['accuracy']
                logger.info(f"Found existing best model with accuracy: {global_best_acc:.2f}%")
            else:
                logger.warning("Existing best model file found but no accuracy metric, using global_best_acc=0.0")
        except Exception as e:
            logger.warning(f"Failed to load existing best model: {e}, using global_best_acc=0.0")
    else:
        logger.info("No existing best model found, starting with global_best_acc=0.0")

    # 尝试加载检查点以恢复训练
    start_epoch = 1
    best_acc = global_best_acc  # 当前训练中的最佳准确率，初始化为全局最佳
    checkpoint = None

    if config['model'].get('resume_training', False) and 'checkpoint_path' in config['model']:
        checkpoint_path = config['model']['checkpoint_path']
        logger.info(f"\nAttempting to resume training from: {checkpoint_path}")
        checkpoint, start_epoch, best_acc = load_checkpoint_safe(model, checkpoint_path, device, logger)

        if checkpoint is None:
            logger.info("Starting fresh training...")
            start_epoch = 1
            best_acc = global_best_acc
        else:
            # 将恢复的最佳准确率与全局最佳比较，取较大值作为当前训练中的最佳
            best_acc = max(best_acc, global_best_acc)
            logger.info(f"After merging, current best accuracy: {best_acc:.2f}%")
    else:
        logger.info("\nStarting fresh training...")
        best_acc = global_best_acc

    logger.info(f"Model created with {config['coop']['n_ctx']} context tokens")
    if hasattr(model, 'ctx'):
        logger.info(f"Context shape: {model.ctx.shape}")
    logger.info(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Optimizer and scheduler
    optimizer = build_optimizer(model, config, logger)

    # 如果从检查点恢复，也恢复优化器状态
    if checkpoint is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logger.info("Optimizer state restored from checkpoint")

    scheduler = build_scheduler(optimizer, config, len(train_loader), logger, start_epoch=start_epoch)

    # 训练循环
    logger.info("\n" + "=" * 60)
    logger.info("Starting Training")
    logger.info("=" * 60)

    # 早停参数
    patience = config['train'].get('patience', 20)
    no_improve_count = 0
    best_val_acc = best_acc  # 用于早停判断的最佳准确率（本次训练过程中达到的最高值）

    # 梯度裁剪
    grad_clip = config['train'].get('grad_clip', 0.5)
    logger.info(f"Gradient clipping: {grad_clip}")

    # 训练历史
    training_history = {
        'epochs': [],
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'learning_rates': []
    }

    # 训练循环
    for epoch in range(start_epoch, config['coop']['epochs'] + 1):
        logger.info(f"\n{'=' * 40}")
        logger.info(f"Epoch {epoch}/{config['coop']['epochs']}")
        logger.info(f"{'=' * 40}")

        # 记录当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"Learning rate: {current_lr:.6f}")

        # 显示调度器状态
        if epoch <= config['coop'].get('warmup_epochs', 10):
            logger.info("Warmup phase: Fixed learning rate")
        else:
            logger.info("Cosine annealing phase")

        # Train - 使用简化的训练函数，每个epoch输出一次
        train_metrics = train_epoch_simple(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            grad_clip=grad_clip,
            logger=logger
        )

        logger.info(f"Train Loss: {train_metrics['loss']:.4f}, "
                    f"Train Acc: {train_metrics['accuracy']:.2f}%")

        if train_metrics.get('nan_batches', 0) > 0:
            logger.warning(f"Skipped {train_metrics['nan_batches']} batches due to NaN/Inf loss")

        # 检查训练损失是否正常
        if torch.isnan(torch.tensor(train_metrics['loss'])):
            logger.error("[ERROR] Training loss is NaN! Reducing learning rate.")
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.5
            logger.info(f"Learning rate reduced to {optimizer.param_groups[0]['lr']:.6f}")

        # 更新学习率调度器
        scheduler.step()

        # Validate
        if epoch % config['train']['eval_freq'] == 0 or epoch == start_epoch:
            # 确保top_k是单个整数
            if isinstance(config['eval']['top_k'], list):
                top_k_value = config['eval']['top_k'][0]
            else:
                top_k_value = config['eval']['top_k']

            val_metrics = validate(
                model=model,
                dataloader=val_loader,
                criterion=criterion,
                device=device,
                epoch=epoch,
                top_k=top_k_value,
                use_wandb=use_wandb
            )

            val_acc = val_metrics['accuracy']
            logger.info(f"Val Loss: {val_metrics['loss']:.4f}, "
                        f"Val Acc: {val_acc:.2f}%")

            # 早停检查：基于本次训练过程中达到的最高准确率（best_val_acc）
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                no_improve_count = 0
                logger.info("[SUCCESS] New best validation accuracy for this training session")
            else:
                no_improve_count += 1
                logger.info(f"No improvement for {no_improve_count} epochs "
                            f"(best in this session: {best_val_acc:.2f}%)")

            # 过拟合检查
            train_acc = train_metrics['accuracy']
            if train_acc > 80 and val_acc < 50:
                logger.warning("[WARNING] Possible overfitting: high train acc but low val acc")

            # -------------------- 保存最佳模型时与全局最佳比较 --------------------
            if val_acc > global_best_acc:
                global_best_acc = val_acc
                best_acc = global_best_acc  # 更新当前训练中的最佳记录（用于最终输出）
                save_path = checkpoint_dir / 'coop_best.pth'
                save_checkpoint(model, optimizer, epoch, val_metrics, str(save_path))
                logger.info(f"[SAVED] New global best model saved! Accuracy: {global_best_acc:.2f}%")

                if use_wandb:
                    wandb.run.summary['best_val_acc'] = global_best_acc

        # Save checkpoint periodically
        if epoch % config['train']['save_freq'] == 0 or epoch == config['coop']['epochs']:
            save_path = checkpoint_dir / f'coop_epoch_{epoch}.pth'
            save_checkpoint(model, optimizer, epoch, train_metrics, str(save_path))
            logger.info(f"Checkpoint saved: {save_path}")

        # 早停判断
        if no_improve_count >= patience:
            logger.info(f"[STOP] Early stopping triggered at epoch {epoch}")
            logger.info(f"No improvement for {patience} consecutive epochs")
            break

        # 更新训练历史
        training_history['epochs'].append(epoch)
        training_history['train_loss'].append(train_metrics['loss'])
        training_history['train_acc'].append(train_metrics['accuracy'])
        training_history['learning_rates'].append(current_lr)

        if epoch % config['train']['eval_freq'] == 0:
            training_history['val_loss'].append(val_metrics['loss'])
            training_history['val_acc'].append(val_metrics['accuracy'])

        # 记录到wandb
        if use_wandb:
            wandb.log({
                'epoch': epoch,
                'train/loss': train_metrics['loss'],
                'train/accuracy': train_metrics['accuracy'],
                'learning_rate': current_lr,
                'val/loss': val_metrics.get('loss', 0) if epoch % config['train']['eval_freq'] == 0 else 0,
                'val/accuracy': val_metrics.get('accuracy', 0) if epoch % config['train']['eval_freq'] == 0 else 0,
            })

    # Final evaluation on validation set
    logger.info("\n" + "=" * 60)
    logger.info("Final Evaluation")
    logger.info("=" * 60)

    # Load best model
    best_checkpoint = checkpoint_dir / 'coop_best.pth'
    if best_checkpoint.exists():
        logger.info(f"Loading best model from: {best_checkpoint}")
        try:
            checkpoint = torch.load(best_checkpoint, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            logger.info("Best model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load best checkpoint: {e}")
    else:
        logger.warning("Best checkpoint not found, using final model")

    # 确保top_k是单个整数
    if isinstance(config['eval']['top_k'], list):
        final_top_k = config['eval']['top_k'][0]
    else:
        final_top_k = config['eval']['top_k']

    final_results = evaluate_model(
        model=model,
        dataloader=val_loader,
        device=device,
        class_names=config['data']['class_names'],
        top_k=final_top_k,
        use_wandb=use_wandb,
        split_name='val'
    )

    logger.info(f"\nFinal Validation Accuracy: {final_results['accuracy']:.2f}%")
    logger.info(f"Best Validation Accuracy (global): {global_best_acc:.2f}%")

    # 保存训练总结
    summary = {
        'best_val_accuracy': global_best_acc,  # 保存全局最佳
        'final_val_accuracy': final_results['accuracy'],
        'total_epochs_trained': epoch if 'epoch' in locals() else 0,
        'start_epoch': start_epoch,
        'early_stopped': no_improve_count >= patience,
        'n_ctx': config['coop']['n_ctx'],
        'learning_rate': config['coop']['learning_rate'],
        'gradient_clip': grad_clip,
        'training_history': training_history,
        'timestamp': datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    }

    summary_path = checkpoint_dir / 'training_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"Training summary saved: {summary_path}")

    # Finish wandb
    if use_wandb:
        wandb.finish()

    logger.info("\n" + "=" * 60)
    logger.info("Training Completed!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()