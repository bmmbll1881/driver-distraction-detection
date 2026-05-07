"""
Train CoCoOp (Conditional Context Optimization) Model
Full-featured version with WandB, checkpoint resume, global best tracking, etc.
"""
import math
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

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.cocoop import CoCoOpCLIP
from data import build_dataloader
from engine.trainer import save_checkpoint
from engine.evaluator import evaluate_model
from engine import validate
from utils import setup_logger


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_optimizer(model, config, logger=None):
    """优化 ctx 和 meta_net 参数"""
    params = [
        {'params': model.ctx},
        {'params': model.meta_net.parameters()}
    ]
    optimizer = torch.optim.AdamW(
        params,
        lr=config['cocoop']['learning_rate'],
        weight_decay=config['cocoop']['weight_decay'],
        betas=(0.9, 0.98),
        eps=1e-6
    )
    if logger:
        logger.info(f"Optimizer: AdamW, lr={config['cocoop']['learning_rate']}, "
                    f"weight_decay={config['cocoop']['weight_decay']}")
    return optimizer


def build_scheduler(optimizer, config, num_batches, logger=None, start_epoch=1):
    warmup_epochs = config['cocoop'].get('warmup_epochs', 10)
    total_epochs = config['cocoop']['epochs']

    if logger:
        logger.info(f"Total epochs: {total_epochs}")
        logger.info(f"Warmup epochs: {warmup_epochs}")
        logger.info(f"Starting from epoch: {start_epoch}")
        logger.info("Using fixed learning rate during warmup, then cosine annealing")

    def lr_lambda(epoch):
        current_epoch = epoch + start_epoch - 1
        if current_epoch <= warmup_epochs:
            return 1.0
        else:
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

        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        start_epoch = checkpoint.get('epoch', 1) + 1
        best_acc = checkpoint.get('metrics', {}).get('accuracy', 0.0)

        logger.info(f"✓ Successfully loaded checkpoint from {checkpoint_path}")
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

    for batch in dataloader:
        if len(batch) == 2:
            images, labels = batch
        else:
            images, labels, _ = batch

        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)

        if torch.isnan(loss) or torch.isinf(loss):
            nan_batch_count += 1
            continue

        loss.backward()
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
    avg_loss = total_loss / effective_batches if effective_batches > 0 else float('nan')
    accuracy = 100.0 * correct / total if total > 0 else 0

    return {'loss': avg_loss, 'accuracy': accuracy, 'nan_batches': nan_batch_count}


def ask_wandb_choice():
    while True:
        choice = input("是否使用wandb记录训练过程？ (y/n): ").strip().lower()
        if choice in ['y', 'yes']:
            return True
        elif choice in ['n', 'no']:
            return False
        else:
            print("请输入 'y' 或 'n'")


def main():
    # 加载配置
    config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    set_seed(config['train']['seed'])
    device = config['clip']['device'] if torch.cuda.is_available() else 'cpu'

    # 日志
    log_dir = Path(config['output']['log_dir'])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger('cocoop_training', log_file=str(log_dir / 'cocoop_training.log'))

    logger.info("=" * 60)
    logger.info("CoCoOp Training")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    logger.info(f"Model: {config['clip']['model_name']}")
    logger.info(f"Context length: {config['cocoop']['n_ctx']}")
    logger.info(f"MetaNet hidden dim: {config['cocoop']['meta_net_hidden_dim']}")
    logger.info(f"Learning rate: {config['cocoop']['learning_rate']}")
    logger.info(f"Epochs: {config['cocoop']['epochs']}")
    logger.info(f"Batch size: {config['cocoop']['batch_size']}")
    logger.info(f"Resume training: {config['model'].get('resume_training', False)}")
    # [修改] 打印新增的 load_weights_only 标志
    logger.info(f"Load weights only: {config['model'].get('load_weights_only', False)}")

    # 询问用户是否使用wandb
    use_wandb = False
    if config['wandb']['enabled']:
        print("\n" + "=" * 60)
        print("wandb配置检测")
        print("=" * 60)
        use_wandb = ask_wandb_choice()

        if use_wandb:
            run_name = f"cocoop-ctx{config['cocoop']['n_ctx']}-lr{config['cocoop']['learning_rate']}"
            wandb.init(
                project=config['wandb']['project'],
                entity=config['wandb']['entity'] if config['wandb']['entity'] else None,
                name=run_name,
                config=config,
                tags=['cocoop', 'training'] + config['wandb']['tags'],
                mode='online',
                notes=config['wandb'].get('notes', ''),
                save_code=config['wandb'].get('save_code', True)
            )
            logger.info("WandB initialized")
        else:
            logger.info("WandB disabled by user choice")
            config['wandb']['enabled'] = False
    else:
        logger.info("WandB disabled in config")

    # 数据加载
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

    # 创建模型
    logger.info("\nCreating CoCoOp model...")
    model = CoCoOpCLIP(
        model_name=config['clip']['model_name'],
        class_names=config['data']['class_names'],
        n_ctx=config['cocoop']['n_ctx'],
        ctx_init=config['cocoop']['ctx_init'],
        meta_net_hidden_dim=config['cocoop']['meta_net_hidden_dim'],
        device=device
    )

    # [修改] 新增：仅加载模型权重（不恢复优化器、epoch等）
    load_weights_only = config['model'].get('load_weights_only', False)
    if load_weights_only:
        weights_path = config['model'].get('checkpoint_path', None)
        if weights_path and Path(weights_path).exists():
            logger.info(f"Loading only model weights from {weights_path} (optimizer/epoch will be reset)")
            try:
                checkpoint = torch.load(weights_path, map_location=device)
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                else:
                    state_dict = checkpoint
                # 加载权重（允许部分不匹配，如 strict=False）
                model.load_state_dict(state_dict, strict=False)
                logger.info("✓ Model weights loaded successfully. Training will start from epoch 1.")
            except Exception as e:
                logger.warning(f"Failed to load weights: {e}")
        else:
            logger.warning("load_weights_only is True but checkpoint_path not set or file not found. Starting from random initialization.")

    # 加载 CoOp 静态上下文权重（可选，与 load_weights_only 独立）
    if config['model'].get('load_coop_weights', False):
        coop_ckpt_path = config['model'].get('coop_checkpoint_path', None)
        if coop_ckpt_path and Path(coop_ckpt_path).exists():
            logger.info(f"Loading CoOp weights from {coop_ckpt_path} to initialize static context")
            try:
                coop_ckpt = torch.load(coop_ckpt_path, map_location=device)
                if 'model_state_dict' in coop_ckpt:
                    coop_state = coop_ckpt['model_state_dict']
                else:
                    coop_state = coop_ckpt
                if 'ctx' in coop_state and coop_state['ctx'].shape == model.ctx.shape:
                    with torch.no_grad():
                        model.ctx.copy_(coop_state['ctx'])
                    logger.info("✓ CoOp context weights loaded successfully")
                else:
                    logger.warning(f"CoOp ctx shape {coop_state['ctx'].shape} != model ctx shape {model.ctx.shape}, skipping")
            except Exception as e:
                logger.warning(f"Failed to load CoOp weights: {e}")
        else:
            logger.warning("CoOp checkpoint path not set or file not found, skipping CoOp weight loading")

    # 全局最佳模型记录（用于跨会话比较）
    checkpoint_dir = Path(config['output']['checkpoint_dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = checkpoint_dir / 'cocoop_best.pth'
    global_best_acc = 0.0
    if best_model_path.exists() and config['model'].get('resume_training', False) and not load_weights_only:
        try:
            best_checkpoint = torch.load(best_model_path, map_location=device)
            if 'metrics' in best_checkpoint and 'accuracy' in best_checkpoint['metrics']:
                global_best_acc = best_checkpoint['metrics']['accuracy']
                logger.info(f"Found existing best model with accuracy: {global_best_acc:.2f}%")
        except Exception as e:
            logger.warning(f"Failed to load existing best model: {e}")
    else:
        logger.info("No existing best model found or resume_training disabled/load_weights_only active, starting with global_best_acc=0.0")

    # 断点续训（仅当 resume_training 为 true 且不是 load_weights_only 时）
    start_epoch = 1
    best_acc = global_best_acc
    checkpoint = None
    if config['model'].get('resume_training', False) and not load_weights_only and 'checkpoint_path' in config['model']:
        checkpoint_path = config['model']['checkpoint_path']
        logger.info(f"\nAttempting to resume training from: {checkpoint_path}")
        checkpoint, start_epoch, best_acc = load_checkpoint_safe(model, checkpoint_path, device, logger)
        if checkpoint is None:
            logger.info("Starting fresh training...")
            start_epoch = 1
            best_acc = global_best_acc
        else:
            best_acc = max(best_acc, global_best_acc)
            logger.info(f"After merging, current best accuracy: {best_acc:.2f}%")
    else:
        logger.info("\nStarting fresh training...")
        best_acc = global_best_acc

    logger.info(f"Model created with {config['cocoop']['n_ctx']} context tokens")
    if hasattr(model, 'ctx'):
        logger.info(f"Context shape: {model.ctx.shape}")
    logger.info(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    # 损失函数、优化器、调度器
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config, logger)
    if checkpoint is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logger.info("Optimizer state restored from checkpoint")
    scheduler = build_scheduler(optimizer, config, len(train_loader), logger, start_epoch=start_epoch)

    # 训练准备
    patience = config['train'].get('patience', 20)
    no_improve_count = 0
    best_val_acc = best_acc
    grad_clip = config['train'].get('grad_clip', 0.5)
    logger.info(f"Gradient clipping: {grad_clip}")

    training_history = {
        'epochs': [],
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'learning_rates': []
    }

    logger.info("\n" + "=" * 60)
    logger.info("Starting Training")
    logger.info("=" * 60)

    for epoch in range(start_epoch, config['cocoop']['epochs'] + 1):
        logger.info(f"\n{'=' * 40}")
        logger.info(f"Epoch {epoch}/{config['cocoop']['epochs']}")
        logger.info(f"{'=' * 40}")

        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"Learning rate: {current_lr:.6f}")
        if epoch <= config['cocoop'].get('warmup_epochs', 10):
            logger.info("Warmup phase: Fixed learning rate")
        else:
            logger.info("Cosine annealing phase")

        # 训练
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
        logger.info(f"Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.2f}%")
        if train_metrics.get('nan_batches', 0) > 0:
            logger.warning(f"Skipped {train_metrics['nan_batches']} batches due to NaN/Inf loss")

        if torch.isnan(torch.tensor(train_metrics['loss'])):
            logger.error("[ERROR] Training loss is NaN! Reducing learning rate.")
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.5
            logger.info(f"Learning rate reduced to {optimizer.param_groups[0]['lr']:.6f}")

        scheduler.step()

        # 验证
        if epoch % config['train']['eval_freq'] == 0 or epoch == start_epoch:
            top_k_value = config['eval']['top_k'][0] if isinstance(config['eval']['top_k'], list) else config['eval']['top_k']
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
            logger.info(f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_acc:.2f}%")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                no_improve_count = 0
                logger.info("[SUCCESS] New best validation accuracy for this training session")
            else:
                no_improve_count += 1
                logger.info(f"No improvement for {no_improve_count} epochs (best in this session: {best_val_acc:.2f}%)")

            if train_metrics['accuracy'] > 80 and val_acc < 50:
                logger.warning("[WARNING] Possible overfitting: high train acc but low val acc")

            if val_acc > global_best_acc:
                global_best_acc = val_acc
                best_acc = global_best_acc
                save_checkpoint(model, optimizer, epoch, val_metrics, str(checkpoint_dir / 'cocoop_best.pth'))
                logger.info(f"[SAVED] New global best model saved! Accuracy: {global_best_acc:.2f}%")
                if use_wandb:
                    wandb.run.summary['best_val_acc'] = global_best_acc

        if epoch % config['train']['save_freq'] == 0 or epoch == config['cocoop']['epochs']:
            save_checkpoint(model, optimizer, epoch, train_metrics, str(checkpoint_dir / f'cocoop_epoch_{epoch}.pth'))
            logger.info(f"Checkpoint saved: {checkpoint_dir / f'cocoop_epoch_{epoch}.pth'}")

        if no_improve_count >= patience:
            logger.info(f"[STOP] Early stopping triggered at epoch {epoch}")
            break

        training_history['epochs'].append(epoch)
        training_history['train_loss'].append(train_metrics['loss'])
        training_history['train_acc'].append(train_metrics['accuracy'])
        training_history['learning_rates'].append(current_lr)
        if epoch % config['train']['eval_freq'] == 0:
            training_history['val_loss'].append(val_metrics['loss'])
            training_history['val_acc'].append(val_metrics['accuracy'])

        if use_wandb:
            wandb.log({
                'epoch': epoch,
                'train/loss': train_metrics['loss'],
                'train/accuracy': train_metrics['accuracy'],
                'learning_rate': current_lr,
                'val/loss': val_metrics.get('loss', 0) if epoch % config['train']['eval_freq'] == 0 else 0,
                'val/accuracy': val_metrics.get('accuracy', 0) if epoch % config['train']['eval_freq'] == 0 else 0,
            })

    # 最终评估
    logger.info("\n" + "=" * 60)
    logger.info("Final Evaluation")
    logger.info("=" * 60)

    best_checkpoint = checkpoint_dir / 'cocoop_best.pth'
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

    final_top_k = config['eval']['top_k'][0] if isinstance(config['eval']['top_k'], list) else config['eval']['top_k']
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

    summary = {
        'best_val_accuracy': global_best_acc,
        'final_val_accuracy': final_results['accuracy'],
        'total_epochs_trained': epoch if 'epoch' in locals() else 0,
        'start_epoch': start_epoch,
        'early_stopped': no_improve_count >= patience,
        'n_ctx': config['cocoop']['n_ctx'],
        'learning_rate': config['cocoop']['learning_rate'],
        'gradient_clip': grad_clip,
        'training_history': training_history,
        'timestamp': datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    }
    summary_path = checkpoint_dir / 'cocoop_training_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"Training summary saved: {summary_path}")

    if use_wandb:
        wandb.finish()

    logger.info("\n" + "=" * 60)
    logger.info("Training Completed!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()