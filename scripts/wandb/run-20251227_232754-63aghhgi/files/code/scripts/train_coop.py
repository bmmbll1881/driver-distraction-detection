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
import logging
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


def setup_logging_safe(log_dir, name='coop_training'):
    """安全的日志设置"""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / f'{name}.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(name)


def load_config_with_defaults(config_path):
    """加载配置并设置默认值"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 设置默认值
    defaults = {
        'train': {
            'eval_freq': 1,
            'save_freq': 5,
            'print_freq': 10,
            'patience': 20,
            'num_workers': 4,
            'pin_memory': True,
            'seed': 42,
            'grad_clip': 1.0,
            'log_interval': 10
        },
        'coop': {
            'ctx_init': '',
            'class_specific_context': False,
            'warmup_epochs': 5
        },
        'wandb': {
            'enabled': False,
            'project': 'coop-training',
            'entity': '',
            'tags': ['coop'],
            'notes': '',
            'save_code': True
        },
        'eval': {
            'batch_size': 32,
            'top_k': [1, 5]
        },
        'model': {
            'pretrained': False,
            'load_checkpoint': False
        },
        'data': {
            'samples_per_class': {
                'train': -1,
                'val': -1
            }
        }
    }

    # 合并默认值
    for section in defaults:
        if section in config:
            for key, value in defaults[section].items():
                config[section].setdefault(key, value)
        else:
            config[section] = defaults[section]

    return config


def build_optimizer_safe(model, config, logger=None):
    """安全的优化器构建，防止NaN问题"""
    # 只优化上下文参数
    if hasattr(model, 'ctx'):
        params = [{'params': model.ctx}]
        if logger:
            logger.info(f"Optimizing context parameters: {model.ctx.shape}")
    else:
        params = model.parameters()
        if logger:
            logger.warning("No 'ctx' parameter found, optimizing all parameters")

    # 使用更稳定的参数
    optimizer = torch.optim.AdamW(
        params,
        lr=config['coop']['learning_rate'],
        weight_decay=config['coop']['weight_decay'],
        betas=(0.9, 0.98),  # 更稳定的beta参数
        eps=1e-6  # 更小的epsilon防止除零
    )

    if logger:
        logger.info(f"Optimizer: AdamW, lr={config['coop']['learning_rate']}, "
                    f"weight_decay={config['coop']['weight_decay']}")
        logger.info(f"Using safe optimizer params: betas=(0.9, 0.98), eps=1e-6")

    return optimizer


def build_scheduler_safe(optimizer, config, num_batches, logger=None):
    """安全的学习率调度器"""
    warmup_steps = config['coop']['warmup_epochs'] * num_batches
    total_steps = config['coop']['epochs'] * num_batches

    if logger:
        logger.info(f"Total training steps: {total_steps}")
        logger.info(f"Warmup steps: {warmup_steps}")

    # 防止除零错误
    if total_steps <= warmup_steps:
        warmup_steps = max(1, total_steps // 10)
        if logger:
            logger.warning(f"Adjusted warmup_steps to {warmup_steps}")

    def lr_lambda(step):
        # 确保 step 在合理范围内
        step = min(step, total_steps)

        # 预热阶段：线性增长
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        # 余弦退火阶段
        else:
            denominator = total_steps - warmup_steps
            if denominator <= 0:
                return 1.0
            progress = float(step - warmup_steps) / denominator
            # 保持最小学习率为最大学习率的5%
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if logger:
        logger.info("Scheduler: Cosine annealing with warmup (min_lr=5% of max)")

    return scheduler


def check_model_outputs_safe(model, dataloader, device, logger):
    """安全地检查模型输出"""
    logger.info("Running model output diagnostics...")
    model.eval()
    diagnostics_passed = True

    try:
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= 3:  # 只检查3个batch
                    break

                if len(batch) == 2:
                    images, labels = batch
                elif len(batch) == 3:
                    images, labels, _ = batch

                images = images[:4].to(device)  # 检查4个样本
                logits = model(images)

                # 检查基本属性
                if torch.any(torch.isnan(logits)):
                    logger.error(f"❌ Batch {i + 1}: Logits contain NaN!")
                    diagnostics_passed = False

                if torch.any(torch.isinf(logits)):
                    logger.error(f"❌ Batch {i + 1}: Logits contain Inf!")
                    diagnostics_passed = False

                # 检查数值范围
                logits_range = logits.max().item() - logits.min().item()
                if logits_range > 100:  # 如果logits范围过大，可能有问题
                    logger.warning(f"⚠️ Batch {i + 1}: Large logits range ({logits_range:.2f})")

                # 检查softmax
                probs = torch.softmax(logits, dim=1)
                prob_sums = probs.sum(dim=1)
                if torch.any(torch.abs(prob_sums - 1.0) > 0.01):
                    logger.warning(f"⚠️ Batch {i + 1}: Probability sums not close to 1: {prob_sums.tolist()}")

                if logger.level <= logging.DEBUG:
                    logger.debug(f"Batch {i + 1} - Logits: mean={logits.mean().item():.3f}, "
                                 f"std={logits.std().item():.3f}")

                # 检查损失计算
                if i == 0:  # 只在第一个batch检查损失
                    criterion = nn.CrossEntropyLoss()
                    test_labels = torch.randint(0, logits.shape[1], (4,)).to(device)
                    loss = criterion(logits, test_labels)
                    if torch.isnan(loss) or torch.isinf(loss):
                        logger.error(f"❌ Loss calculation failed: {loss.item()}")
                        diagnostics_passed = False
                    else:
                        logger.info(f"✓ Loss calculation test passed: {loss.item():.4f}")

    except Exception as e:
        logger.error(f"Diagnostics failed with error: {e}")
        diagnostics_passed = False

    model.train()
    return diagnostics_passed


def train_epoch_with_safety(model, dataloader, criterion, optimizer, device, epoch,
                            print_freq, grad_clip, logger=None):
    """带安全机制的训练epoch函数"""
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
            if logger and nan_batch_count <= 3:  # 只记录前3次NaN
                logger.warning(f"Epoch {epoch}, Batch {batch_idx + 1}: NaN/Inf loss detected, skipping")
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

        if (batch_idx + 1) % print_freq == 0 and logger:
            batch_acc = 100. * predicted.eq(labels).sum().item() / labels.size(0)
            avg_acc = 100. * correct / total if total > 0 else 0
            logger.info(f"Epoch {epoch} [Train]: Batch {batch_idx + 1}/{len(dataloader)}, "
                        f"Loss: {loss.item():.4f}, Batch Acc: {batch_acc:.2f}%, "
                        f"Avg Acc: {avg_acc:.2f}%")

    if nan_batch_count > 0 and logger:
        logger.warning(f"Epoch {epoch}: Skipped {nan_batch_count} batches due to NaN/Inf loss")

    avg_loss = total_loss / (len(dataloader) - nan_batch_count) if (len(dataloader) - nan_batch_count) > 0 else float(
        'nan')
    accuracy = 100. * correct / total if total > 0 else 0

    return {'loss': avg_loss, 'accuracy': accuracy, 'nan_batches': nan_batch_count}


def validate_safe(model, dataloader, criterion, device, logger=None, top_k=[1]):
    """安全的验证函数"""
    model.eval()
    total_loss = 0
    correct = {k: 0 for k in top_k}
    total = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if len(batch) == 2:
                images, labels = batch
            elif len(batch) == 3:
                images, labels, _ = batch

            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            # 检查loss是否有效
            if torch.isnan(loss) or torch.isinf(loss):
                if logger:
                    logger.warning(f"Validation batch {batch_idx + 1}: Invalid loss ({loss.item()}), skipping")
                continue

            total_loss += loss.item()
            total += labels.size(0)

            # 计算top-k准确率
            _, pred = logits.topk(max(top_k), 1, True, True)
            pred = pred.t()
            correct_this = pred.eq(labels.view(1, -1).expand_as(pred))

            for k in top_k:
                correct[k] += correct_this[:k].reshape(-1).float().sum(0).item()

    if total == 0:
        if logger:
            logger.error("Validation failed: no valid batches")
        return {'loss': float('nan'), 'accuracy': 0.0}

    avg_loss = total_loss / len(dataloader)
    accuracies = {f'top{k}': 100. * correct[k] / total for k in top_k}

    return {'loss': avg_loss, 'accuracy': accuracies['top1'], **accuracies}


def load_checkpoint_safe(model, checkpoint_path, device, logger):
    """安全地加载检查点"""
    try:
        if not Path(checkpoint_path).exists():
            logger.warning(f"Checkpoint file not found: {checkpoint_path}")
            return False

        checkpoint = torch.load(checkpoint_path, map_location=device)

        if 'model_state_dict' not in checkpoint:
            logger.warning("Checkpoint does not contain model_state_dict")
            return False

        # 检查上下文参数是否匹配
        if 'ctx' in checkpoint['model_state_dict'] and hasattr(model, 'ctx'):
            checkpoint_ctx_shape = checkpoint['model_state_dict']['ctx'].shape
            current_ctx_shape = model.ctx.shape

            if checkpoint_ctx_shape != current_ctx_shape:
                logger.warning(f"Context shape mismatch. Checkpoint: {checkpoint_ctx_shape}, "
                               f"Current: {current_ctx_shape}")
                return False

        # 加载模型参数
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)

        logger.info(f"✓ Successfully loaded checkpoint from {checkpoint_path}")
        if 'epoch' in checkpoint:
            logger.info(f"  Previous training stopped at epoch {checkpoint['epoch']}")
        if 'metrics' in checkpoint and 'accuracy' in checkpoint['metrics']:
            logger.info(f"  Previous best accuracy: {checkpoint['metrics']['accuracy']:.2f}%")

        return True

    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}")
        return False


def main():
    # 加载配置
    config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
    config = load_config_with_defaults(config_path)

    # 设置随机种子
    set_seed(config['train']['seed'])

    # 设备设置
    device = config['clip']['device'] if torch.cuda.is_available() else 'cpu'

    # 设置日志
    logger = setup_logging_safe(config['output']['log_dir'])

    logger.info("=" * 60)
    logger.info("CoOp Training with Safety Features")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    logger.info(f"Model: {config['clip']['model_name']}")
    logger.info(f"Context length: {config['coop']['n_ctx']}")
    logger.info(f"Learning rate: {config['coop']['learning_rate']}")
    logger.info(f"Epochs: {config['coop']['epochs']}")
    logger.info(f"Batch size: {config['coop']['batch_size']}")
    logger.info(f"Gradient clipping: {config['train']['grad_clip']}")

    # 初始化WandB
    if config['wandb']['enabled']:
        run_name = f"coop-safe-ctx{config['coop']['n_ctx']}-lr{config['coop']['learning_rate']}"
        wandb.init(
            project=config['wandb']['project'],
            entity=config['wandb']['entity'] if config['wandb']['entity'] else None,
            name=run_name,
            config=config,
            tags=config['wandb']['tags'],
            notes=config['wandb']['notes'],
            save_code=config['wandb']['save_code']
        )
        logger.info("WandB initialized")

    # 创建数据加载器
    logger.info("\nCreating dataloaders...")
    train_loader = build_dataloader(
        root_dir=str(Path(config['data']['root_dir']) / config['data']['train_dir']),
        class_names=config['data']['class_names'],
        batch_size=config['coop']['batch_size'],
        is_train=True,
        samples_per_class=config['data']['samples_per_class']['train'],
        num_workers=config['train']['num_workers'],
        pin_memory=config['train']['pin_memory'],
        seed=config['train']['seed']
    )

    val_loader = build_dataloader(
        root_dir=str(Path(config['data']['root_dir']) / config['data']['val_dir']),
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
    logger.info(f"Number of classes: {len(config['data']['class_names'])}")

    # 创建模型
    logger.info("\nCreating CoOp model...")
    model = CoOpCLIP(
        model_name=config['clip']['model_name'],
        class_names=config['data']['class_names'],
        n_ctx=config['coop']['n_ctx'],
        ctx_init=config['coop']['ctx_init'],
        class_specific_context=config['coop']['class_specific_context'],
        device=device
    )

    logger.info(f"Model created with {config['coop']['n_ctx']} context tokens")
    logger.info(f"Context shape: {model.ctx.shape}")
    logger.info(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    # 可选地加载检查点
    if config['model']['load_checkpoint'] and 'checkpoint_path' in config['model']:
        logger.info(f"\nAttempting to load checkpoint from: {config['model']['checkpoint_path']}")
        load_success = load_checkpoint_safe(model, config['model']['checkpoint_path'], device, logger)
        if not load_success:
            logger.info("Starting fresh training...")
    else:
        logger.info("Starting fresh training...")

    # 损失函数
    criterion = nn.CrossEntropyLoss()

    # 优化器和调度器
    optimizer = build_optimizer_safe(model, config, logger)
    scheduler = build_scheduler_safe(optimizer, config, len(train_loader), logger)

    # 运行模型诊断
    logger.info("\n" + "=" * 60)
    logger.info("Running Model Diagnostics")
    logger.info("=" * 60)
    diagnostics_passed = check_model_outputs_safe(model, train_loader, device, logger)

    if not diagnostics_passed:
        logger.warning("Model diagnostics detected potential issues. Training may be unstable.")
        logger.warning("Consider reducing learning rate or checking model implementation.")

    # 训练循环
    logger.info("\n" + "=" * 60)
    logger.info("Starting Training")
    logger.info("=" * 60)

    best_acc = 0.0
    checkpoint_dir = Path(config['output']['checkpoint_dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # 早停参数
    patience = config['train']['patience']
    no_improve_count = 0
    best_val_acc = 0.0

    # 训练历史记录
    training_history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'learning_rates': [],
        'epochs': []
    }

    for epoch in range(1, config['coop']['epochs'] + 1):
        logger.info(f"\n{'=' * 40}")
        logger.info(f"Epoch {epoch}/{config['coop']['epochs']}")
        logger.info(f"{'=' * 40}")

        # 记录当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"Learning rate: {current_lr:.6f}")

        # 训练（使用安全版本）
        train_metrics = train_epoch_with_safety(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            print_freq=config['train']['print_freq'],
            grad_clip=config['train']['grad_clip'],
            logger=logger
        )

        logger.info(f"Train Loss: {train_metrics['loss']:.4f}, "
                    f"Train Acc: {train_metrics['accuracy']:.2f}%")

        if 'nan_batches' in train_metrics and train_metrics['nan_batches'] > 0:
            logger.warning(f"Skipped {train_metrics['nan_batches']} batches due to NaN/Inf loss")

        # 如果loss是nan，降低学习率
        if torch.isnan(torch.tensor(train_metrics['loss'])):
            logger.error("⚠️ Training loss is NaN! Reducing learning rate...")
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.5
            logger.info(f"Learning rate reduced to {optimizer.param_groups[0]['lr']:.6f}")

        # 更新学习率
        scheduler.step()

        # 验证
        if epoch % config['train']['eval_freq'] == 0 or epoch == 1:
            val_metrics = validate_safe(
                model=model,
                dataloader=val_loader,
                criterion=criterion,
                device=device,
                logger=logger,
                top_k=config['eval']['top_k']
            )

            val_acc = val_metrics['accuracy']
            logger.info(f"Val Loss: {val_metrics['loss']:.4f}, "
                        f"Val Acc: {val_acc:.2f}%")

            # 记录top-k准确率
            for k in config['eval']['top_k']:
                if f'top{k}' in val_metrics:
                    logger.info(f"Val Top-{k} Acc: {val_metrics[f'top{k}']:.2f}%")

            # 早停检查
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                no_improve_count = 0
                logger.info(f"✓ New best validation accuracy")
            else:
                no_improve_count += 1
                logger.info(f"No improvement for {no_improve_count} epochs "
                            f"(best: {best_val_acc:.2f}%)")

            # 过拟合检查
            train_acc = train_metrics['accuracy']
            if train_acc > 80 and val_acc < 50:
                logger.warning("⚠️ Possible overfitting: high train acc but low val acc")

            # 保存最佳模型
            if val_acc > best_acc:
                best_acc = val_acc
                save_path = checkpoint_dir / 'coop_best.pth'
                save_checkpoint(model, optimizer, epoch, val_metrics, str(save_path))
                logger.info(f"💾 New best model saved! Accuracy: {best_acc:.2f}%")

                if config['wandb']['enabled']:
                    wandb.run.summary['best_val_acc'] = best_acc

        # 保存定期检查点
        if epoch % config['train']['save_freq'] == 0:
            save_path = checkpoint_dir / f'coop_epoch_{epoch}.pth'
            save_checkpoint(model, optimizer, epoch, train_metrics, str(save_path))
            logger.info(f"Checkpoint saved: {save_path}")

        # 早停判断
        if no_improve_count >= patience:
            logger.info(f"⏹️ Early stopping triggered at epoch {epoch}")
            logger.info(f"No improvement for {patience} consecutive epochs")
            break

        # 更新训练历史
        training_history['train_loss'].append(train_metrics['loss'])
        training_history['train_acc'].append(train_metrics['accuracy'])
        training_history['learning_rates'].append(current_lr)
        training_history['epochs'].append(epoch)

        if epoch % config['train']['eval_freq'] == 0:
            training_history['val_loss'].append(val_metrics['loss'])
            training_history['val_acc'].append(val_metrics['accuracy'])

        # 记录到wandb
        if config['wandb']['enabled']:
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

    # 加载最佳模型
    best_checkpoint = checkpoint_dir / 'coop_best.pth'
    if best_checkpoint.exists():
        logger.info(f"Loading best model from: {best_checkpoint}")
        load_checkpoint_safe(model, str(best_checkpoint), device, logger)
    else:
        logger.warning("Best checkpoint not found, using final model")

    final_results = validate_safe(
        model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=device,
        logger=logger,
        top_k=config['eval']['top_k']
    )

    logger.info(f"\nFinal Validation Results:")
    logger.info(f"  Top-1 Accuracy: {final_results['accuracy']:.2f}%")
    for k in config['eval']['top_k'][1:]:
        if f'top{k}' in final_results:
            logger.info(f"  Top-{k} Accuracy: {final_results[f'top{k}']:.2f}%")
    logger.info(f"Best Validation Accuracy: {best_acc:.2f}%")

    # 保存训练总结
    summary = {
        'best_val_accuracy': best_acc,
        'final_val_accuracy': final_results['accuracy'],
        'final_val_topk': {f'top{k}': final_results.get(f'top{k}', 0) for k in config['eval']['top_k']},
        'total_epochs_trained': epoch,
        'early_stopped': no_improve_count >= patience,
        'n_ctx': config['coop']['n_ctx'],
        'learning_rate': config['coop']['learning_rate'],
        'training_history': training_history,
        'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    summary_path = checkpoint_dir / 'training_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"Training summary saved: {summary_path}")

    # 完成wandb
    if config['wandb']['enabled']:
        wandb.finish()

    logger.info("\n" + "=" * 60)
    logger.info("Training Completed Successfully!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()