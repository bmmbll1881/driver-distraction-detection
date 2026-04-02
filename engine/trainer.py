"""
Training and validation loops
"""
import torch
import torch.nn as nn
from tqdm import tqdm
import wandb
from typing import Dict, Optional

from utils.metrics import accuracy, top_k_accuracy


def train_epoch(
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str,
        epoch: int,
        use_wandb: bool = True,
        log_interval: int = 10
) -> Dict[str, float]:
    """
    Train for one epoch

    Args:
        model: Model to train
        dataloader: Training dataloader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch number
        print_freq: Print frequency (tqdm)
        use_wandb: Whether to log to wandb
        log_interval: WandB logging frequency (wandb.log)

    Returns:
        metrics: Dictionary of training metrics
    """
    model.train()

    total_loss = 0.0
    total_acc = 0.0
    total_samples = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")

    for batch_idx, (images, labels, _) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        logits = model(images)
        loss = criterion(logits, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Compute metrics
        predictions = logits.argmax(dim=-1)
        acc = accuracy(predictions, labels)

        # Update statistics
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_acc += acc * batch_size
        total_samples += batch_size

        # Update progress bar
        pbar.set_postfix({
            'loss': loss.item(),
            'acc': acc
        })

        if use_wandb and batch_idx % log_interval == 0:
            wandb.log({
                'train/loss_step': loss.item(),
                'train/acc_step': acc,
                'train/epoch': epoch,
                'train/step': epoch * len(dataloader) + batch_idx
            })

    # Compute epoch metrics
    avg_loss = total_loss / total_samples
    avg_acc = total_acc / total_samples

    metrics = {
        'loss': avg_loss,
        'accuracy': avg_acc
    }

    # Log epoch metrics to wandb
    if use_wandb:
        wandb.log({
            'train/loss_epoch': avg_loss,
            'train/acc_epoch': avg_acc,
            'epoch': epoch
        })

    return metrics


def validate(
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        criterion: nn.Module,
        device: str,
        epoch: int,
        top_k: int = 5,
        use_wandb: bool = True
) -> Dict[str, float]:
    """
    Validate model

    Args:
        model: Model to validate
        dataloader: Validation dataloader
        criterion: Loss function
        device: Device to validate on
        epoch: Current epoch number
        top_k: Top-k accuracy parameter
        use_wandb: Whether to log to wandb

    Returns:
        metrics: Dictionary of validation metrics
    """
    model.eval()

    total_loss = 0.0
    total_acc = 0.0
    total_top_k_acc = 0.0
    total_samples = 0

    all_predictions = []
    all_labels = []

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Val]")

    with torch.no_grad():
        for images, labels, _ in pbar:
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            logits = model(images)
            loss = criterion(logits, labels)

            # Compute metrics
            predictions = logits.argmax(dim=-1)
            acc = accuracy(predictions, labels)
            top_k_acc = top_k_accuracy(logits, labels, k=top_k)

            # Update statistics
            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_acc += acc * batch_size
            total_top_k_acc += top_k_acc * batch_size
            total_samples += batch_size

            # Store predictions and labels
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'acc': acc,
                f'top{top_k}': top_k_acc
            })

    # Compute epoch metrics
    avg_loss = total_loss / total_samples
    avg_acc = total_acc / total_samples
    avg_top_k_acc = total_top_k_acc / total_samples

    metrics = {
        'loss': avg_loss,
        'accuracy': avg_acc,
        f'top_{top_k}_accuracy': avg_top_k_acc,
        'predictions': all_predictions,
        'labels': all_labels
    }

    # Log to wandb
    if use_wandb:
        wandb.log({
            'val/loss': avg_loss,
            'val/acc': avg_acc,
            f'val/top_{top_k}_acc': avg_top_k_acc,
            'epoch': epoch
        })

    return metrics


def save_checkpoint(
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        save_path: str
):
    """
    Save model checkpoint

    Args:
        model: Model to save
        optimizer: Optimizer state
        epoch: Current epoch
        metrics: Training metrics
        save_path: Path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }

    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved to {save_path}")


def load_checkpoint(
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        checkpoint_path: str,
        device: str
) -> int:
    """
    Load model checkpoint

    Args:
        model: Model to load weights into
        optimizer: Optimizer to load state into (optional)
        checkpoint_path: Path to checkpoint
        device: Device to load checkpoint on

    Returns:
        epoch: Epoch number from checkpoint
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    epoch = checkpoint.get('epoch', 0)

    print(f"Checkpoint loaded from {checkpoint_path} (epoch {epoch})")

    return epoch