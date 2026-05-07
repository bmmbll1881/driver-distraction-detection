"""
Evaluation metrics
"""
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from typing import Tuple


def accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Compute classification accuracy
    
    Args:
        predictions: Predicted labels [N]
        targets: Ground truth labels [N]
    
    Returns:
        acc: Accuracy (0-100)
    """
    correct = (predictions == targets).sum().item()
    total = targets.size(0)
    acc = 100.0 * correct / total
    return acc


def top_k_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int = 5) -> float:
    """
    Compute top-k accuracy
    
    Args:
        logits: Model output logits [N, num_classes]
        targets: Ground truth labels [N]
        k: Top-k parameter
    
    Returns:
        top_k_acc: Top-k accuracy (0-100)
    """
    logits = logits.float()
    _, top_k_preds = logits.topk(k, dim=1, largest=True, sorted=True)
    targets = targets.view(-1, 1).expand_as(top_k_preds)
    correct = (top_k_preds == targets).any(dim=1).sum().item()
    total = targets.size(0)
    top_k_acc = 100.0 * correct / total
    return top_k_acc


def compute_confusion_matrix(
    predictions: np.ndarray,
    targets: np.ndarray,
    class_names: list = None
) -> Tuple[np.ndarray, dict]:
    """
    Compute confusion matrix and per-class metrics
    
    Args:
        predictions: Predicted labels [N]
        targets: Ground truth labels [N]
        class_names: List of class names
    
    Returns:
        cm: Confusion matrix [num_classes, num_classes]
        metrics: Dictionary of per-class metrics
    """
    # Compute confusion matrix
    cm = confusion_matrix(targets, predictions)
    
    # Compute per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    
    # Compute F1 scores
    f1_macro = f1_score(targets, predictions, average='macro')
    f1_weighted = f1_score(targets, predictions, average='weighted')
    
    # Build metrics dictionary
    metrics = {
        'per_class_accuracy': per_class_acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted
    }
    
    # Add per-class names if provided
    if class_names:
        metrics['class_names'] = class_names
        for i, name in enumerate(class_names):
            metrics[f'acc_{name}'] = per_class_acc[i]
    
    return cm, metrics


def print_evaluation_results(
    accuracy: float,
    top_k_acc: float,
    cm: np.ndarray,
    metrics: dict,
    class_names: list = None
):
    """
    Print evaluation results in a formatted way
    
    Args:
        accuracy: Overall accuracy
        top_k_acc: Top-k accuracy
        cm: Confusion matrix
        metrics: Dictionary of metrics
        class_names: List of class names
    """
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    print(f"\nOverall Accuracy: {accuracy:.2f}%")
    print(f"Top-5 Accuracy: {top_k_acc:.2f}%")
    print(f"F1 Score (Macro): {metrics['f1_macro']:.4f}")
    print(f"F1 Score (Weighted): {metrics['f1_weighted']:.4f}")
    
    print("\nPer-Class Accuracy:")
    print("-" * 60)
    per_class_acc = metrics['per_class_accuracy']
    
    if class_names:
        for i, name in enumerate(class_names):
            print(f"  {name:30s}: {per_class_acc[i]*100:6.2f}%")
    else:
        for i, acc in enumerate(per_class_acc):
            print(f"  Class {i}: {acc*100:.2f}%")
    
    print("\nConfusion Matrix:")
    print("-" * 60)
    print(cm)
    print("="*60 + "\n")
