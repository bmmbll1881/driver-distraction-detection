"""
Model evaluation utilities
"""
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
from typing import Dict, List
import wandb

from utils.metrics import (
    accuracy,
    top_k_accuracy,
    compute_confusion_matrix,
    print_evaluation_results
)


def evaluate_model(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str,
    class_names: List[str],
    top_k: int = 5,
    use_wandb: bool = True,
    split_name: str = "test"
) -> Dict[str, float]:
    """
    Comprehensive model evaluation
    
    Args:
        model: Model to evaluate
        dataloader: Evaluation dataloader
        device: Device to evaluate on
        class_names: List of class names
        top_k: Top-k accuracy parameter
        use_wandb: Whether to log to wandb
        split_name: Name of the split (e.g., "test", "val")
    
    Returns:
        results: Dictionary of evaluation results
    """
    model.eval()
    
    all_predictions = []
    all_labels = []
    all_logits = []
    
    print(f"\nEvaluating on {split_name} set...")
    
    with torch.no_grad():
        for images, labels, _ in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            logits = model(images)
            predictions = logits.argmax(dim=-1)
            
            # Store results
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_logits.append(logits.cpu().numpy())
    
    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    all_logits = np.concatenate(all_logits, axis=0)
    
    # Compute metrics
    acc = accuracy(
        torch.from_numpy(all_predictions),
        torch.from_numpy(all_labels)
    )
    
    top_k_acc = top_k_accuracy(
        torch.from_numpy(all_logits),
        torch.from_numpy(all_labels),
        k=top_k
    )
    
    cm, metrics = compute_confusion_matrix(
        all_predictions,
        all_labels,
        class_names
    )
    
    # Print results
    print_evaluation_results(
        accuracy=acc,
        top_k_acc=top_k_acc,
        cm=cm,
        metrics=metrics,
        class_names=class_names
    )
    
    # Prepare results dictionary
    results = {
        'accuracy': acc,
        f'top_{top_k}_accuracy': top_k_acc,
        'f1_macro': metrics['f1_macro'],
        'f1_weighted': metrics['f1_weighted'],
        'confusion_matrix': cm,
        'per_class_accuracy': metrics['per_class_accuracy'],
        'predictions': all_predictions,
        'labels': all_labels,
        'logits': all_logits
    }
    
    # Log to wandb
    if use_wandb:
        # Log scalar metrics
        wandb_log = {
            f'{split_name}/accuracy': acc,
            f'{split_name}/top_{top_k}_accuracy': top_k_acc,
            f'{split_name}/f1_macro': metrics['f1_macro'],
            f'{split_name}/f1_weighted': metrics['f1_weighted']
        }
        
        # Log per-class accuracy
        for i, name in enumerate(class_names):
            wandb_log[f'{split_name}/acc_{name}'] = metrics['per_class_accuracy'][i] * 100
        
        # Log confusion matrix
        wandb_log[f'{split_name}/confusion_matrix'] = wandb.plot.confusion_matrix(
            probs=None,
            y_true=all_labels,
            preds=all_predictions,
            class_names=class_names
        )
        
        wandb.log(wandb_log)
    
    return results


def evaluate_zero_shot(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str,
    class_names: List[str],
    prompt_templates: List[str],
    use_wandb: bool = True
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate zero-shot performance with multiple prompt templates
    
    Args:
        model: Zero-shot CLIP model
        dataloader: Evaluation dataloader
        device: Device to evaluate on
        class_names: List of class names
        prompt_templates: List of prompt templates to try
        use_wandb: Whether to log to wandb
    
    Returns:
        results: Dictionary mapping template to evaluation results
    """
    results = {}
    
    for template in prompt_templates:
        print(f"\n{'='*60}")
        print(f"Evaluating with template: '{template}'")
        print(f"{'='*60}")
        
        # Update model's prompt template
        model.set_prompt_template(template)
        
        # Evaluate
        template_results = evaluate_model(
            model=model,
            dataloader=dataloader,
            device=device,
            class_names=class_names,
            use_wandb=False  # Will log manually
        )
        
        results[template] = template_results
        
        # Log to wandb
        if use_wandb:
            wandb.log({
                f'zero_shot/{template}/accuracy': template_results['accuracy'],
                f'zero_shot/{template}/f1_macro': template_results['f1_macro']
            })
    
    # Find best template
    best_template = max(results.keys(), key=lambda t: results[t]['accuracy'])
    best_acc = results[best_template]['accuracy']
    
    print(f"\n{'='*60}")
    print(f"Best template: '{best_template}' (Accuracy: {best_acc:.2f}%)")
    print(f"{'='*60}\n")
    
    if use_wandb:
        wandb.log({
            'zero_shot/best_template': best_template,
            'zero_shot/best_accuracy': best_acc
        })
    
    return results
