"""
Learning rate finder utility for fine-tuning setup.

Provides:
- learning_rate_finder: sweeps a sequence of candidate learning rates over a set
  number of steps, recording average loss per learning rate to help select an optimal LR.
- suggest_learning_rate: analyzes learning rate sweep results and returns the learning
  rate associated with the minimum average loss.

Usage Example:
    from src.lr_finder import learning_rate_finder, suggest_learning_rate

    lrs = [1e-6, 5e-6, 1e-5, 5e-5, 1e-4]
    results = learning_rate_finder(trainer, train_dataset, lr_range=lrs, num_steps=50)
    best_lr = suggest_learning_rate(results)
    print("Best LR:", best_lr)

Caveats:
- Mutates trainer.args.learning_rate during sweep and restores original value when finished.
- Resets optimizer learning rate per candidate value.
- Optional plotting requires matplotlib.
"""
import math
import torch
from transformers import Trainer
from typing import Any, Dict, List, Optional


def _set_optimizer_lr(trainer: Trainer, lr: float) -> None:
    """Helper to update learning rate in trainer arguments and optimizer parameter groups."""
    trainer.args.learning_rate = lr
    if getattr(trainer, "optimizer", None) is not None:
        for param_group in trainer.optimizer.param_groups:
            param_group['lr'] = lr


def _run_lr_steps(trainer: Trainer, num_steps: int) -> float:
    """Runs model steps for a candidate learning rate and returns average loss."""
    trainer.model.train()
    step_losses = []

    for step, batch in enumerate(trainer.get_train_dataloader()):
        if step >= num_steps:
            break
        batch = {k: v.to(trainer.args.device) if hasattr(v, 'to') else v for k, v in batch.items()}
        outputs = trainer.model(**batch)
        loss = outputs.loss
        step_losses.append(loss.item())
        loss.backward()
        if trainer.optimizer is not None:
            trainer.optimizer.step()
            trainer.optimizer.zero_grad()

    if not step_losses:
        return float('nan')
    return sum(step_losses) / len(step_losses)


def _plot_lr_results(losses: Dict[float, float]) -> None:
    """Helper to plot learning rate vs loss using matplotlib if available."""
    try:
        import matplotlib.pyplot as plt
        lrs = list(losses.keys())
        loss_vals = [losses[lr] for lr in lrs]
        plt.plot(lrs, loss_vals, marker='o')
        plt.xlabel('Learning Rate')
        plt.ylabel('Loss')
        plt.title('Learning Rate Finder')
        plt.show()
    except ImportError:
        pass


def learning_rate_finder(
    trainer: Trainer,
    train_dataset: Any,
    lr_range: List[float],
    num_steps: int = 100,
    plot: bool = False
) -> Dict[float, float]:
    """
    Minimal learning rate finder utility.
    Sweeps learning rate values over lr_range, runs for num_steps, records loss.
    Args:
        trainer: HuggingFace Trainer instance (initialized)
        train_dataset: dataset for the sweep
        lr_range: list of learning rates to try
        num_steps: steps per lr
        plot: if True, plot loss vs. lr (requires matplotlib)
    Returns:
        Dict mapping learning rate to final loss
    """
    losses = {}
    original_lr = trainer.args.learning_rate

    if getattr(trainer, "optimizer", None) is None and hasattr(trainer, "create_optimizer"):
        trainer.create_optimizer()

    try:
        for lr in lr_range:
            _set_optimizer_lr(trainer, lr)
            avg_loss = _run_lr_steps(trainer, num_steps)
            losses[lr] = avg_loss
    finally:
        _set_optimizer_lr(trainer, original_lr)

    if plot:
        _plot_lr_results(losses)

    return losses


def suggest_learning_rate(lr_results: Dict[float, float]) -> Optional[float]:
    """
    Analyzes learning rate sweep results and returns the learning rate with minimum valid loss.

    Args:
        lr_results: Dictionary mapping learning rate floats to recorded loss floats.

    Returns:
        The learning rate float corresponding to the lowest non-NaN/non-Inf loss,
        or None if no valid loss values exist in lr_results.
    """
    valid_results = {
        lr: loss
        for lr, loss in lr_results.items()
        if loss is not None and not math.isnan(loss) and not math.isinf(loss)
    }
    if not valid_results:
        return None
    return min(valid_results, key=lambda k: valid_results[k])
