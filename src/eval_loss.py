"""
Held-out loss and perplexity evaluation utilities for HuggingFace Trainer.

Provides:
- eval_loss_on_dataset: runs evaluation on a held-out dataset (e.g. validation split) and returns average loss.
- compute_perplexity: calculates perplexity from cross-entropy loss.
- compute_bits_per_token: converts cross-entropy loss from nats to bits per token.

Usage Example:
    from transformers import Trainer
    from src.eval_loss import eval_loss_on_dataset, compute_perplexity, compute_bits_per_token

    loss = eval_loss_on_dataset(trainer, eval_dataset)
    ppl = compute_perplexity(loss)
    bpt = compute_bits_per_token(loss)

Use to track loss, perplexity, and bits-per-token before/after fine-tuning for comparison.
"""
import math
from typing import Any
from transformers import Trainer


def eval_loss_on_dataset(trainer: Trainer, eval_dataset: Any) -> float:
    """
    Runs evaluation on a held-out set and returns average loss.
    Args:
        trainer: HuggingFace Trainer instance
        eval_dataset: dataset compatible with trainer (e.g. HF Dataset, list)
    Returns:
        Average loss on eval_dataset (float)
    """
    result = trainer.evaluate(eval_dataset=eval_dataset)
    # 'eval_loss' is standard key in Trainer output
    return result.get('eval_loss', float('nan'))


def compute_perplexity(loss: float) -> float:
    """
    Computes perplexity from evaluation loss.
    Args:
        loss: Cross-entropy loss value (float)
    Returns:
        Perplexity value (math.exp(loss)). Returns float('nan') for NaN input,
        or float('inf') on overflow.
    """
    if math.isnan(loss):
        return float('nan')
    try:
        return math.exp(loss)
    except OverflowError:
        return float('inf')


def compute_bits_per_token(loss: float) -> float:
    """
    Computes bits per token from cross-entropy evaluation loss.
    Args:
        loss: Cross-entropy loss value in nats (float)
    Returns:
        Bits per token (loss / math.log(2)). Returns float('nan') for NaN input.
    """
    if math.isnan(loss):
        return float('nan')
    return loss / math.log(2)
