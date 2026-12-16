"""
Held-out loss and perplexity evaluation utilities for HuggingFace Trainer.

Provides:
- eval_loss_on_dataset: runs evaluation on a held-out dataset (e.g. validation split) and returns average loss.
- compute_perplexity: calculates perplexity from cross-entropy loss.
- compute_bits_per_token: converts cross-entropy loss from nats to bits per token.
- compute_loss_from_perplexity: converts perplexity value back to cross-entropy loss in nats.
- compute_perplexity_from_bits_per_token: converts bits per token back to perplexity.
- compute_loss_from_bits_per_token: converts bits per token back to cross-entropy loss in nats.
- compute_bits_per_token_from_perplexity: converts perplexity to bits per token.

Usage Example:
    from transformers import Trainer
    from src.eval_loss import (
        eval_loss_on_dataset,
        compute_perplexity,
        compute_bits_per_token,
        compute_loss_from_perplexity,
        compute_perplexity_from_bits_per_token,
        compute_loss_from_bits_per_token,
        compute_bits_per_token_from_perplexity,
    )

    loss = eval_loss_on_dataset(trainer, eval_dataset)
    ppl = compute_perplexity(loss)
    bpt = compute_bits_per_token(loss)
    recovered_loss = compute_loss_from_perplexity(ppl)
    recovered_ppl = compute_perplexity_from_bits_per_token(bpt)
    loss_from_bpt = compute_loss_from_bits_per_token(bpt)
    bpt_from_ppl = compute_bits_per_token_from_perplexity(ppl)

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


def compute_loss_from_perplexity(perplexity: float) -> float:
    """
    Computes cross-entropy loss in nats from perplexity.
    Args:
        perplexity: Perplexity value (float)
    Returns:
        Cross-entropy loss in nats (math.log(perplexity)).
        Returns float('nan') for NaN or non-positive input.
    """
    if math.isnan(perplexity) or perplexity <= 0:
        return float('nan')
    return math.log(perplexity)


def compute_perplexity_from_bits_per_token(bits_per_token: float) -> float:
    """
    Computes perplexity from bits per token.
    Args:
        bits_per_token: Bits per token value (float)
    Returns:
        Perplexity value (2 ** bits_per_token).
        Returns float('nan') for NaN input, or float('inf') on overflow.
    """
    if math.isnan(bits_per_token):
        return float('nan')
    try:
        return 2.0 ** bits_per_token
    except OverflowError:
        return float('inf')


def compute_loss_from_bits_per_token(bits_per_token: float) -> float:
    """
    Computes cross-entropy loss in nats from bits per token.
    Args:
        bits_per_token: Bits per token value (float)
    Returns:
        Cross-entropy loss in nats (bits_per_token * math.log(2)).
        Returns float('nan') for NaN input.
    """
    if math.isnan(bits_per_token):
        return float('nan')
    return bits_per_token * math.log(2)


def compute_bits_per_token_from_perplexity(perplexity: float) -> float:
    """
    Computes bits per token from perplexity.
    Args:
        perplexity: Perplexity value (float)
    Returns:
        Bits per token (math.log2(perplexity)).
        Returns float('nan') for NaN or non-positive input.
    """
    if math.isnan(perplexity) or perplexity <= 0:
        return float('nan')
    return math.log2(perplexity)
