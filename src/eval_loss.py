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
- compute_eval_metrics: bundle loss, perplexity, and bits per token into a single dictionary.
- compare_eval_metrics: computes deltas and relative improvement between baseline and tuned evaluations.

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
        compute_eval_metrics,
        compare_eval_metrics,
    )

    loss = eval_loss_on_dataset(trainer, eval_dataset)
    metrics = compute_eval_metrics(loss)
    # metrics -> {'eval_loss': 1.5, 'perplexity': 4.48, 'bits_per_token': 2.16}

    comparison = compare_eval_metrics(base_loss=2.0, tuned_loss=1.5)
    # comparison -> {'loss_delta': 0.5, 'ppl_reduction_pct': ...}

Use to track loss, perplexity, and bits-per-token before/after fine-tuning for comparison.
"""
import math
from typing import Any, Dict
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


def compute_eval_metrics(loss: float) -> Dict[str, float]:
    """
    Computes standard evaluation metrics (eval_loss, perplexity, bits_per_token) from loss.
    Args:
        loss: Cross-entropy loss value in nats (float)
    Returns:
        Dict with keys 'eval_loss', 'perplexity', 'bits_per_token'.
    """
    return {
        "eval_loss": loss,
        "perplexity": compute_perplexity(loss),
        "bits_per_token": compute_bits_per_token(loss),
    }


def compare_eval_metrics(base_loss: float, tuned_loss: float) -> Dict[str, float]:
    """
    Computes comparative metrics between baseline and fine-tuned model evaluation.
    Args:
        base_loss: Cross-entropy loss of the baseline model.
        tuned_loss: Cross-entropy loss of the fine-tuned model.
    Returns:
        Dict containing:
            - 'base_loss': baseline loss
            - 'tuned_loss': fine-tuned loss
            - 'loss_delta': base_loss - tuned_loss (positive indicates improvement)
            - 'base_perplexity': baseline perplexity
            - 'tuned_perplexity': fine-tuned perplexity
            - 'perplexity_reduction_pct': percentage reduction in perplexity
    """
    base_ppl = compute_perplexity(base_loss)
    tuned_ppl = compute_perplexity(tuned_loss)
    loss_delta = base_loss - tuned_loss

    if math.isnan(base_ppl) or math.isnan(tuned_ppl) or math.isinf(base_ppl) or base_ppl <= 0:
        ppl_reduction_pct = float('nan')
    else:
        ppl_reduction_pct = ((base_ppl - tuned_ppl) / base_ppl) * 100.0

    return {
        "base_loss": base_loss,
        "tuned_loss": tuned_loss,
        "loss_delta": loss_delta,
        "base_perplexity": base_ppl,
        "tuned_perplexity": tuned_ppl,
        "perplexity_reduction_pct": ppl_reduction_pct,
    }
