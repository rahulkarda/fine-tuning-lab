"""
Example demonstrating evaluation loss and perplexity calculation.

This script demonstrates using compute_perplexity from src.eval_loss to calculate
perplexity metrics for a range of evaluated cross-entropy loss values.
"""
import math
from src.eval_loss import compute_perplexity


def main():
    sample_losses = [0.0, 0.5, 1.0, 2.5, 5.0, float('nan')]

    print("Sample Loss to Perplexity Conversions:")
    print("-" * 40)
    for loss in sample_losses:
        ppl = compute_perplexity(loss)
        print(f"Loss: {loss:6.2f}  =>  Perplexity: {ppl:8.2f}")


if __name__ == "__main__":
    main()
