"""
Example demonstrating baseline vs tuned loss metric comparison.

This script shows how to compute evaluation metrics (loss, perplexity,
bits per token) for baseline and tuned runs and compute summary comparison deltas.
"""
from src.eval_loss import compute_eval_metrics, compare_eval_metrics


def main():
    base_loss = 2.10
    tuned_loss = 1.45

    print("Baseline Metrics:")
    base_metrics = compute_eval_metrics(base_loss)
    for key, val in base_metrics.items():
        print(f"  {key}: {val:.4f}")

    print("\nTuned Metrics:")
    tuned_metrics = compute_eval_metrics(tuned_loss)
    for key, val in tuned_metrics.items():
        print(f"  {key}: {val:.4f}")

    print("\nComparison Delta:")
    comparison = compare_eval_metrics(base_loss, tuned_loss)
    for key, val in comparison.items():
        print(f"  {key}: {val:.4f}")


if __name__ == "__main__":
    main()
