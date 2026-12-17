"""
Example script demonstrating learning rate finder helper usage.

Usage:
    python -m src.example_lr_finder
"""
from src.lr_finder import learning_rate_finder


def main() -> None:
    candidate_lrs = [1e-6, 5e-6, 1e-5, 5e-5, 1e-4]
    print(f"Learning rate finder candidate values: {candidate_lrs}")
    print("To sweep candidate learning rates during training setup:")
    print("  from src.lr_finder import learning_rate_finder")
    print("  results = learning_rate_finder(trainer, train_dataset, candidate_lrs, num_steps=50)")


if __name__ == "__main__":
    main()
