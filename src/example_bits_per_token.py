"""
Example demonstrating bits-per-token and loss recovery helpers.

This script demonstrates converting cross-entropy loss to bits per token,
as well as converting perplexity back to loss using utilities in src.eval_loss.
"""
from src.eval_loss import compute_bits_per_token, compute_loss_from_perplexity, compute_perplexity


def main():
    sample_losses = [0.5, 1.0, 2.0, 3.5]

    print("Loss -> Bits per token -> Perplexity -> Recovered loss:")
    print("-" * 60)
    for loss in sample_losses:
        bpt = compute_bits_per_token(loss)
        ppl = compute_perplexity(loss)
        rec_loss = compute_loss_from_perplexity(ppl)
        print(f"Loss: {loss:.3f} | BPT: {bpt:.3f} | PPL: {ppl:.3f} | Rec. Loss: {rec_loss:.3f}")


if __name__ == "__main__":
    main()
