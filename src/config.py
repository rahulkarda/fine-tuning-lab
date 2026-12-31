"""
Training run config. Loaded from YAML in real runs.

Fields:
- base_model: HuggingFace model name or path (e.g. 'microsoft/Phi-3-mini-4k-instruct')
- dataset_path: Path to training data (JSONL, or other supported format)
- output_dir: Directory to save checkpoints and logs
- epochs: Number of training epochs
- learning_rate: Initial learning rate for optimizer
- batch_size: Per-device batch size
- grad_accum_steps: Steps to accumulate gradients before optimizer update
- max_seq_length: Maximum sequence length for tokenization/model
- seed: Random seed for reproducibility
- use_lora: Whether to enable LoRA parameter-efficient tuning
- lora_r: LoRA rank (adaptation capacity)
- lora_alpha: LoRA scaling factor
- lora_dropout: Dropout probability for LoRA layers
- lora_target_modules: Tuple of module names to apply LoRA
- warmup_ratio: Fraction of total steps for learning rate warmup
- weight_decay: Weight decay regularization
- lr_scheduler_type: Learning rate scheduler strategy (e.g. 'cosine', 'linear')
- resume_from: Optional checkpoint path to resume training
- gradient_checkpointing: Toggle for memory-efficient gradient checkpointing
- logging_steps: Number of update steps between logging events
- eval_steps: Number of update steps between evaluation events
- save_steps: Number of update steps between saving checkpoints

Typical usage:
    from src.config import TrainConfig, compute_total_training_steps, compute_warmup_steps
    cfg = TrainConfig()
    total_steps = compute_total_training_steps(cfg, num_samples=1000)
    warmup_steps = compute_warmup_steps(cfg, total_steps)
"""
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class TrainConfig:
    base_model: str = "microsoft/Phi-3-mini-4k-instruct"
    dataset_path: str = "data/train.jsonl"
    output_dir: str = "outputs/run"
    epochs: int = 3
    learning_rate: float = 1e-4
    batch_size: int = 2
    grad_accum_steps: int = 16
    max_seq_length: int = 4096
    seed: int = 42
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"
    resume_from: Optional[str] = None
    gradient_checkpointing: bool = True
    logging_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 100


def get_effective_batch_size(cfg: TrainConfig) -> int:
    """Calculate effective batch size considering gradient accumulation steps."""
    return cfg.batch_size * cfg.grad_accum_steps


def compute_total_training_steps(cfg: TrainConfig, num_samples: int) -> int:
    """
    Calculate the total number of training optimization steps for a given dataset size.

    Args:
        cfg: TrainConfig instance.
        num_samples: Total number of training dataset samples.

    Returns:
        Total number of optimizer update steps across all epochs.
    """
    effective_bs = get_effective_batch_size(cfg)
    if num_samples <= 0 or effective_bs <= 0:
        return 0
    steps_per_epoch = (num_samples + effective_bs - 1) // effective_bs
    return steps_per_epoch * cfg.epochs


def compute_warmup_steps(cfg: TrainConfig, total_steps: int) -> int:
    """
    Calculate the number of warmup steps based on warmup_ratio and total steps.

    Args:
        cfg: TrainConfig instance.
        total_steps: Total number of optimization steps.

    Returns:
        Number of warmup steps as an integer.
    """
    if total_steps <= 0 or cfg.warmup_ratio <= 0.0:
        return 0
    return int(total_steps * cfg.warmup_ratio)
