"""
Utility for generating LoRA rank hyperparameter sweep configurations.

Provides:
- sweep_lora_rank: takes a base TrainConfig and a list of rank integer values,
  returning a list of TrainConfig objects with customized lora_r and distinct output directories.

Usage Example:
    from src.config import TrainConfig
    from src.sweep_lora_rank import sweep_lora_rank

    base_cfg = TrainConfig()
    configs = sweep_lora_rank(base_cfg, rank_values=[8, 16, 32, 64])
    for cfg in configs:
        print(cfg.lora_r, cfg.lora_alpha, cfg.output_dir)

Caveats:
- Performs deep copies of the base configuration to avoid side-effects across runs.
- Output directories are automatically assigned unique subpaths based on rank.
"""
from typing import List
from src.config import TrainConfig
import copy


def sweep_lora_rank(
    base_config: TrainConfig,
    rank_values: List[int],
    output_dir_prefix: str = "outputs/lora_rank_sweep",
    scale_alpha: bool = True
) -> List[TrainConfig]:
    """
    Generates a list of TrainConfig instances for a sweep over LoRA rank values.

    Args:
        base_config: starting TrainConfig
        rank_values: list of LoRA rank integers to sweep
        output_dir_prefix: directory prefix for output dirs
        scale_alpha: if True, sets lora_alpha to 2 * lora_r for each run

    Returns:
        List of TrainConfig instances, each with a different lora_r and unique output_dir
    """
    configs = []
    for rank in rank_values:
        cfg = copy.deepcopy(base_config)
        cfg.lora_r = rank
        if scale_alpha:
            cfg.lora_alpha = rank * 2
        cfg.output_dir = f"{output_dir_prefix}/r{rank}"
        configs.append(cfg)
    return configs


if __name__ == "__main__":
    default_cfg = TrainConfig()
    sweep_values = [8, 16, 32, 64]
    configs = sweep_lora_rank(default_cfg, sweep_values)
    for cfg in configs:
        print(f"Rank: {cfg.lora_r}, Alpha: {cfg.lora_alpha}, Output: {cfg.output_dir}")
