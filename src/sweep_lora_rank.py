"""
Utility for generating LoRA rank hyperparameter sweep configurations.

Provides:
- sweep_lora_rank: takes a base TrainConfig and a list of rank integer values,
  returning a list of TrainConfig objects with customized lora_r and distinct output directories.

Usage Example:
    from src.config import TrainConfig
    from src.sweep_lora_rank import sweep_lora_rank

    base_cfg = TrainConfig()
    configs = sweep_lora_rank(base_cfg, ranks=[8, 16, 32, 64])
    for cfg in configs:
        print(cfg.lora_r, cfg.lora_alpha, cfg.output_dir)

Caveats:
- Performs deep copies of the base configuration to avoid side-effects across runs.
- Output directories are automatically assigned unique subpaths based on rank.
"""
import copy
from typing import List, Optional
from src.config import TrainConfig


def sweep_lora_rank(
    base_config: TrainConfig,
    ranks: Optional[List[int]] = None,
    output_dir_prefix: str = "outputs/lora_rank_sweep",
    scale_alpha: bool = True,
    rank_values: Optional[List[int]] = None,
) -> List[TrainConfig]:
    """
    Generates a list of TrainConfig instances for a sweep over LoRA rank values.

    Args:
        base_config: starting TrainConfig
        ranks: list of LoRA rank integers to sweep
        output_dir_prefix: directory prefix for output dirs
        scale_alpha: if True, sets lora_alpha to 2 * lora_r for each run
        rank_values: alias for ranks for backward compatibility

    Returns:
        List of TrainConfig instances, each with a different lora_r and unique output_dir
    """
    target_ranks = ranks if ranks is not None else rank_values
    if target_ranks is None:
        target_ranks = [8, 16, 32, 64]

    configs = []
    for rank in target_ranks:
        cfg = copy.deepcopy(base_config)
        cfg.lora_r = rank
        if scale_alpha:
            cfg.lora_alpha = rank * 2
        cfg.output_dir = f"{output_dir_prefix}/r{rank}"
        configs.append(cfg)
    return configs


if __name__ == "__main__":
    default_cfg = TrainConfig()
    configs = sweep_lora_rank(default_cfg, ranks=[8, 16, 32, 64])
    for cfg in configs:
        print(f"Rank: {cfg.lora_r}, Alpha: {cfg.lora_alpha}, Output: {cfg.output_dir}")
