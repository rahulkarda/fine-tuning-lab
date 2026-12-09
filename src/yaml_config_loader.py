import yaml
from src.config import TrainConfig

def load_train_config_from_yaml(path: str) -> TrainConfig:
    """
    Loads a TrainConfig instance from a YAML file.
    Args:
        path: path to YAML file
    Returns:
        TrainConfig instance
    """
    with open(path, 'r', encoding='utf-8') as f:
        raw_cfg = yaml.safe_load(f)
    if not isinstance(raw_cfg, dict):
        raw_cfg = {}
    # Only pass keys that exist in TrainConfig
    field_names = {f.name for f in TrainConfig.__dataclass_fields__.values()}
    filtered_cfg = {k: v for k, v in raw_cfg.items() if k in field_names}
    if "lora_target_modules" in filtered_cfg and isinstance(filtered_cfg["lora_target_modules"], list):
        filtered_cfg["lora_target_modules"] = tuple(filtered_cfg["lora_target_modules"])
    return TrainConfig(**filtered_cfg)
