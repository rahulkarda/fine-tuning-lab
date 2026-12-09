"""
YAML configuration loader and serializer for training configurations.

Provides:
- parse_config_dict: validates and casts a dictionary into TrainConfig-compatible attributes.
- load_train_config_from_yaml: loads and parses a YAML file into a TrainConfig instance.
- save_train_config_to_yaml: dumps a TrainConfig instance to a YAML file.
"""
from pathlib import Path
from typing import Any, Dict, Union
import yaml

from src.config import TrainConfig


def parse_config_dict(raw: Any) -> TrainConfig:
    """
    Validates and converts a raw dictionary (e.g., parsed from YAML)
    into a typed TrainConfig instance. Ignores unexpected keys and
    normalizes sequence types.
    """
    if not isinstance(raw, dict):
        return TrainConfig()

    valid_fields = {f.name for f in TrainConfig.__dataclass_fields__.values()}
    filtered: Dict[str, Any] = {k: v for k, v in raw.items() if k in valid_fields}

    if "lora_target_modules" in filtered and isinstance(filtered["lora_target_modules"], list):
        filtered["lora_target_modules"] = tuple(filtered["lora_target_modules"])

    return TrainConfig(**filtered)


def load_train_config_from_yaml(path: Union[str, Path]) -> TrainConfig:
    """
    Loads a TrainConfig instance from a YAML configuration file.

    Args:
        path: Filepath to the YAML configuration file.

    Returns:
        TrainConfig instance populated with settings from the file.

    Raises:
        FileNotFoundError: If the specified configuration file does not exist.
    """
    filepath = Path(path)
    if not filepath.is_file():
        raise FileNotFoundError(f"Config file not found: {filepath}")

    with filepath.open("r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    return parse_config_dict(raw_cfg)


def save_train_config_to_yaml(cfg: TrainConfig, path: Union[str, Path]) -> None:
    """
    Serializes a TrainConfig instance to a YAML file.

    Args:
        cfg: TrainConfig instance to save.
        path: Target filepath for the output YAML.
    """
    filepath = Path(path)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    data = dict(cfg.__dict__)
    if isinstance(data.get("lora_target_modules"), tuple):
        data["lora_target_modules"] = list(data["lora_target_modules"])

    with filepath.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False)
