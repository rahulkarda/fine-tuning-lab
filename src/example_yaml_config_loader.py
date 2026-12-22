"""
Example demonstrating loading training configurations from YAML files.
"""
from src.yaml_config_loader import load_train_config_from_yaml


def main() -> None:
    config_path = "configs/llama3_instruct.yaml"
    cfg = load_train_config_from_yaml(config_path)

    print(f"Successfully loaded config from: {config_path}")
    print(f"Base model: {cfg.base_model}")
    print(f"Learning rate: {cfg.learning_rate}")
    print(f"Batch size: {cfg.batch_size}")
    print(f"LoRA rank: {cfg.lora_r}")
    print(f"LoRA alpha: {cfg.lora_alpha}")
    print(f"Output directory: {cfg.output_dir}")


if __name__ == "__main__":
    main()
