"""
Command-line interface for experiment management and dataset analysis.

Provides subcommands:
- train: loads experiment config YAML and executes or dry-runs a training job.
- stats: computes summary metrics and statistics for dataset specified in config.
- eval: loads experiment config YAML and runs evaluation on evaluation dataset.

Usage:
    python -m src.cli train --config configs/my_experiment.yaml [--dry]
    python -m src.cli stats --config configs/my_experiment.yaml
    python -m src.cli eval --config configs/my_experiment.yaml
"""
import argparse
from dataclasses import asdict, is_dataclass
from typing import Any

from src.yaml_config_loader import load_train_config_from_yaml


def format_config(cfg: Any) -> str:
    """Format a config dataclass as YAML string if PyYAML is available, else string."""
    try:
        import yaml
        payload = asdict(cfg) if is_dataclass(cfg) else cfg.__dict__
        return yaml.dump(payload, sort_keys=False, default_flow_style=False).strip()
    except Exception:
        return str(cfg)


def handle_train(args: argparse.Namespace) -> None:
    """Handler for the 'train' CLI command."""
    cfg = load_train_config_from_yaml(args.config)
    print("Loaded config:")
    print(format_config(cfg))

    if args.dry:
        return

    print("Training run stub (actual training not implemented in CLI yet).")


def handle_stats(args: argparse.Namespace) -> None:
    """Handler for the 'stats' CLI command."""
    cfg = load_train_config_from_yaml(args.config)
    print(f"Loaded config for {cfg.base_model} (dataset: {cfg.dataset_path})")

    from src.utils import load_jsonl, dataset_stats
    data = load_jsonl(cfg.dataset_path)
    stats = dataset_stats(data)
    print("Dataset stats:")
    if isinstance(stats, dict):
        import pprint
        pprint.pprint(stats)
    else:
        print(stats)


def handle_eval(args: argparse.Namespace) -> None:
    """Handler for the 'eval' CLI command."""
    cfg = load_train_config_from_yaml(args.config)
    print(f"Loaded config for evaluation: {cfg.base_model}")
    print(f"Dataset path: {cfg.dataset_path}")
    print("Evaluation stub (actual evaluation not implemented in CLI yet).")


def build_parser() -> argparse.ArgumentParser:
    """Build and configure the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="fine-tuning-lab: CLI entrypoint for experiment management"
    )

    # Shared base parser with common --config option
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment config YAML",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # train command
    train_parser = subparsers.add_parser(
        "train",
        parents=[config_parser],
        help="Run training with specified config YAML",
    )
    train_parser.add_argument(
        "--dry",
        action="store_true",
        help="Print config and exit (no training)",
    )
    train_parser.set_defaults(func=handle_train)

    # stats command
    stats_parser = subparsers.add_parser(
        "stats",
        parents=[config_parser],
        help="Print dataset stats from config YAML",
    )
    stats_parser.set_defaults(func=handle_stats)

    # eval command
    eval_parser = subparsers.add_parser(
        "eval",
        parents=[config_parser],
        help="Run evaluation on dataset specified in config YAML",
    )
    eval_parser.set_defaults(func=handle_eval)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
