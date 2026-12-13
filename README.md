# fine-tuning-lab

Experiments fine-tuning small open models (Phi, Qwen, Llama-3 family) on focused datasets. Notes-as-you-go style — config files, training scripts, eval comparisons.

## Goals

- Reproducible LoRA + full-parameter fine-tuning recipes for small open models
- Eval harness that runs before/after on the same prompts so deltas are visible
- Track which hyperparameter changes actually moved the needle
- Stay on a single consumer GPU footprint (≤24GB)

## Status

Scaffolding. See [ROADMAP.md](ROADMAP.md).

## Setup

```bash
pip install -r requirements.txt
```

## CLI Usage

Run experiments and dataset stats from the command line:

```bash
python -m src.cli train --config configs/my_experiment.yaml
```
- Loads experiment config YAML (see example in configs/)
- Prints config and (currently) stub for training
- Add `--dry` to print config and exit without running training

Print quick dataset stats:

```bash
python -m src.cli stats --config configs/my_experiment.yaml
```
- Loads dataset from path specified in config
- Prints token length distribution, label balance, and other stats

## Modules & Evaluation Tools

- **`src.config` / `src.yaml_config_loader`**: Dataclass-based training configuration with YAML loading and parsing.
- **`src.trainer`**: Minimal HuggingFace `Trainer` wrapper supporting LoRA tuning and gradient checkpointing.
- **`src.prompt_formatter`**: Template-based chat prompt formatting tailored for model families (Phi, Qwen, Llama, Gemma).
- **`src.eval_loss`**: Loss, perplexity, and bits-per-token metrics for held-out evaluation datasets.
- **`src.eval_generation` & `src.eval_diff_viewer`**: Fixed-prompt generation probes and side-by-side diff inspection.
- **`src.eval_dashboard`**: Aggregated performance summary and metric reporting.
- **`src.lr_finder`**: Learning rate finder utility to sweep candidate learning rates.
- **`src.sweep_lora_rank`**: Utility for sweeping LoRA rank parameters across experiment runs.

## Example configs

See `configs/` for sample experiment YAMLs. Edit for your own datasets/models.
