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

Run dataset evaluation:

```bash
python -m src.cli eval --config configs/my_experiment.yaml
```
- Loads experiment config YAML and runs dataset evaluation

## Configuration

Training configurations are defined using the `TrainConfig` dataclass (`src/config.py`) and can be loaded from YAML files via `src.yaml_config_loader`:

```python
from src.yaml_config_loader import load_train_config_from_yaml

# Load experiment configuration from YAML
cfg = load_train_config_from_yaml("configs/phi3_instruct.yaml")
print(cfg.base_model, cfg.learning_rate, cfg.use_lora)
```

Config files support customizing base model selection, sequence length, batching parameters, learning rate schedules, and LoRA adaptation settings (`lora_r`, `lora_alpha`, `lora_target_modules`).

## Hyperparameter Tuning

Utilities for sweeping learning rates and LoRA rank parameters before launching full training runs:

```python
from src.lr_finder import learning_rate_finder
from src.sweep_lora_rank import sweep_lora_rank

# Sweep candidate learning rates on a training step window
lr_results = learning_rate_finder(trainer, train_dataset, lr_range=[1e-5, 5e-5, 1e-4], num_steps=50)

# Generate config variants sweeping LoRA rank (alpha scaled proportionally)
rank_configs = sweep_lora_rank(base_config, ranks=[8, 16, 32, 64])
```

## Evaluation Metrics

Utilities in `src.eval_loss` compute and convert evaluation metrics on held-out datasets:

```python
from src.eval_loss import compute_perplexity, compute_bits_per_token, compute_bits_per_token_from_perplexity

loss = 1.5
ppl = compute_perplexity(loss)                       # exp(1.5) -> 4.48
bpt = compute_bits_per_token(loss)                   # 1.5 / ln(2) -> 2.16
bpt_from_ppl = compute_bits_per_token_from_perplexity(ppl)  # log2(4.48) -> 2.16
```

Bidirectional conversion helpers allow converting between cross-entropy loss (nats), perplexity, and bits per token for standard benchmark comparison.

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
