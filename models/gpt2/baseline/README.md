# GPT-2 baselines

All 18 final models are available in the [Hugging Face repository](https://huggingface.co/Mike0619/babylm-2026-gpt2-baselines). Each of the six corpus settings has three training seeds (42, 43 and 44). To load English 10M with seed 42, pass `subfolder="English/10M/Seed-42"` to both the tokenizer and model, as in the [loading example](https://huggingface.co/Mike0619/babylm-2026-gpt2-baselines#load-a-model).

## Prepare the data

Follow the [project setup](../../../README.md#setup) and [corpus setup](../../../README.md#gpt-2-data). Choose a configuration and its raw-data selector:

| Language | Corpus size and configuration | Raw-data selector |
| --- | --- | --- |
| English | [10M](configs/English/10M.yaml), [100M](configs/English/100M.yaml) | `english-10m`, `english-100m` respectively |
| German | [10M](configs/German/10M.yaml), [108M](configs/German/108M.yaml) | `german-10m`, `german-108m` respectively |
| Turkish | [10M](configs/Turkish/10M.yaml), [100M](configs/Turkish/100M.yaml) | `turkish` prepares both sizes |

From the project root, prepare English 10M and train its tokenizer:

```bash
cd models/gpt2/baseline
uv run --active --no-sync python -B -m src.corpora.prepare_babylm --dataset english-10m
uv run --active --no-sync python -B -m src.data.clean_dataset --config configs/English/10M.yaml
uv run --active --no-sync python -B -m src.data.train_tokenizer --config configs/English/10M.yaml
```

The [download inventory](src/corpora/download_manifest.json) pins source revisions and checksums. Use `--dataset all` to prepare all raw corpora.

- **German 10M** is a deterministic 10% subset of German 108M (10,791,084 words). Sampling preserves document order within each category and truncates the last selected document as needed.
- **Turkish** combines the same BabyLM documents with a deduplicated TurMix stream sampled with seed 42. The 10M TurMix portion is a prefix of the 100M portion. Accept the BabyLM dataset's access conditions and run `uv run --active --no-sync hf auth login` before preparing it.

## Train

From the baseline directory, train on a supported CUDA GPU with an explicit seed:

```bash
uv run --active --no-sync python -B -u -m src.training.train --config configs/English/10M.yaml --seed 42
```

Use 42, 43 or 44 for each configuration. The training seed controls initialization, shuffling and dropout. Runs for the same corpus share the cleaned data, tokenizer and token cache.

For Slurm, run from the **project root** after preparing the raw corpus. Create the log directories and submit the stages in order, waiting for each to finish. Supply your cluster's resource options as described in the [submission guide](../../../README.md#running-and-submission).

```bash
job_dir=models/gpt2/baseline/scripts/English/10M
mkdir -p models/gpt2/baseline/logs/English/10M/{prepare,tokenizer,train}
sbatch "$job_dir/prepare.slurm"
# After cleaning finishes:
sbatch "$job_dir/tokenizer.slurm"
# After tokenizer training finishes:
sbatch "$job_dir/train.slurm" 42
```

## Outputs and tests

Under the baseline directory, each run writes to `results/<Language>/<Size>/seed_<seed>/`. The `final/` directory contains the model and tokenizer, `records/` contains the effective configuration, metrics and run summary, and `checkpoints/` holds training checkpoints. Training protects existing runs against overwrite. For example, the local English 10M export is `results/English/10M/seed_42/final/`.

With the [offline test environment](../../../README.md#offline-tests) active, run from the baseline directory:

```bash
uv run --active --no-sync python -B -m unittest discover -s tests
```
