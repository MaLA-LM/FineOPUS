# FineOPUS MarianMT experiments

These scripts train one bilingual Marian Transformer from scratch per English-to-target direction and corpus. Each of the 77 runs uses a fixed sample of 1,000,000 sentence pairs, a shared initialization (seed 1111), and a global batch of 2,560 pairs. Checkpoint selection uses target-token cross-entropy on FLORES-200 dev every 1,000 updates with a patience of ten checks.

## Download the trained models

All 77 checkpoints (seven corpora by eleven target languages) are available at [MaLA-LM/FineOPUS-MarianMT](https://huggingface.co/MaLA-LM/FineOPUS-MarianMT). Each one is in a `<corpus>/eng-<target>` subfolder, where the corpus is `stage1`, `stage2`, `stage3`, `stage4`, `stage6`, `mala`, or `nllb`. The model card lists the target languages and shows how to load a checkpoint directly with Transformers.

Download one model, or remove `allow_patterns` to download all 77:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    "MaLA-LM/FineOPUS-MarianMT",
    allow_patterns="stage6/eng-spa_Latn/*",
    local_dir="models/FineOPUS-MarianMT",
)
```

## Inputs and environment

Run the commands from `marianmt/` with Python 3.12 and a CUDA-enabled PyTorch installation. The experiments used PyTorch 2.10, Transformers 4.57.6 and BF16-capable GPUs with NCCL.

```bash
python -m pip install -r requirements.txt
```

Supply one directory per corpus under `data/`. The directory names can be `FineOPUS-Filtered-Stage1`, `FineOPUS-Filtered-Stage2`, `FineOPUS-Filtered-Stage3`, `FineOPUS-Filtered-Stage4`, `FineOPUS-Filtered-Stage6`, `MaLA_Bi`, and `NLLB`. Each directory contains one Parquet file per language pair or a pair directory containing Parquet shards. For example, `data/FineOPUS-Filtered-Stage6/eng_Latn-spa_Latn.parquet` has string columns `source_text` and `target_text`. The discovery script also accepts reverse directions and explicit mappings such as `--dir mala=MaLA_Bi`.

Place FLORES-200 under `eval/flores200_dataset/`. See [validation_sets.tsv](configs/validation_sets.tsv) for dev paths and [eval_sets.tsv](configs/eval_sets.tsv) for devtest paths. Training and evaluation corpora are supplied separately.

## Train one model

This example prepares the seven English-to-Spanish conditions and trains Stage 6 on four GPUs. The tokenizer uses 200,000 pairs from each of Stages 1–4, MaLA-Bi and NLLB. Stage 6 shares that tokenizer. The model uses a joint 64,001-entry vocabulary including padding.

```bash
python scripts/01_discover_data.py --data-root data --languages spa_Latn
python scripts/02_build_tokenizers.py --inventory manifests/inventory.tsv --languages spa_Latn
python scripts/03_build_manifest.py --languages spa_Latn --world-size 4 \
  --per-device-batch-size 640 --micro-batch-size 64 \
  --output manifests/train.tsv --tag-prefix marian-w4
python scripts/04_create_initial_model.py
python scripts/05_preflight.py --manifest manifests/train.tsv
torchrun --standalone --nproc-per-node=4 scripts/train_marian_exp1_microbatch.py \
  --manifest manifests/train.tsv --row-id 6
```

The example writes the best checkpoint and tokenizer to `runs/marian-w4/eng-spa_Latn-stage6-n1000000/final_model/`. To run all directions, omit `--languages spa_Latn` from all three preparation commands and launch one training job for each row in the resulting manifest. Use its `row_id`, `language`, and `condition` columns to select a run. Use a distinct tag prefix for a new experiment, since the trainer resumes existing checkpoints.

## Match the original sampling configuration

The sampler partitions the ordered corpus by distributed rank, selects fixed ranges with base seed 42, then reshuffles the ranges between passes. Reproducing the exact samples requires the same source rows, shard order, row order, and world size.

| Directions and conditions | GPUs | Pairs per GPU | Training script |
| --- | ---: | ---: | --- |
| Spanish, German, Romanian, Bulgarian on Stages 1–4, MaLA-Bi, and NLLB | 40 | 64 | `train_marian_exp1.py` |
| All other runs, including every Stage 6 model | 4 | 640 in microbatches of 64 | `train_marian_exp1_microbatch.py` |

For the 40-GPU configuration, build a separate manifest with `--world-size 40 --per-device-batch-size 64 --output manifests/train40.tsv --tag-prefix marian-w40`. Launch `scripts/train_marian_exp1.py` via distributed `torchrun` on ten four-GPU nodes, with a shared rendezvous endpoint and the selected row of that manifest.

## Evaluate

The following example uses the English-to-Spanish checkpoint above. The decoder uses five beams and allows up to 256 generated tokens. Use separate output directories for FLORES-200 devtest, NTREX-128, and sentence-level BOUQuET.

```bash
python scripts/evaluate_model.py --manifest manifests/train.tsv --row-id 6 \
  --source eval/flores200_dataset/devtest/eng_Latn.devtest \
  --reference eval/flores200_dataset/devtest/spa_Latn.devtest \
  --output-dir outputs/spa-stage6-flores
```

The evaluator writes hypotheses and sacreBLEU scores. For reference-based COMET, run the following command in a separate environment with `unbabel-comet==2.2.7` installed. It adds the system score to the same evaluation JSON.

```bash
python scripts/score_comet.py \
  --source eval/flores200_dataset/devtest/eng_Latn.devtest \
  --reference eval/flores200_dataset/devtest/spa_Latn.devtest \
  --hypothesis outputs/spa-stage6-flores/hypotheses.txt \
  --evaluation-json outputs/spa-stage6-flores/evaluation.json \
  --model-cache .cache/comet --model Unbabel/wmt22-comet-da
```

Use the Brazilian Portuguese split for Portuguese BOUQuET. For Arabic, score the same translations separately against `apc_Arab` and `arz_Arab`, then average their scores per metric.
