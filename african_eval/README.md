# FineOPUS African-language experiments

These scripts compare FineOPUS Stage 6, NLLB and the MaLA bilingual corpus on 20 African languages by their effect on a fine-tuned model. For each base model and corpus, one LoRA adapter is trained on 50,000 sampled English-target pairs per language in both directions, then evaluated on FLORES-200 devtest.

The 20 languages are Hausa, Yoruba, Igbo, Swahili, Amharic, Zulu, Xhosa, Kinyarwanda, Somali, Tigrinya, Wolof, Bambara, Fon, Ewe, Lingala, Twi, Shona, Luganda, Tswana and Chichewa (see [langs.py](langs.py)). The two base models are Qwen3-4B-Base and AfriqueQwen-4B, a pretrained checkpoint that covers 13 of the 20 languages.

## Setup

Python 3.12 with CUDA 12.8 and the versions in [requirements.txt](requirements.txt). The model and dataset revisions used are in [data_revisions.txt](data_revisions.txt). The `slurm/` scripts were written for a SLURM cluster with one GPU per job, so partitions and time limits will need adjusting.

```bash
export FINEOPUS_REPO=/path/to/FineOPUS        # this repository
export FINEOPUS_AF_ROOT=/path/to/workdir      # data/, models/, results/ and logs/ go here
python -m pip install -r requirements.txt
```

## Pipeline

1. **FLORES-200.** Writes the benchmark layout that `evaluation/mt_eval.py` expects.

   ```bash
   python prepare_flores.py --data-root $FINEOPUS_AF_ROOT/data/benchmarks
   ```

2. **Sample the corpora.** `sample_corpora.py` reads `MaLA-LM/FineOPUS-Filtered-Stage6`, the NLLB rows of `MaLA-LM/FineOPUS-Original` and `MaLA-LM/mala-bilingual-translation-corpus`. Every unique pair gets a seeded hash (seed 1234) and the 50,000 smallest hashes are kept, so the sample does not depend on row order. Pairs that exactly match a FLORES-200 dev or devtest sentence are removed from every corpus. Each language is capped at the smallest count available across the three corpora, which was 50,000 for all 20 languages. Kinyarwanda, Somali and Chichewa were sampled after their Stage 6 pairs were uploaded, so they use a newer Stage 6 revision than the other 17 (see `data_revisions.txt`).

   ```bash
   cd slurm && mkdir -p logs
   sbatch sample.sbatch
   ```

3. **Train and evaluate.** From `slurm/`, `run_all.sh` evaluates the base model, trains one adapter per corpus and evaluates each, then runs the extra scoring.

   ```bash
   bash run_all.sh qwen3_4b_base Qwen/Qwen3-4B-Base
   bash run_all.sh afriqueqwen_4b McGill-NLP/AfriqueQwen-4B
   ```

Results are written to `$FINEOPUS_AF_ROOT/results/<run_tag>/` as per-language tables for chrF++, BLEU, COMET, AfriCOMET and SSA-COMET, plus paired bootstrap tests against Stage 6.

## Training

[train_lora.py](train_lora.py) trains one model per corpus on both directions of all languages, about two million examples. LoRA rank 32, alpha 64, dropout 0.05, applied to all linear layers. Learning rate 2e-4 with a cosine schedule and 3% warmup, per-device batch 8 with 4 accumulation steps, maximum length 256 tokens, bf16, one epoch, seed 1234. The loss is on the target tokens only.

Training and evaluation share one prompt, imported from `evaluation/mt_eval.py`, with no examples during training:

```
Translate from {source} to {target}. Output only the translation.

{source}: {text}
{target}:
```

## Evaluation

`evaluation/mt_eval.py` runs vLLM with greedy decoding, at most 256 new tokens, stopping at a newline, on the 1,012 FLORES-200 devtest sentences per direction. `FEW_SHOT=0` (the default in `slurm/eval.sbatch`) uses the training prompt. `FEW_SHOT=3` adds three FLORES dev examples to the prompt. In our runs, models trained without examples scored much lower when tested with three examples, so the two settings should not be compared with each other.

[score_extra.py](score_extra.py) adds AfriCOMET (`masakhane/africomet-stl-1.1`) and SSA-COMET (`McGill-NLP/ssa-comet-mtl`) and a paired bootstrap against Stage 6 (1,000 resamples, p < 0.05, not corrected for multiple comparisons).

## Results

chrF++ for every language and direction is in [results/chrf_all_languages_no_examples.csv](results/chrf_all_languages_no_examples.csv) and [results/chrf_all_languages_3shot.csv](results/chrf_all_languages_3shot.csv). Means over the 20 languages with no examples in the prompt, English to African / African to English:

| System | Qwen3-4B-Base | AfriqueQwen-4B |
| --- | ---: | ---: |
| Base model, no training | 6.9 / 21.1 | 27.9 / 33.7 |
| Stage 6 | 23.3 / 34.8 | 29.2 / 39.8 |
| MaLA | 20.0 / 33.6 | 26.8 / 38.4 |
| NLLB | 19.4 / 32.8 | 26.0 / 37.0 |

Stage 6 is ahead of MaLA in 37 of 40 language-direction pairs on Qwen3-4B-Base and 38 of 40 on AfriqueQwen-4B. The exceptions involve Hausa and Xhosa.

## Data issues found in the samples

These come from the 50,000-pair samples, not from the original shards.

- Hausa: about 32% of Stage 6 targets are mostly Cyrillic characters. NLLB has none, MaLA about 4%.
- Xhosa: one Stage 6 target appears 23,456 times in 50,000 pairs.
- Targets that repeat across five or more English sentences: Fon 37.6% in Stage 6 against 20.2% in the others, Kinyarwanda 32.4% against 0%.
- MaLA overlaps with NLLB by at least 93% for Bambara, Fon, Ewe, Twi, Lingala, Wolof and Xhosa.
