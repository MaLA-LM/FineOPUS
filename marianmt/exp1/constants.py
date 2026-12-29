from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
DATA_ROOT_DEFAULT = ROOT_DEFAULT / "data"

LANGUAGES = [
    "spa_Latn",
    "fra_Latn",
    "deu_Latn",
    "zho_Hans",
    "ara_Arab",
    "ita_Latn",
    "rus_Cyrl",
    "por_Latn",
    "ell_Grek",
    "ron_Latn",
    "bul_Cyrl",
]

TOKENIZER_CONDITIONS = ["stage1", "stage2", "stage3", "stage4", "mala", "nllb"]

CONDITIONS = [*TOKENIZER_CONDITIONS, "stage6"]

CONDITION_HINTS = {
    "stage6": ["FineOPUS-Filtered-Stage6", "stage6"],
    "stage1": ["FineOPUS-Filtered-Stage1", "stage1"],
    "stage2": ["FineOPUS-Filtered-Stage2", "stage2"],
    "stage3": ["FineOPUS-Filtered-Stage3", "stage3"],
    "stage4": ["FineOPUS-Filtered-Stage4", "stage4"],
    "mala": ["MaLA", "mala"],
    "nllb": ["NLLB", "nllb"],
}

# Reproducibility / architecture / optimizer settings.
SAMPLING_SEED = 42
MODEL_SEED = 1111
PER_DEVICE_BATCH_SIZE = 64
GRADIENT_ACCUMULATION_STEPS = 1
MAX_LENGTH = 256
LEARNING_RATE = 3e-4
WARMUP_STEPS = 4000
LABEL_SMOOTHING = 0.1
SAVE_STEPS = 1000

# Fixed-budget v4 convergence control.
# These are update-based, NOT epoch-based. The fixed sampled training pool is
# cycled and deterministically reshuffled as often as needed. A formal run
# completes only after validation-based early stopping fires.
VALIDATION_INTERVAL_UPDATES = 1000
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MIN_DELTA = 0.0
VALIDATION_BATCH_SIZE = 64
VALIDATION_METRIC = "token_ce"
MAX_UPDATES = 100000  # safety guard only; reaching it is treated as non-convergence
