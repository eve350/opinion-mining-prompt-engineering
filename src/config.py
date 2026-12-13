"""Central configuration for the Opinion Mining via Prompt Engineering project (Group 17).

Every script imports its paths and constants from here, so one change applies everywhere.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "IMDB_Dataset.csv"          # 50k reviews, columns: review, sentiment
TRAIN_CSV = DATA_DIR / "train.csv"               # cleaned training split (for TF-IDF and few-shot pools)
TEST_FULL_CSV = DATA_DIR / "test_full.csv"       # cleaned full test split
TEST_SUBSET_CSV = DATA_DIR / "test_subset.csv"   # balanced evaluation subset shared by ALL methods
FEWSHOT_RANDOM_JSON = DATA_DIR / "fewshot_random.json"
FEWSHOT_HARD_JSON = DATA_DIR / "fewshot_hard.json"
RESULTS_DIR = ROOT / "results"
PRED_DIR = RESULTS_DIR / "predictions"
FIG_DIR = ROOT / "figures"

# Public mirror of the Kaggle "IMDB Dataset of 50K Movie Reviews" (Maas et al., 2011)
RAW_CSV_URL = ("https://raw.githubusercontent.com/Ankit152/"
               "IMDB-sentiment-analysis/master/IMDB-Dataset.csv")

# ---------------------------------------------------------------- experiment
SEED = 42
TEST_SIZE_PER_CLASS = 100        # 100 positive + 100 negative = 200 reviews (25 + 25 in the proposal)
LABELS = ["positive", "negative"]
INVALID = "invalid"

# Long reviews are shortened in the same way for every method (LLMs, BART, TF-IDF on the subset)
# so that all methods see exactly the same text and prompts fit in a 4k context window.
MAX_WORDS = 500                  # reviews longer than this are cut ...
HEAD_WORDS, TAIL_WORDS = 300, 200  # ... to their first 300 and last 200 words (verdicts are often at the end)

# Few-shot pool: only short training reviews, so random and hard examples have the same length budget
FEWSHOT_MIN_WORDS, FEWSHOT_MAX_WORDS = 25, 120
N_SHOTS_PER_CLASS = 3            # 3 positive + 3 negative = 6 examples

# ---------------------------------------------------------------- generation
GEN_PARAMS = {
    "temperature": 0.0,          # greedy decoding -> deterministic, reproducible outputs
    "max_tokens_label": 5,       # direct-answer prompts only need one word
    "max_tokens_cot": 80,        # CoT prompts: one short cue sentence + the label line
    "n_ctx": 4096,
}

# Local models, all 4-bit (Q4_0) quantised.
#  "ollama": tag in the Ollama library (default backend, used on Google Colab GPU)
#  "file":   GPT4All catalogue file name (GPT4All backend, desktop use)
#  "hf_id":  Hugging Face id (optional transformers backend, needs a large GPU and HF access)
MODELS = {
    "llama3-8b": {
        "display": "Llama3 8B Instruct",
        "ollama": "llama3:8b-instruct-q4_0",
        "file": "Meta-Llama-3-8B-Instruct.Q4_0.gguf",
        "hf_id": "meta-llama/Meta-Llama-3-8B-Instruct",
    },
    "mistral-7b": {
        "display": "Mistral 7B Instruct",
        "ollama": "mistral:7b-instruct-q4_0",
        "file": "mistral-7b-instruct-v0.1.Q4_0.gguf",
        "hf_id": "mistralai/Mistral-7B-Instruct-v0.3",
    },
}
OLLAMA_URL = "http://127.0.0.1:11434"

BART_MODEL_ID = "facebook/bart-large-mnli"
