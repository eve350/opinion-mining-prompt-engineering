# Opinion Mining via Prompt Engineering — Group 17

Introduction to Web Mining, Capstone Project (HUST).
Eve CASSAN, Justine COLLIN, Kenza BOUAZA, Rime MAAROUFI.

We test whether small local LLMs (Llama3 8B Instruct and Mistral 7B Instruct, 4-bit, run locally
with Ollama) can classify IMDB movie reviews as positive or negative with prompt engineering only,
and we compare them with three baselines: TF-IDF + Logistic Regression, TF-IDF + Linear SVM,
and facebook/bart-large-mnli.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The LLMs run with [Ollama](https://ollama.com) (llama.cpp engine, works on CPU and GPU):

```bash
ollama serve &
ollama pull llama3:8b-instruct-q4_0
ollama pull mistral:7b-instruct-q4_0
```

On Google Colab, simply open `WebMining_Group17_colab.ipynb` and click *Run all* (T4 GPU).
GPT4All (`--backend gpt4all`) and Hugging Face transformers (`--backend transformers`) are also supported.
BART-large-MNLI (1.6 GB) is downloaded from Hugging Face the first time.

## Run everything

```bash
./run_all.sh                 # needs a running Ollama server with both models pulled
```

## Step by step

| Step | Command | Output |
|---|---|---|
| 1. Data | `python -m src.data` | `data/train.csv`, `data/test_full.csv`, `data/test_subset.csv` |
| 2. Few-shot examples | `python -m src.fewshot random` | `data/fewshot_random.json` (hard set: `data/fewshot_hard.json`, chosen by hand from `python -m src.fewshot candidates`) |
| 3. TF-IDF baselines | `python -m src.baselines tfidf` | predictions + `results/tfidf_details.json` |
| 4. BART baseline | `python -m src.baselines bart --device 0` | predictions (`--device -1` = CPU) |
| 5. LLMs | `python -m src.run_llm --model llama3-8b` | one `.jsonl` per configuration in `results/predictions/` |
| 6. Evaluation | `python -m src.evaluate` then `python -m src.report_figures` | `results/metrics.csv`, `metrics_table.md`, `errors.csv`, `error_categories.csv`, `mcnemar_vs_tfidf.csv`, `figures/*.png` |

Useful options for step 5: `--configs ZS FS-H-CTX` (subset of configurations),
`--limit 20` (quick test), `--backend gpt4all --device gpu`, `--backend transformers` (Hugging Face, GPU),
`--backend mock` (tests the pipeline without any model; delete the `mock-*` files afterwards).
An interrupted run restarts where it stopped.

## Prompt configurations

| Code | Paradigm | Examples | Domain context | Output |
|---|---|---|---|---|
| ZS | zero-shot | – | no | label |
| ZS-CTX | zero-shot | – | yes | label |
| FS-R | few-shot | 6 random | no | label |
| FS-R-CTX | few-shot | 6 random | yes | label |
| FS-H-CTX | few-shot | 6 hard (sarcasm, negation, mixed) | yes | label |
| COT-ZS-CTX | zero-shot | – | yes | cues + label |
| COT-FS-H-CTX | few-shot | 6 hard with cues | yes | cues + label |

Print all prompts with `python -m src.prompts`.

## Time budget

Each configuration = 200 generations. On a laptop CPU, a Q4 8B model can take several seconds per
review (longer for few-shot and CoT prompts), so a full model run (7 × 200) can take several
hours: run it overnight or on a GPU, and split the work between group members with `--configs`
(prediction files can then be merged in `results/predictions/`).

## Reproducibility

Seed 42 everywhere, greedy decoding (temperature 0), fixed evaluation subset and fixed few-shot
files committed in `data/`. Hardware and generation settings are saved in `results/run_meta__*.json`.
