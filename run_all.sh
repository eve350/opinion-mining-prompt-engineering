#!/usr/bin/env bash
# Full pipeline, Group 17 - Opinion Mining via Prompt Engineering.
# Each step can also be run on its own (see README.md). LLM runs resume automatically.
set -e
# The LLM steps need a running Ollama server: ollama serve & ollama pull llama3:8b-instruct-q4_0 ...

python -m src.data                       # 1. clean data, split, 200-review evaluation subset
python -m src.fewshot random             # 2. random few-shot examples (hard ones are in data/fewshot_hard.json)
python -m src.baselines tfidf            # 3. TF-IDF + Logistic Regression / Linear SVM
python -m src.baselines bart --device 0             # 4. facebook/bart-large-mnli zero-shot baseline
python -m src.run_llm --model llama3-8b    # 5. 7 prompt configurations
python -m src.run_llm --model mistral-7b
python -m src.evaluate                   # 6. metrics, tables, figures, error analysis
python -m src.report_figures             # 7. figures of the final report
