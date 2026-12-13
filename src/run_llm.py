"""Step 6 - Run the local LLMs on the evaluation subset.

Every (model, prompt configuration) pair writes one JSON Lines file in results/predictions/,
one line per review, appended as soon as the review is processed. If the run is interrupted,
launching the same command again skips the reviews already done (resume).

Usage examples:
    (Ollama must be running: `ollama serve`, and the models pulled: `ollama pull llama3:8b-instruct-q4_0`)
    python -m src.run_llm --model llama3-8b                       # all 7 configurations
    python -m src.run_llm --model mistral-7b --configs ZS ZS-CTX  # a selection
    python -m src.run_llm --model llama3-8b --limit 20
    python -m src.run_llm --model llama3-8b --backend gpt4all --device gpu
    python -m src.run_llm --model llama3-8b --backend mock        # pipeline test, no model
"""
import argparse
import json
import platform
import time

from src import config as C
from src.data import load_subset
from src.llm_backends import BACKENDS
from src.parsing import parse_output
from src.prompts import CONFIGS, SYSTEM_PROMPT, build_user_prompt


def pred_path(method: str, config_code: str):
    return C.PRED_DIR / f"{method}__{config_code}.jsonl"


def done_ids(path) -> set:
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--backend", default="ollama", choices=list(BACKENDS))
    ap.add_argument("--device", default="cuda", help="used by gpt4all / transformers only")
    ap.add_argument("--limit", type=int, default=None, help="only the first N reviews (quick tests)")
    args = ap.parse_args()

    subset = load_subset()
    if args.limit:
        subset = subset.head(args.limit)
    method = args.model if args.backend != "mock" else f"mock-{args.model}"
    C.PRED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {C.MODELS[args.model]['display']} with backend '{args.backend}' on {args.device} ...")
    t0 = time.perf_counter()
    llm = BACKENDS[args.backend](args.model, args.device)
    print(f"Model loaded in {time.perf_counter() - t0:.1f} s")

    meta = {"model": args.model, "backend": args.backend, "device": args.device,
            "machine": platform.platform(), "processor": platform.processor(),
            "gen_params": C.GEN_PARAMS}
    (C.RESULTS_DIR / f"run_meta__{method}.json").write_text(json.dumps(meta, indent=2))

    for code in args.configs:
        cfg = CONFIGS[code]
        path = pred_path(method, code)
        skip = done_ids(path)
        todo = subset[~subset["id"].isin(skip)]
        print(f"[{method} | {code}] {len(skip)} already done, {len(todo)} to go")
        max_tokens = C.GEN_PARAMS["max_tokens_cot" if cfg.cot else "max_tokens_label"]
        with path.open("a", encoding="utf-8") as f:
            for i, row in enumerate(todo.itertuples(), 1):
                user = build_user_prompt(cfg, row.text_model)
                t = time.perf_counter()
                raw = llm.generate(SYSTEM_PROMPT, user, max_tokens)
                seconds = time.perf_counter() - t
                rec = {"id": row.id, "label": row.label, "method": method, "config": code,
                       "raw": raw, "seconds": round(seconds, 3), **parse_output(raw, cfg.cot)}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if i % 10 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}  last: {seconds:.1f} s  -> {rec['pred']}")


if __name__ == "__main__":
    main()
