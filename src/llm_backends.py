"""Step 5 - Local LLM backends.

* OllamaBackend (default): talks to a local Ollama server (llama.cpp engine, GGUF 4-bit models,
  CPU or GPU). Ollama applies each model's chat template. This is the backend used on Colab.
* GPT4AllBackend: runs quantised GGUF models on CPU or GPU through the GPT4All
  Python API. The model's own chat template (Llama 3 / Mistral) is applied by chat_session.
* TransformersBackend (optional): Hugging Face transformers with tokenizer.apply_chat_template.
  Needs a GPU with about 16 GB of memory and access to the gated Llama 3 weights.
* MockBackend: keyword rules, no model. Only used to test the pipeline end to end
  (python -m src.run_llm --backend mock). Its numbers are NOT experimental results.

All backends expose generate(system, user, max_tokens) -> str with greedy decoding.
"""
import json
import re
import time
import urllib.error
import urllib.request

from src import config as C


class OllamaBackend:
    """Ollama HTTP API. Only one model is kept on the GPU at a time (the T4 has 15 GB), and
    a request that fails with a server error is retried (Ollama restarts its runner)."""

    def __init__(self, model_key: str, device: str = "cuda"):
        self.tag = C.MODELS[model_key]["ollama"]
        for other in C.MODELS.values():                      # free the GPU from the other model
            if other["ollama"] != self.tag:
                try:
                    self._post("/api/generate", {"model": other["ollama"], "keep_alive": 0})
                except Exception:
                    pass
        self.generate("You are a helpful assistant.", "Say OK.", 2)   # warm-up: loads the model

    def _post(self, route: str, body: dict) -> dict:
        req = urllib.request.Request(f"{C.OLLAMA_URL}{route}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def generate(self, system: str, user: str, max_tokens: int) -> str:
        body = {"model": self.tag, "stream": False, "keep_alive": "60m",
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "options": {"temperature": C.GEN_PARAMS["temperature"], "top_k": 1, "seed": C.SEED,
                            "num_predict": max_tokens, "num_ctx": C.GEN_PARAMS["n_ctx"]}}
        for attempt in range(4):
            try:
                return self._post("/api/chat", body)["message"]["content"]
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                print(f"  Ollama error {e.code} (attempt {attempt + 1}/4): {detail}", flush=True)
                time.sleep(10 * (attempt + 1))
            except urllib.error.URLError as e:
                print(f"  Ollama not reachable (attempt {attempt + 1}/4): {e}", flush=True)
                time.sleep(10 * (attempt + 1))
        raise RuntimeError("Ollama failed 4 times on the same review; restart Ollama and run again.")


class GPT4AllBackend:
    def __init__(self, model_key: str, device: str = "cpu"):
        from gpt4all import GPT4All
        spec = C.MODELS[model_key]
        # device: "cpu", "gpu" (Vulkan), "cuda", or "kompute"
        self.model = GPT4All(spec["file"], device=device, n_ctx=C.GEN_PARAMS["n_ctx"],
                             allow_download=True, verbose=False)

    def generate(self, system: str, user: str, max_tokens: int) -> str:
        # A fresh chat session per review: no memory between reviews.
        with self.model.chat_session(system_prompt=system):
            return self.model.generate(user, max_tokens=max_tokens,
                                       temp=C.GEN_PARAMS["temperature"], top_k=1, top_p=1.0)


class TransformersBackend:
    def __init__(self, model_key: str, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        hf_id = C.MODELS[model_key]["hf_id"]
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(hf_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_id, torch_dtype=torch.bfloat16, device_map="auto" if device == "cuda" else None)
        self.model.eval()
        self.supports_system = "mistral" not in hf_id.lower()   # Mistral v0.1 template has no system role

    def generate(self, system: str, user: str, max_tokens: int) -> str:
        if self.supports_system:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        else:
            messages = [{"role": "user", "content": f"{system}\n\n{user}"}]
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True,
                                           return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


class MockBackend:
    """Counts a few polar words. For pipeline testing only."""
    POS = re.compile(r"\b(great|good|best|love|loved|excellent|enjoy|enjoyed|wonderful|fun)\b", re.I)
    NEG = re.compile(r"\b(bad|worst|boring|awful|waste|terrible|poor|stupid|horrible)\b", re.I)

    def __init__(self, model_key: str, device: str = "cpu"):
        pass

    def generate(self, system: str, user: str, max_tokens: int) -> str:
        review = user.split("to classify ###", 1)[-1]
        p, n = len(self.POS.findall(review)), len(self.NEG.findall(review))
        label = "neutral" if p == n else ("positive" if p > n else "negative")
        return f"Cues: keyword count.\nLabel: {label}" if "Cues:" in user else label.capitalize()


BACKENDS = {"ollama": OllamaBackend, "gpt4all": GPT4AllBackend, "transformers": TransformersBackend, "mock": MockBackend}
