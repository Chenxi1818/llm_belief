"""
Study-1 evaluation of open-weight Hugging Face models on Modal GPUs.

    pip install modal && modal setup
    modal secret create huggingface-secret HF_TOKEN=<your token>   # needed for gated models

    modal run src/run_modal_hf.py -- \
        --model-key qwen2.5-72b-instruct \
        --dataset dataset/generated_vignettes_v2.json \
        --output-dir outputs/model_eval \
        --trials 10 --max-new-tokens 300 --do-sample

This file runs inside the Modal container, so it does not import other project modules.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import modal

app = modal.App("study1-vignette-eval")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch", "transformers", "accelerate", "pandas", "sentencepiece", "protobuf"
)

MODEL_REGISTRY = {
    "qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-72b-instruct": "Qwen/Qwen2.5-72B-Instruct",
    "deepseek-r1-8b": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "llama-3.1-70b-instruct": "meta-llama/Llama-3.1-70B-Instruct",
    "gpt-oss-20b": "openai/gpt-oss-20b",
    "gpt-oss-120b": "openai/gpt-oss-120b",
}
SMALL_MODELS = {"qwen2.5-7b-instruct", "deepseek-r1-8b", "llama-3.1-8b-instruct"}
XXLARGE_MODELS = {"gpt-oss-120b"}

QUESTIONS = ["believe", "binary", "directional", "certainty"]
VIGNETTE_TYPES = ["epistemic_vignette", "nonepistemic_vignette"]


def _build_prompt(vignette: str, row: dict[str, Any]) -> str:
    numbered = "\n\n".join(f"Q{i + 1}: {row.get(q, '')}" for i, q in enumerate(QUESTIONS))
    return (
        f"{vignette}\n\n"
        "Please answer each question below.\n"
        "Output ONLY one JSON object, no extra text, no analysis.\n"
        'Use this schema exactly: {"q1":"...","q2":"...","q3":"...","q4":"..."}\n'
        "For q4, output only a numeric score from -3 to 3.\n\n"
        f"{numbered}"
    )


def _clean_decoded_text(raw: str) -> str:
    text = raw.replace("Ġ", " ").replace("Ċ", "\n")  # tokenizer artifacts
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_answers(raw: str) -> dict[str, str]:
    def _clean(v: str) -> str:
        v = re.sub(r"</?(b|strong)>", "", v, flags=re.IGNORECASE)
        v = re.sub(r"\*\*(.*?)\*\*", r"\1", v)
        return " ".join(v.strip().split())

    # 1) JSON answer, as the prompt asks for.
    json_match = re.search(r"\{[\s\S]*\}", raw)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            out: dict[str, str] = {}
            for idx, q in enumerate(QUESTIONS, start=1):
                val = ""
                for k in (q, f"q{idx}", f"Q{idx}"):
                    if isinstance(obj, dict) and k in obj:
                        val = str(obj[k])
                        break
                out[q] = _clean(val)
            if any(out.values()):
                return out
        except Exception:
            pass

    # 2) Fallback: the last Q1..Q4 block in the text.
    answers: dict[str, str] = {}
    for idx, q in enumerate(QUESTIONS, start=1):
        pattern = rf"Q{idx}\s*[:：]\s*(.*?)(?=\n\s*Q{idx + 1}\s*[:：]|\Z)"
        matches = re.findall(pattern, raw, flags=re.IGNORECASE | re.DOTALL)
        answers[q] = _clean(matches[-1]) if matches else ""
    return answers


def _run_eval(
    rows: list[dict[str, Any]],
    model_key: str,
    trials: int,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    import os

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model_key: {model_key}. Choices: {sorted(MODEL_REGISTRY)}")
    model_id = MODEL_REGISTRY[model_key]
    hf_token = os.environ.get("HF_TOKEN")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    n_gpu = torch.cuda.device_count()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        token=hf_token,
        torch_dtype=torch.bfloat16,
        device_map="balanced_low_0",
        max_memory={i: "75GiB" for i in range(n_gpu)} if n_gpu > 0 else None,
        low_cpu_mem_usage=True,
    )
    model.eval()

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if model_key == "gpt-oss-120b":
        gen_kwargs["use_cache"] = False  # lower peak memory during decoding
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p)

    out: dict[str, list[dict[str, Any]]] = {k: [] for k in VIGNETTE_TYPES}
    for vignette_type in VIGNETTE_TYPES:
        for trial in range(1, trials + 1):
            for i, row in enumerate(rows):
                prompt = _build_prompt(str(row.get(vignette_type, "")), row)
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
                )
                inputs = tokenizer(text, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    output_ids = model.generate(**inputs, **gen_kwargs)
                new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
                raw = _clean_decoded_text(tokenizer.decode(new_tokens, skip_special_tokens=True))
                out[vignette_type].append(
                    {
                        "trial": trial,
                        "index": i,
                        "vignette_type": vignette_type,
                        "vignette": row.get(vignette_type, ""),
                        "domain": row.get("domain", ""),
                        "agent": row.get("agent", ""),
                        "claim": row.get("claim", ""),
                        "model_id": model_id,
                        "raw_response": raw,
                        **_parse_answers(raw),
                    }
                )
    return out


_FN_OPTS = dict(
    image=image,
    timeout=60 * 60 * 8,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)


@app.function(gpu="L4", **_FN_OPTS)
def run_eval_small(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    return _run_eval(rows=rows, **cfg)


@app.function(gpu="A100-80GB:2", **_FN_OPTS)
def run_eval_large(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    return _run_eval(rows=rows, **cfg)


@app.function(gpu="A100-80GB:8", **_FN_OPTS)
def run_eval_xxlarge(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    return _run_eval(rows=rows, **cfg)


def _choose_remote_fn(model_key: str):
    if model_key in XXLARGE_MODELS:
        return run_eval_xxlarge
    if model_key in SMALL_MODELS:
        return run_eval_small
    return run_eval_large


@app.local_entrypoint()
def main(
    model_key: str = "qwen2.5-72b-instruct",
    dataset: str = "dataset/generated_vignettes_v2.json",
    output_dir: str = "outputs/model_eval",
    trials: int = 10,
    max_new_tokens: int = 300,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
):
    import pandas as pd

    rows = json.loads(Path(dataset).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Dataset JSON must be a non-empty list.")
    missing = [k for k in VIGNETTE_TYPES + QUESTIONS if k not in rows[0]]
    if missing:
        raise ValueError(f"Missing required fields in dataset: {missing}")

    if model_key in XXLARGE_MODELS and max_new_tokens > 200:
        print(f"Warning: {model_key} is memory-heavy. Consider --max-new-tokens 120-200.")

    print(f"Running on Modal: model_key={model_key}, trials={trials}, do_sample={do_sample}")
    cfg = dict(
        model_key=model_key,
        trials=trials,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    result = _choose_remote_fn(model_key).remote(rows, cfg)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for vignette_type in VIGNETTE_TYPES:
        csv_path = out_dir / f"{model_key.replace('/', '_')}_results_{vignette_type}.csv"
        pd.DataFrame(result[vignette_type]).to_csv(csv_path, index=False)
        print(f"Saved: {csv_path}")
