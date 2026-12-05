"""
Study-1 evaluation through an Ollama endpoint (local or Ollama cloud models).

    python src/run_ollama.py --model-key gpt-oss-120b --trials 10
    # hosted endpoints that need auth: set OLLAMA_API_KEY or pass --api-key
"""

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from eval_common import DEFAULT_DATASET, PROJECT_DIR, load_rows, numbered_questions, run_eval

# Project model keys -> Ollama model tags.
MODEL_REGISTRY = {
    "qwen2.5-72b-instruct": "qwen2.5:72b-instruct",
    "llama-3.1-8b-instruct": "llama3.1:8b-instruct",
    "llama-3.1-70b-instruct": "llama3.1:70b-instruct",
    "gpt-oss-20b": "gpt-oss:20b",
    "gpt-oss-120b": "gpt-oss:120b-cloud",
    "deepseek-v3.1-671b-cloud": "deepseek-v3.1:671b-cloud",
    "deepseek-r1-8b": "deepseek-r1:8b",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Study-1 evaluation via the Ollama API.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--output-dir", default=str(PROJECT_DIR / "outputs" / "model_eval_cloud"))
    parser.add_argument("--base-url", default="http://localhost:11434")
    parser.add_argument("--model-key", default="gpt-oss-120b", choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--model", default=None, help="Explicit Ollama tag. Overrides --model-key.")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-sec", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--api-key", default=None, help="Falls back to OLLAMA_API_KEY.")
    parser.add_argument("--debug-response", action="store_true", help="Print the raw API JSON.")
    parser.add_argument("--limit", type=int, default=None, help="Only use the first N rows.")
    parser.add_argument("--print-chars", type=int, default=400)
    return parser.parse_args()


def build_prompt(vignette: str, row: dict[str, Any]) -> str:
    return (
        f"{vignette}\n\n"
        "Please answer each question below. Do NOT output analysis or reasoning.\n"
        "Output exactly four lines tagged Q1:, Q2:, Q3:, Q4:.\n"
        "For the certainty question, output only a score.\n\n"
        f"{numbered_questions(row)}"
    )


def ollama_chat(args: argparse.Namespace, model: str, api_key: str | None, prompt: str, seed: int) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": "low",
        "options": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "num_predict": args.max_new_tokens,
            "seed": seed,
        },
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url=args.base_url.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=args.timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if args.debug_response:
        print("DEBUG response:", json.dumps(data, ensure_ascii=False, indent=2)[:3000])
    return extract_text(data)


def extract_text(data: Any) -> str:
    """Handles Ollama chat, Ollama generate and OpenAI-style response shapes."""
    if isinstance(data, dict):
        message = data.get("message")
        if isinstance(message, dict) and message.get("content") is not None:
            content = str(message.get("content", "")).strip()
            if content:
                return content
            thinking = str(message.get("thinking", "")).strip()
            if thinking:
                return thinking
        if data.get("response") is not None:
            return str(data["response"]).strip()
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            c0 = choices[0]
            if isinstance(c0.get("message"), dict) and c0["message"].get("content") is not None:
                return str(c0["message"]["content"]).strip()
            if c0.get("text") is not None:
                return str(c0["text"]).strip()
        if data.get("error"):
            raise RuntimeError(f"API error: {data.get('error')}")
    raise RuntimeError(f"Unrecognized API response schema: {str(data)[:500]}")


def main() -> None:
    args = parse_args()
    model = args.model or MODEL_REGISTRY[args.model_key]
    api_key = args.api_key or os.environ.get("OLLAMA_API_KEY")

    rows = load_rows(Path(args.dataset))
    if args.limit is not None:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} rows from {args.dataset}")
    print(f"Model: {model}  Endpoint: {args.base_url}  Auth: {'on' if api_key else 'off'}")

    def call_model(prompt: str, trial: int, index: int) -> str:
        return ollama_chat(args, model, api_key, prompt, seed=args.seed + trial + index)

    run_eval(
        rows=rows,
        file_key=args.model_key,
        model_label=model,
        output_dir=Path(args.output_dir),
        trials=args.trials,
        build_prompt=build_prompt,
        call_model=call_model,
        max_retries=args.max_retries,
        retry_on=(urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError),
        print_chars=args.print_chars,
    )


if __name__ == "__main__":
    main()
