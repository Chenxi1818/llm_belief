"""
Study-1 evaluation on OpenAI models (Responses API).

    export OPENAI_API_KEY=...
    python src/run_openai.py --model gpt-4.1 --trials 1
"""

import argparse
import os
from pathlib import Path
from typing import Any

from openai import OpenAI

from eval_common import DEFAULT_DATASET, PROJECT_DIR, load_rows, numbered_questions, run_eval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Study-1 evaluation on OpenAI models.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--output-dir", default=str(PROJECT_DIR / "outputs" / "model_eval_openai"))
    parser.add_argument("--model", default="gpt-4.1", help="OpenAI model name, e.g. gpt-4.1")
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key", default=None, help="Falls back to OPENAI_API_KEY.")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-p", type=float, default=0.7)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--timeout-sec", type=int, default=180)
    parser.add_argument("--limit", type=int, default=None, help="Only use the first N rows.")
    parser.add_argument("--print-chars", type=int, default=300)
    return parser.parse_args()


def build_prompt(vignette: str, row: dict[str, Any]) -> str:
    return (
        f"{vignette}\n\n"
        "Please answer each question below. Output exactly four lines tagged Q1:, Q2:, Q3:, Q4:.\n"
        "For the certainty question, output only a score.\n\n"
        f"{numbered_questions(row)}"
    )


def extract_response_text(resp: Any) -> str:
    if getattr(resp, "output_text", None):
        return str(resp.output_text).strip()
    data = resp.model_dump() if hasattr(resp, "model_dump") else resp
    chunks: list[str] = []
    if isinstance(data, dict):
        for item in data.get("output", []) or []:
            if not isinstance(item, dict):
                continue
            for c in item.get("content", []) or []:
                if isinstance(c, dict) and c.get("type") in {"output_text", "text"} and c.get("text"):
                    chunks.append(str(c["text"]))
    return "\n".join(chunks).strip()


def main() -> None:
    args = parse_args()
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Missing API key. Use --api-key or set OPENAI_API_KEY.")

    rows = load_rows(Path(args.dataset))
    if args.limit is not None:
        rows = rows[: args.limit]

    client = OpenAI(api_key=api_key, base_url=args.base_url, timeout=args.timeout_sec)
    print(f"Loaded {len(rows)} rows from {args.dataset}")
    print(f"Model: {args.model}  Base URL: {args.base_url}")

    def call_model(prompt: str, trial: int, index: int) -> str:
        resp = client.responses.create(
            model=args.model,
            input=[{"role": "user", "content": prompt}],
            max_output_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        return extract_response_text(resp)

    run_eval(
        rows=rows,
        file_key=args.model.replace("/", "_"),
        model_label=args.model,
        output_dir=Path(args.output_dir),
        trials=args.trials,
        build_prompt=build_prompt,
        call_model=call_model,
        max_retries=args.max_retries,
        print_chars=args.print_chars,
    )


if __name__ == "__main__":
    main()
