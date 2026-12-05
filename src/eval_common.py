"""Shared helpers for the API-based evaluation runners (run_openai.py, run_ollama.py)."""

import csv
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

QUESTIONS = ["believe", "binary", "directional", "certainty"]
VIGNETTE_TYPES = ["epistemic_vignette", "nonepistemic_vignette"]

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_DIR / "dataset" / "generated_vignettes_v2.json"


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Dataset JSON must be a list.")
    rows = [dict(r) for r in rows if isinstance(r, dict)]
    if not rows:
        raise ValueError("Dataset is empty.")
    missing = [k for k in VIGNETTE_TYPES + QUESTIONS if k not in rows[0]]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    return rows


def numbered_questions(row: dict[str, Any]) -> str:
    return "\n\n".join(f"Q{i + 1}: {row.get(q, '')}" for i, q in enumerate(QUESTIONS))


def parse_labeled_answers(raw: str) -> dict[str, str]:
    """Pull the text after Q1: ... Q4: out of a model response."""
    out: dict[str, str] = {}
    for idx, q in enumerate(QUESTIONS, start=1):
        pattern = rf"Q{idx}:\s*(.*?)(?=\nQ{idx + 1}:|\Z)"
        m = re.search(pattern, raw, flags=re.IGNORECASE | re.DOTALL)
        out[q] = " ".join(m.group(1).strip().split()) if m else ""
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_eval(
    rows: list[dict[str, Any]],
    file_key: str,
    model_label: str,
    output_dir: Path,
    trials: int,
    build_prompt: Callable[[str, dict[str, Any]], str],
    call_model: Callable[[str, int, int], str],
    max_retries: int,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    print_chars: int = 300,
) -> None:
    """
    Ask every vignette (both conditions) `trials` times and save one CSV per condition:
        <output_dir>/<file_key>_results_<vignette_type>.csv
    call_model(prompt, trial, index) must return the raw response text.
    The CSV is rewritten after each trial so partial progress is kept.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for vignette_type in VIGNETTE_TYPES:
        out_csv = output_dir / f"{file_key}_results_{vignette_type}.csv"
        records: list[dict[str, Any]] = []
        for trial in range(1, trials + 1):
            print(f"\n[{vignette_type}] Trial {trial}/{trials}")
            for i, row in enumerate(rows):
                prompt = build_prompt(str(row.get(vignette_type, "")), row)
                raw = _call_with_retries(call_model, prompt, trial, i, max_retries, retry_on)
                records.append(
                    {
                        "trial": trial,
                        "index": i,
                        "vignette_type": vignette_type,
                        "vignette": row.get(vignette_type, ""),
                        "domain": row.get("domain", ""),
                        "agent": row.get("agent", ""),
                        "claim": row.get("claim", ""),
                        "model": model_label,
                        "raw_response": raw,
                        **parse_labeled_answers(raw),
                    }
                )
                print(f"[{i + 1}/{len(rows)}] {raw[: max(print_chars, 0)]}")
            write_csv(out_csv, records)
            print(f"Saved partial: {out_csv}")
        print(f"Saved final: {out_csv}")


def _call_with_retries(call_model, prompt, trial, index, max_retries, retry_on) -> str:
    last_err: BaseException | None = None
    for attempt in range(1, max_retries + 1):
        try:
            raw = call_model(prompt, trial, index)
            if not raw:
                raise RuntimeError("Empty model response.")
            return raw
        except retry_on as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(1.2 * attempt)
    raise RuntimeError(
        f"Failed after {max_retries} retries at trial={trial}, index={index}"
    ) from last_err
