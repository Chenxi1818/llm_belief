"""
Turn raw model answers into the coded table used by the R analysis.

For each model it reads
    <model>_results_epistemic_vignette.csv
    <model>_results_nonepistemic_vignette.csv
from the first input directory that has them, and writes
    <out-dir>/<model>_decoded_reg.csv

Run from the project root:
    python src/decode_results.py
    python src/decode_results.py --models gpt-4.1 gpt-4.1-nano
"""

import argparse
import re
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

DEFAULT_MODELS = [
    "qwen2.5-7b-instruct",
    "qwen2.5-72b-instruct",
    "gpt-oss-20b",
    "gpt-oss-120b",
    "llama-3.1-8b-instruct",
    "llama-3.1-70b-instruct",
    "deepseek-r1-8b",
    "deepseek-v3.1-671b-cloud",
    "gpt-4.1",
    "gpt-3.5-turbo",
    "gpt-4.1-nano",
]

DEFAULT_INPUT_DIRS = [
    PROJECT_DIR / "outputs" / "model_eval",
    PROJECT_DIR / "outputs" / "model_eval_cloud",
    PROJECT_DIR / "outputs" / "model_eval_openai",
]


def _last_match_code(text: str, patterns: list[tuple[str, int]]):
    """Return the code of whichever pattern matches last in the text, or None."""
    hits = []
    for pattern, code in patterns:
        hits += [(m.start(), code) for m in re.finditer(pattern, text)]
    if not hits:
        return None
    return max(hits, key=lambda h: h[0])[1]


def _lower(value) -> str:
    return value.lower() if isinstance(value, str) else ""


def decode(row: pd.Series) -> pd.Series:
    out = {}

    # condition: 0 = epistemic, 1 = nonepistemic
    vt = _lower(row["vignette_type"])
    if "nonepistemic_vignette" in vt:
        out["condition_code"] = 1
    elif "epistemic_vignette" in vt:
        out["condition_code"] = 0
    else:
        out["condition_code"] = None

    # believes: 0 = thinks, 1 = believes (last one mentioned wins)
    out["believe_code"] = _last_match_code(
        _lower(row["believe"]), [(r"\bthinks?\b", 0), (r"\bbelieves?\b", 1)]
    )

    # binary: 0 = yes (probabilistic), 1 = no (binary)
    out["binary_code"] = _last_match_code(
        _lower(row["binary"]), [(r"\byes\b", 0), (r"\bno\b", 1)]
    )

    # directional: 0 = "decided whether", 1 = "decided to"
    out["directional_code"] = _last_match_code(
        _lower(row["directional"]),
        [
            (r"\bdecided?\s+whether\b", 0),
            (r"\bdecides?\s+to\b|\bdecided\s+to\b", 1),
        ],
    )

    # certainty: last number in [-3, 3]
    cert = row["certainty"]
    if isinstance(cert, str):
        nums = re.findall(r"-?[0-3]", cert)
        out["certainty_score"] = int(nums[-1]) if nums else None
    else:
        out["certainty_score"] = cert if pd.notna(cert) else None

    return pd.Series(out)


def find_inputs(model: str, input_dirs: list[Path]):
    for d in input_dirs:
        ep = d / f"{model}_results_epistemic_vignette.csv"
        nep = d / f"{model}_results_nonepistemic_vignette.csv"
        if ep.exists() and nep.exists():
            return ep, nep
    return None


def decode_model(ep_path: Path, nep_path: Path) -> pd.DataFrame:
    combined = pd.concat([pd.read_csv(ep_path), pd.read_csv(nep_path)], ignore_index=True)
    decoded = combined.apply(decode, axis=1)

    table = pd.DataFrame(
        {
            "participant": range(1, len(decoded) + 1),
            "vignette": pd.factorize(combined["claim"])[0] + 1,
            "domain": pd.factorize(combined["domain"])[0] + 1,
            "condition": decoded["condition_code"],
            "binary": decoded["binary_code"],
            "directional": decoded["directional_code"],
            "believes": decoded["believe_code"],
            "certainty": decoded["certainty_score"],
        }
    )

    missing = table.isnull().sum()
    print(f"  Rows before dropna : {len(table)}")
    if missing.any():
        print(f"  Missing values:\n{missing[missing > 0].to_string()}")
    table = table.dropna()
    print(f"  Rows after  dropna : {len(table)}")
    print(f"  Condition split    : {table['condition'].value_counts().to_dict()}")
    print(f"  Unique domains     : {table['domain'].nunique()}")
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decode raw model answers for the R analysis.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument(
        "--input-dirs",
        nargs="+",
        type=Path,
        default=DEFAULT_INPUT_DIRS,
        help="Folders with <model>_results_*.csv files, searched in order.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_DIR / "outputs" / "LLM_response_decoded",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for model in args.models:
        print(f"\n{'=' * 50}\nProcessing: {model}\n{'=' * 50}")
        paths = find_inputs(model, args.input_dirs)
        if paths is None:
            print("  SKIP: result files not found")
            continue
        table = decode_model(*paths)
        out_path = args.out_dir / f"{model}_decoded_reg.csv"
        table.to_csv(out_path, index=False)
        print(f"  Saved: {out_path}")

    print("\nAll done.")


if __name__ == "__main__":
    main()
