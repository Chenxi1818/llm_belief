"""
Quality checks for generated vignettes: banned-term counts, SBERT pairwise similarity
and self-BLEU-4, per field.

    python src/assess_dataset_quality.py --mode agent    # outputs/multi_agent
    python src/assess_dataset_quality.py --mode direct   # outputs/few_shot_direct_prompt
    python src/assess_dataset_quality.py --mode both     # both + paired comparison figures
"""

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


BANNED_TERMS = [
    "epistemic",
    "non-epistemic",
    "nonepistemic",
    "believe",
    "think",
    "binary",
    "probabilistic",
    "directional",
]

SIM_FIELDS = [
    "background_story",
    "epistemic_condition",
    "nonepistemic_condition",
]


def load_vignettes(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list JSON at {path}")
    return [row for row in data if isinstance(row, dict)]


def sample_rows(rows: list[dict[str, Any]], sample_size: int, seed: int) -> list[dict[str, Any]]:
    if sample_size <= 0:
        raise ValueError("--sample-size must be > 0")
    if len(rows) < sample_size:
        raise ValueError(f"Need at least {sample_size} rows, got {len(rows)}")
    rng = random.Random(seed)
    idxs = rng.sample(range(len(rows)), sample_size)
    return [rows[i] for i in idxs]


def sample_rows_per_domain(
    rows: list[dict[str, Any]],
    per_domain_sample: int,
    seed: int,
) -> list[dict[str, Any]]:
    if per_domain_sample <= 0:
        raise ValueError("--per-domain-sample must be > 0")
    domain_to_rows: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        d = str(row.get("domain", "unknown")).strip() or "unknown"
        domain_to_rows.setdefault(d, []).append(row)
    if not domain_to_rows:
        raise ValueError("No rows found for domain sampling")

    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    for d in sorted(domain_to_rows.keys()):
        bucket = domain_to_rows[d]
        if len(bucket) < per_domain_sample:
            raise ValueError(
                f"Domain '{d}' has only {len(bucket)} rows, need at least {per_domain_sample}"
            )
        sampled.extend(rng.sample(bucket, per_domain_sample))
    return sampled


def join_text_fields(row: dict[str, Any]) -> str:
    fields = [
        "background_story",
        "epistemic_condition",
        "nonepistemic_condition",
        "claim",
    ]
    parts = [str(row.get(k, "")).strip() for k in fields]
    return " ".join([p for p in parts if p])


def assess_banned_terms(rows: list[dict[str, Any]], terms: list[str]) -> dict[str, Any]:
    compiled = {t: re.compile(rf"\b{re.escape(t)}\b", re.IGNORECASE) for t in terms}
    term_occurrence_counts: Counter[str] = Counter()
    term_row_counts: Counter[str] = Counter()
    hits: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        text = join_text_fields(row)
        matched_terms = []
        matched_in_row: set[str] = set()
        for t, pattern in compiled.items():
            n = len(pattern.findall(text))
            if n > 0:
                term_occurrence_counts[t] += n
                matched_in_row.add(t)
                matched_terms.append({"term": t, "count": n})
        for t in matched_in_row:
            term_row_counts[t] += 1
        if matched_terms:
            hits.append(
                {
                    "row_index": idx,
                    "domain": str(row.get("domain", "")),
                    "matched_terms": matched_terms,
                }
            )

    num_rows = len(rows)
    term_row_pct_per_100 = {
        t: (100.0 * float(term_row_counts.get(t, 0)) / num_rows if num_rows > 0 else 0.0)
        for t in terms
    }
    term_occurrence_per_100 = {
        t: (100.0 * float(term_occurrence_counts.get(t, 0)) / num_rows if num_rows > 0 else 0.0)
        for t in terms
    }

    return {
        "num_rows": num_rows,
        "num_rows_with_hits": len(hits),
        "term_occurrence_counts": {t: int(term_occurrence_counts.get(t, 0)) for t in terms},
        "term_row_counts": {t: int(term_row_counts.get(t, 0)) for t in terms},
        "term_row_pct_per_100_stories": term_row_pct_per_100,
        "term_occurrence_per_100_stories": term_occurrence_per_100,
        "hits": hits,
    }


def plot_banned_term_per_100_counts(term_counts_per_100: dict[str, float], out_path: Path) -> None:
    labels = list(term_counts_per_100.keys())
    values = [term_counts_per_100[k] for k in labels]

    plt.figure(figsize=(10, 4))
    plt.bar(labels, values)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Count per 100 stories")
    plt.title("Banned Term Count per 100 Stories")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _upper_triangle_values(sim_matrix: np.ndarray) -> np.ndarray:
    if sim_matrix.shape[0] < 2:
        return np.array([], dtype=float)
    tri = np.triu_indices(sim_matrix.shape[0], k=1)
    return sim_matrix[tri]


def _summarize_similarity(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {
            "num_pairs": 0,
            "mean": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "max": 0.0,
            "pct_ge_0_8": 0.0,
            "pct_ge_0_9": 0.0,
            "pct_ge_0_95": 0.0,
        }
    return {
        "num_pairs": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
        "pct_ge_0_8": float(np.mean(values >= 0.8)),
        "pct_ge_0_9": float(np.mean(values >= 0.9)),
        "pct_ge_0_95": float(np.mean(values >= 0.95)),
    }


def _load_sbert_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        raise RuntimeError(
            "sentence-transformers is required for embedding similarity. "
            "Install with: pip install sentence-transformers"
        ) from exc
    return SentenceTransformer(model_name)


def _cosine_matrix_from_texts(texts: list[str], sbert_model: Any) -> np.ndarray:
    embeddings = sbert_model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    sim = embeddings @ embeddings.T
    return np.clip(sim, -1.0, 1.0)


def assess_similarity_for_field(
    rows: list[dict[str, Any]],
    field: str,
    sbert_model: Any,
) -> tuple[dict[str, Any], np.ndarray]:
    texts = [str(r.get(field, "")).strip() for r in rows]
    domains = [str(r.get("domain", "unknown")).strip() or "unknown" for r in rows]
    if not texts:
        empty = np.array([], dtype=float)
        return {"global": _summarize_similarity(empty), "by_domain": {}}, empty

    sim = _cosine_matrix_from_texts(texts, sbert_model)
    global_vals = _upper_triangle_values(sim)

    by_domain: dict[str, dict[str, Any]] = {}
    domain_to_idx: dict[str, list[int]] = {}
    for i, d in enumerate(domains):
        domain_to_idx.setdefault(d, []).append(i)
    for d, idxs in sorted(domain_to_idx.items()):
        if len(idxs) < 2:
            by_domain[d] = _summarize_similarity(np.array([], dtype=float))
            continue
        d_sim = sim[np.ix_(idxs, idxs)]
        by_domain[d] = _summarize_similarity(_upper_triangle_values(d_sim))

    return {"global": _summarize_similarity(global_vals), "by_domain": by_domain}, global_vals


def plot_similarity_hist_global(values: np.ndarray, field: str, out_path: Path) -> None:
    if values.size == 0:
        plt.figure(figsize=(8, 4))
        plt.title("Global Pairwise Cosine Similarity (no pairs)")
        plt.tight_layout()
        plt.savefig(out_path, dpi=160)
        plt.close()
        return
    plt.figure(figsize=(8, 4))
    plt.hist(values, bins=40)
    plt.xlabel("Cosine similarity")
    plt.ylabel("Pair count")
    plt.title(f"Global Pairwise Cosine Similarity ({field})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_similarity_mean_by_domain(sim_report: dict[str, Any], field: str, out_path: Path) -> None:
    by_domain = sim_report.get("by_domain", {})
    labels = list(by_domain.keys())
    values = [by_domain[d]["mean"] for d in labels]
    plt.figure(figsize=(11, 4.5))
    plt.bar(labels, values)
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Mean cosine similarity")
    plt.title(f"Domain-wise Mean Pairwise Similarity ({field})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _tokenize_bleu(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+|[^\w\s]", text.lower()) if t.strip()]


def _ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def _sentence_bleu(candidate: list[str], references: list[list[str]], max_order: int = 4) -> float:
    if not candidate or not references:
        return 0.0

    p_ns: list[float] = []
    for n in range(1, max_order + 1):
        cand_ngrams = _ngrams(candidate, n)
        if not cand_ngrams:
            p_ns.append(1.0)
            continue
        cand_counts = Counter(cand_ngrams)
        max_ref_counts: Counter[tuple[str, ...]] = Counter()
        for ref in references:
            ref_counts = Counter(_ngrams(ref, n))
            for ng, c in ref_counts.items():
                if c > max_ref_counts[ng]:
                    max_ref_counts[ng] = c
        clipped = sum(min(count, max_ref_counts.get(ng, 0)) for ng, count in cand_counts.items())
        total = sum(cand_counts.values())
        # add-one smoothing
        p_ns.append((clipped + 1.0) / (total + 1.0))

    ref_lens = [len(r) for r in references if r]
    if not ref_lens:
        return 0.0
    c = len(candidate)
    r = min(ref_lens, key=lambda rl: (abs(rl - c), rl))
    bp = 1.0 if c > r else math.exp(1.0 - (float(r) / max(float(c), 1.0)))
    score = bp * math.exp(sum(math.log(p) for p in p_ns) / max_order)
    return float(score)


def assess_self_bleu_for_field(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    texts = [str(r.get(field, "")).strip() for r in rows]
    tokenized = [_tokenize_bleu(t) for t in texts]
    n = len(tokenized)
    if n < 2:
        return {
            "num_rows": n,
            "mean_self_bleu_4": 0.0,
            "median_self_bleu_4": 0.0,
            "p95_self_bleu_4": 0.0,
        }

    vals: list[float] = []
    for i, cand in enumerate(tokenized):
        refs = tokenized[:i] + tokenized[i + 1 :]
        vals.append(_sentence_bleu(cand, refs, max_order=4))
    arr = np.array(vals, dtype=float)
    return {
        "num_rows": n,
        "mean_self_bleu_4": float(np.mean(arr)),
        "median_self_bleu_4": float(np.median(arr)),
        "p95_self_bleu_4": float(np.percentile(arr, 95)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assess dataset quality")
    parser.add_argument(
        "--mode",
        default="agent",
        choices=["agent", "direct", "both"],
        help="Dataset source mode to select default input/output paths.",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Optional override path to final_vignettes.json",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional override directory to save reports and figures",
    )
    parser.add_argument(
        "--compare-out-dir",
        default=str(Path(__file__).resolve().parent.parent / "outputs" / "quality_report_compare"),
        help="Output directory for paired comparison figures in --mode both.",
    )
    parser.add_argument(
        "--sbert-model",
        default="sentence-transformers/all-mpnet-base-v2",
        help="SBERT model name for embedding-based similarity.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=100,
        help="Random sample size per dataset (seeded, used when --per-domain-sample <= 0).",
    )
    parser.add_argument(
        "--per-domain-sample",
        type=int,
        default=5,
        help="If >0, sample this many stories per domain (recommended for fair comparison).",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Random seed used for sampling.",
    )
    return parser.parse_args()


def run_single_assessment(
    input_path: Path,
    out_dir: Path,
    sbert_model: Any,
    sbert_model_name: str,
    sample_size: int,
    per_domain_sample: int,
    sample_seed: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = load_vignettes(input_path)
    # Banned terms are computed on the full dataset for stable global comparison.
    banned_rows = all_rows
    if per_domain_sample > 0:
        rows = sample_rows_per_domain(
            all_rows,
            per_domain_sample=per_domain_sample,
            seed=sample_seed,
        )
    else:
        rows = sample_rows(all_rows, sample_size=sample_size, seed=sample_seed)
    banned_report = assess_banned_terms(banned_rows, BANNED_TERMS)

    report_path = out_dir / "report_banned_terms.json"
    fig_path = out_dir / "banned_terms_bar.png"
    report_path.write_text(json.dumps(banned_report, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_banned_term_per_100_counts(banned_report["term_occurrence_per_100_stories"], fig_path)

    similarity_reports: dict[str, Any] = {}
    similarity_hist_paths: dict[str, Path] = {}
    similarity_domain_paths: dict[str, Path] = {}
    for field in SIM_FIELDS:
        field_report, global_vals = assess_similarity_for_field(rows, field, sbert_model)
        similarity_reports[field] = field_report
        hist_path = out_dir / f"similarity_hist_global__{field}.png"
        domain_path = out_dir / f"similarity_mean_by_domain__{field}.png"
        plot_similarity_hist_global(global_vals, field, hist_path)
        plot_similarity_mean_by_domain(field_report, field, domain_path)
        similarity_hist_paths[field] = hist_path
        similarity_domain_paths[field] = domain_path

    sim_report_path = out_dir / "report_similarity_by_field.json"
    sim_report_path.write_text(
        json.dumps(
            {
                "method": "sbert_cosine",
                "model": sbert_model_name,
                "sample_size": sample_size,
                "per_domain_sample": per_domain_sample,
                "sample_seed": sample_seed,
                "fields": similarity_reports,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    self_bleu_reports: dict[str, Any] = {}
    for field in SIM_FIELDS:
        self_bleu_reports[field] = assess_self_bleu_for_field(rows, field)

    self_bleu_path = out_dir / "report_self_bleu_by_field.json"
    self_bleu_path.write_text(
        json.dumps(
            {
                "sample_size": sample_size,
                "per_domain_sample": per_domain_sample,
                "sample_seed": sample_seed,
                "fields": self_bleu_reports,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "sampled_rows": len(rows),
        "total_rows": len(all_rows),
        "banned_rows": len(banned_rows),
        "banned_report_path": report_path,
        "banned_figure_path": fig_path,
        "banned_report": banned_report,
        "similarity_report_path": sim_report_path,
        "similarity_hist_paths": similarity_hist_paths,
        "similarity_domain_paths": similarity_domain_paths,
        "similarity_report": similarity_reports,
        "self_bleu_report_path": self_bleu_path,
        "self_bleu_report": self_bleu_reports,
    }


def plot_paired_banned_term_counts(
    agent_counts_per_100: dict[str, float],
    direct_counts_per_100: dict[str, float],
    out_path: Path,
) -> None:
    labels = list(agent_counts_per_100.keys())
    agent_values = [agent_counts_per_100[k] for k in labels]
    direct_values = [direct_counts_per_100[k] for k in labels]

    x = list(range(len(labels)))
    width = 0.4

    plt.figure(figsize=(11, 4.5))
    plt.bar([v - width / 2 for v in x], agent_values, width=width, label="agent")
    plt.bar([v + width / 2 for v in x], direct_values, width=width, label="direct")
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylabel("Count per 100 stories")
    plt.title("Banned Term Count per 100 Stories: Agent vs Direct")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_paired_similarity_global(agent_report: dict[str, Any], direct_report: dict[str, Any], out_path: Path) -> None:
    metrics = ["mean", "p95", "max", "pct_ge_0_9", "pct_ge_0_95"]
    labels = ["mean", "p95", "max", ">=0.9", ">=0.95"]
    a = [agent_report["global"].get(m, 0.0) for m in metrics]
    d = [direct_report["global"].get(m, 0.0) for m in metrics]
    x = list(range(len(labels)))
    width = 0.4

    plt.figure(figsize=(9, 4.5))
    plt.bar([v - width / 2 for v in x], a, width=width, label="agent")
    plt.bar([v + width / 2 for v in x], d, width=width, label="direct")
    plt.xticks(x, labels)
    plt.ylabel("Value")
    plt.title("Global Similarity Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_paired_similarity_global_by_field(
    agent_report_by_field: dict[str, Any],
    direct_report_by_field: dict[str, Any],
    out_dir: Path,
) -> list[Path]:
    out_paths: list[Path] = []
    for field in SIM_FIELDS:
        out_path = out_dir / f"similarity_global_paired_bar__{field}.png"
        plot_paired_similarity_global(
            agent_report_by_field[field],
            direct_report_by_field[field],
            out_path,
        )
        out_paths.append(out_path)
    return out_paths


def plot_paired_self_bleu_by_field(
    agent_self_bleu: dict[str, Any],
    direct_self_bleu: dict[str, Any],
    out_path: Path,
) -> None:
    labels = list(SIM_FIELDS)
    a = [float(agent_self_bleu.get(f, {}).get("mean_self_bleu_4", 0.0)) for f in labels]
    d = [float(direct_self_bleu.get(f, {}).get("mean_self_bleu_4", 0.0)) for f in labels]
    x = list(range(len(labels)))
    width = 0.4

    plt.figure(figsize=(10, 4.5))
    plt.bar([v - width / 2 for v in x], a, width=width, label="agent")
    plt.bar([v + width / 2 for v in x], d, width=width, label="direct")
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.ylabel("Mean self-BLEU-4")
    plt.title("Self-BLEU-4 Comparison by Field")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PATHS = {
    "agent": (
        PROJECT_DIR / "outputs" / "multi_agent" / "final_vignettes.json",
        PROJECT_DIR / "outputs" / "multi_agent" / "quality_report",
    ),
    "direct": (
        PROJECT_DIR / "outputs" / "few_shot_direct_prompt" / "final_vignettes.json",
        PROJECT_DIR / "outputs" / "few_shot_direct_prompt" / "quality_report",
    ),
}


def print_single_result(result: dict[str, Any], tag: str = "") -> None:
    suffix = f" ({tag})" if tag else ""
    print(f"Saved report{suffix}: {result['banned_report_path']}")
    print(f"Saved figure{suffix}: {result['banned_figure_path']}")
    print(f"Saved report{suffix}: {result['similarity_report_path']}")
    print(f"Saved report{suffix}: {result['self_bleu_report_path']}")
    for field in SIM_FIELDS:
        print(f"Saved figure{suffix}: {result['similarity_hist_paths'][field]}")
        print(f"Saved figure{suffix}: {result['similarity_domain_paths'][field]}")


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    sbert_model = _load_sbert_model(args.sbert_model)
    sampling = {
        "sample_size": args.sample_size,
        "per_domain_sample": args.per_domain_sample,
        "sample_seed": args.sample_seed,
    }

    def assess(input_path: Path, out_dir: Path) -> dict[str, Any]:
        return run_single_assessment(input_path, out_dir, sbert_model, args.sbert_model, **sampling)

    if args.mode in ("agent", "direct"):
        default_input, default_out = DEFAULT_PATHS[args.mode]
        result = assess(
            Path(args.input) if args.input else default_input,
            Path(args.out_dir) if args.out_dir else default_out,
        )
        print(
            f"Sampled {result['sampled_rows']} rows (seed={args.sample_seed}) "
            f"from {result['total_rows']} total rows"
        )
        print(f"Banned-term scope: global ({result['banned_rows']} rows)")
        print_single_result(result)
        return

    # --mode both: assess both datasets, then make paired comparison figures.
    if args.input or args.out_dir:
        raise ValueError("In --mode both, do not use --input or --out-dir. Use defaults.")
    agent_result = assess(*DEFAULT_PATHS["agent"])
    direct_result = assess(*DEFAULT_PATHS["direct"])

    compare_out_dir = Path(args.compare_out_dir)
    compare_out_dir.mkdir(parents=True, exist_ok=True)

    paired_fig_path = compare_out_dir / "banned_terms_paired_bar.png"
    plot_paired_banned_term_counts(
        agent_result["banned_report"]["term_occurrence_per_100_stories"],
        direct_result["banned_report"]["term_occurrence_per_100_stories"],
        paired_fig_path,
    )
    paired_json_path = compare_out_dir / "banned_terms_paired_counts.json"
    write_json(
        paired_json_path,
        {
            **sampling,
            "effective_sample_size": {
                "agent": agent_result["sampled_rows"],
                "direct": direct_result["sampled_rows"],
            },
            **{
                name: {
                    "raw_count": r["banned_report"]["term_occurrence_counts"],
                    "count_per_100_stories": r["banned_report"]["term_occurrence_per_100_stories"],
                }
                for name, r in (("agent", agent_result), ("direct", direct_result))
            },
        },
    )

    paired_sim_paths = plot_paired_similarity_global_by_field(
        agent_result["similarity_report"], direct_result["similarity_report"], compare_out_dir
    )
    sim_paired_json_path = compare_out_dir / "similarity_global_paired_metrics_by_field.json"
    write_json(
        sim_paired_json_path,
        {
            **sampling,
            "agent": {k: v["global"] for k, v in agent_result["similarity_report"].items()},
            "direct": {k: v["global"] for k, v in direct_result["similarity_report"].items()},
        },
    )

    paired_self_bleu_path = compare_out_dir / "self_bleu_paired_bar_by_field.png"
    plot_paired_self_bleu_by_field(
        agent_result["self_bleu_report"], direct_result["self_bleu_report"], paired_self_bleu_path
    )
    paired_self_bleu_json_path = compare_out_dir / "self_bleu_paired_metrics_by_field.json"
    write_json(
        paired_self_bleu_json_path,
        {**sampling, "agent": agent_result["self_bleu_report"], "direct": direct_result["self_bleu_report"]},
    )

    print(
        f"Sampled rows (agent/direct): {agent_result['sampled_rows']}/{direct_result['sampled_rows']} "
        f"(seed={args.sample_seed})"
    )
    print(f"Banned-term scope rows (agent/direct): {agent_result['banned_rows']}/{direct_result['banned_rows']}")
    print_single_result(agent_result, "agent")
    print_single_result(direct_result, "direct")
    print(f"Saved paired figure: {paired_fig_path}")
    print(f"Saved paired counts: {paired_json_path}")
    for p in paired_sim_paths:
        print(f"Saved paired figure: {p}")
    print(f"Saved paired metrics: {sim_paired_json_path}")
    print(f"Saved paired figure: {paired_self_bleu_path}")
    print(f"Saved paired metrics: {paired_self_bleu_json_path}")


if __name__ == "__main__":
    main()
