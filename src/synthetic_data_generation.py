"""
Generate belief vignettes, either with a 3-agent pipeline or with one few-shot prompt.

Agent mode (scaffold -> refine -> write stories):
    python src/synthetic_data_generation.py --mode agent \
        --domains loyalty romance ... \
        --base-url https://api.openai.com/v1 --model gpt-4.1 \
        --out-dir outputs/multi_agent

Direct mode (one prompt per domain):
    python src/synthetic_data_generation.py --mode direct \
        --domains loyalty romance ... \
        --single-prompt-file src/prompts/vignette_generation_direct_prompt.txt \
        --single-num-stories 10 \
        --base-url https://api.openai.com/v1 --model gpt-4.1 \
        --out-dir outputs/few_shot_direct_prompt

Needs OPENROUTER_API_KEY or OPENAI_API_KEY.
"""

import argparse
import asyncio
import json
import logging
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
AGENT1_SCAFFOLD_PROMPT = (PROMPTS_DIR / "agent_1.txt").read_text(encoding="utf-8")
AGENT2_REFINE_PROMPT = (PROMPTS_DIR / "agent_2.txt").read_text(encoding="utf-8")
AGENT3_STORY_PROMPT = (PROMPTS_DIR / "agent_3.txt").read_text(encoding="utf-8")

INGREDIENT_KEYS = ["nonepistemic_pressure_type", "epistemic_motivation", "claim_type"]
VIGNETTE_KEYS = ["background_story", "epistemic_condition", "nonepistemic_condition", "claim"]

CHARACTER_REPLACE_DICT = {
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "–": "-",
    "—": "-",
    "−": "-",
    "*": "",
}


@dataclass
class PipelineConfig:
    model: str
    temperature: float
    top_p: float
    max_retries: int


def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(out_dir / "pipeline.log", mode="w"), logging.StreamHandler()],
    )
    for noisy in ("httpx", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logging.getLogger("vignette_generation")


def replace_chars(text: str) -> str:
    for src, tgt in CHARACTER_REPLACE_DICT.items():
        text = text.replace(src, tgt)
    return text


def extract_json_text(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith(("{", "[")):
        return raw
    match = re.search(r"(\{.*\}|\[.*\])", raw, re.DOTALL)
    if not match:
        raise ValueError("No JSON object/array found in model response.")
    return match.group(1)


# ---------------------------------------------------------------- output checks
def normalize_ingredients(data: dict[str, Any], min_items: int, max_items: int | None) -> dict[str, list[str]]:
    """Clean and de-duplicate each ingredient list. Used for Agent 1 and Agent 2 outputs."""
    normalized: dict[str, list[str]] = {}
    for key in INGREDIENT_KEYS:
        if key not in data or not isinstance(data[key], list):
            raise ValueError(f"Missing or invalid key: {key}")
        seen: set[str] = set()
        items: list[str] = []
        for v in data[key]:
            item = replace_chars(str(v).strip())
            if item and item.lower() not in seen:
                items.append(item)
                seen.add(item.lower())
        if len(items) < min_items:
            raise ValueError(f"Key '{key}' has {len(items)} unique entries, need {min_items}.")
        normalized[key] = items[:max_items] if max_items else items
    return normalized


def normalize_vignettes(data: Any, num_stories: int, domain: str) -> list[dict[str, str]]:
    """Check story output (Agent 3 or direct prompt) and return exactly num_stories rows."""
    if isinstance(data, list):
        raw_rows = data
    elif isinstance(data, dict) and isinstance(data.get("vignettes"), list):
        raw_rows = data["vignettes"]
    else:
        raise ValueError("Story output must be a JSON array or an object with a 'vignettes' list.")

    rows: list[dict[str, str]] = []
    for item in raw_rows:
        if not isinstance(item, dict):
            continue
        # Accept both canonical keys and the direct prompt's short keys.
        mapped = {
            "background_story": item.get("background_story", item.get("background", "")),
            "epistemic_condition": item.get("epistemic_condition", item.get("epistemic", "")),
            "nonepistemic_condition": item.get("nonepistemic_condition", item.get("nonepistemic", "")),
            "claim": item.get("claim", ""),
        }
        if any(not str(mapped[k]).strip() for k in VIGNETTE_KEYS):
            continue
        row = {k: replace_chars(str(mapped[k]).strip()) for k in VIGNETTE_KEYS}
        row["domain"] = replace_chars(str(item.get("domain", "")).strip() or domain.strip())
        rows.append(row)

    if len(rows) < num_stories:
        raise ValueError(f"Only {len(rows)} valid vignettes parsed, expected {num_stories}.")
    return rows[:num_stories]


# ---------------------------------------------------------------- LLM call
async def call_llm_json(
    client: AsyncOpenAI,
    model: str,
    prompt: str,
    temperature: float,
    top_p: float,
    max_retries: int,
    logger: logging.Logger,
) -> Any:
    for attempt in range(1, max_retries + 1):
        try:
            response = await client.responses.create(
                model=model,
                input=[{"role": "user", "content": prompt}],
                temperature=temperature,
                top_p=top_p,
            )
            if not response.output or not response.output[-1].content:
                raise ValueError("Empty response output.")
            text = response.output[-1].content[0].text
            return json.loads(extract_json_text(text))
        except Exception as exc:
            logger.warning("LLM call failed (attempt %d/%d): %s", attempt, max_retries, exc)
            if attempt == max_retries:
                raise
            await asyncio.sleep(1.2 * attempt + random.random())
    raise RuntimeError("Unreachable retry state.")


# ---------------------------------------------------------------- agent pipeline
async def run_domain_pipeline(
    client: AsyncOpenAI, domain: str, cfg: PipelineConfig, logger: logging.Logger
) -> dict[str, Any]:
    logger.info("Running 3-agent pipeline for domain: %s", domain)

    # Agent 1: brainstorm 10 ingredients per category.
    raw1 = await call_llm_json(
        client, cfg.model, AGENT1_SCAFFOLD_PROMPT.format(TOPIC_DOMAIN=domain),
        cfg.temperature, cfg.top_p, cfg.max_retries, logger,
    )
    agent1 = normalize_ingredients(raw1, min_items=10, max_items=10)

    # Agent 2: filter / refine the ingredients.
    raw2 = await call_llm_json(
        client, cfg.model,
        AGENT2_REFINE_PROMPT.format(
            TOPIC_DOMAIN=domain, AGENT1_JSON=json.dumps(agent1, ensure_ascii=False, indent=2)
        ),
        0.4, cfg.top_p, cfg.max_retries, logger,
    )
    agent2 = normalize_ingredients(raw2, min_items=1, max_items=None)

    # Agent 3: write one story per kept ingredient (limited by the shortest list).
    num_stories = min(len(agent2[k]) for k in INGREDIENT_KEYS)
    raw3 = await call_llm_json(
        client, cfg.model,
        AGENT3_STORY_PROMPT.format(
            TOPIC_DOMAIN=domain,
            NUM_STORIES=num_stories,
            INGREDIENT_JSON=json.dumps(agent2, ensure_ascii=False, indent=2),
        ),
        0.7, cfg.top_p, cfg.max_retries, logger,
    )
    agent3 = normalize_vignettes(raw3, num_stories=num_stories, domain=domain)

    return {"domain": domain, "agent1": agent1, "agent2": agent2, "agent3": agent3}


async def run_direct_prompt(
    client: AsyncOpenAI,
    domain: str,
    template: str,
    num_stories: int,
    cfg: PipelineConfig,
    logger: logging.Logger,
) -> list[dict[str, str]]:
    logger.info("Running direct prompt for domain=%s", domain)
    prompt = template.replace("TOPIC_DOMAIN", domain).replace("TOPIC", domain)
    raw = await call_llm_json(
        client, cfg.model, prompt, cfg.temperature, cfg.top_p, cfg.max_retries, logger
    )
    return normalize_vignettes(raw, num_stories=num_stories, domain=domain)


def save_outputs(out_dir: Path, rows: list[dict[str, str]], stages: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pipeline_stages.json").write_text(
        json.dumps(stages, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "final_vignettes.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / "final_vignettes.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthetic belief-vignette generation")
    parser.add_argument("--domains", nargs="+", required=True, help="e.g. --domains religion medicine")
    parser.add_argument("--mode", default="agent", choices=["agent", "direct"])
    parser.add_argument("--model", default="gpt-4.1")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Agent 1 temperature (agent mode) or prompt temperature (direct mode).")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--out-dir", default="./outputs")
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--single-prompt", default=None,
                        help="Direct mode: inline prompt template (TOPIC / TOPIC_DOMAIN placeholder).")
    parser.add_argument("--single-prompt-file", default=None,
                        help="Direct mode: prompt template file (TOPIC / TOPIC_DOMAIN placeholder).")
    parser.add_argument("--single-num-stories", type=int, default=10,
                        help="Direct mode: stories expected per domain.")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    logger = setup_logging(out_dir)
    cfg = PipelineConfig(args.model, args.temperature, args.top_p, args.max_retries)

    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set OPENROUTER_API_KEY (or OPENAI_API_KEY) before running.")
    client = AsyncOpenAI(base_url=args.base_url, api_key=api_key)

    domains = [d.strip() for d in args.domains if d.strip()]
    all_rows: list[dict[str, str]] = []
    stages: list[dict[str, Any]] = []

    if args.mode == "direct":
        if args.single_num_stories < 1:
            raise ValueError("--single-num-stories must be >= 1.")
        if bool(args.single_prompt) == bool(args.single_prompt_file):
            raise ValueError("In direct mode, give exactly one of --single-prompt or --single-prompt-file.")
        template = (
            Path(args.single_prompt_file).read_text(encoding="utf-8")
            if args.single_prompt_file
            else str(args.single_prompt)
        ).strip()
        if not template:
            raise ValueError("Direct prompt template is empty.")

        for domain in domains:
            rows = await run_direct_prompt(client, domain, template, args.single_num_stories, cfg, logger)
            stages.append(
                {
                    "mode": "direct",
                    "domain": domain,
                    "expected_num_stories": args.single_num_stories,
                    "num_rows": len(rows),
                }
            )
            all_rows.extend(rows)
    else:
        for domain in domains:
            result = await run_domain_pipeline(client, domain, cfg, logger)
            stages.append(result)
            all_rows.extend(result["agent3"])

    save_outputs(out_dir, all_rows, stages)
    logger.info("Done. Saved %d vignettes to %s", len(all_rows), out_dir)


if __name__ == "__main__":
    asyncio.run(main())
