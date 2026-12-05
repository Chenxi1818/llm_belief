# LLM epistemic belief study

Do LLMs show the human "epistemic signature" of belief? We generate short vignettes where a
person holds a claim for **epistemic** reasons (evidence) or **non-epistemic** reasons
(loyalty, identity, social pressure), ask LLMs four questions about that person, and test with
mixed-effects models whether the condition changes the answers the way it does for humans.

## Pipeline

```
1. generate vignettes      src/synthetic_data_generation.py   -> outputs/multi_agent, outputs/few_shot_direct_prompt
2. check vignette quality  src/assess_dataset_quality.py      -> outputs/*/quality_report, outputs/quality_report_compare
3. build eval dataset      (not in this repo, see note)       -> dataset/generated_vignettes_v2.json
4. ask the LLMs            src/run_openai.py                  -> outputs/model_eval_openai
                           src/run_ollama.py                  -> outputs/model_eval_cloud
                           src/run_modal_hf.py                -> outputs/model_eval
5. code the answers        src/decode_results.py              -> outputs/LLM_response_decoded
6. statistics + figures    r_analysis/extract_results.r       -> r_analysis/summary_results.csv
                           r_analysis/reg.r <model>           -> r_analysis/pic/<model>.png
```

**Note on step 3.** `dataset/generated_vignettes_v2.json` holds the 113 stories from
`outputs/multi_agent/final_vignettes.json`, plus the fields `agent`, `vignette_suffix`,
`epistemic_vignette`, `nonepistemic_vignette` and the four questions
(`believe`, `binary`, `directional`, `certainty`). The script that added these fields was
never part of the codebase.

## Setup

```bash
pip install -r requirements.txt
```

R: open `r_analysis/r_analysis.Rproj` (renv restores packages: tidyverse, lme4, lmerTest, gridExtra).

## 1. Generate vignettes

Domains used in the study:

```bash
DOMAINS="loyalty romance patriotism religion self-image morality pride guilt ambition love belonging literature psychology environment history politics geography nutrition education medicine philosophy"
export OPENAI_API_KEY=...   # or OPENROUTER_API_KEY
```

3-agent pipeline (scaffold ingredients -> refine -> write stories):

```bash
python src/synthetic_data_generation.py --mode agent --domains $DOMAINS \
  --base-url https://api.openai.com/v1 --model gpt-4.1 \
  --out-dir outputs/multi_agent
```

Few-shot direct prompt (baseline):

```bash
python src/synthetic_data_generation.py --mode direct --domains $DOMAINS \
  --single-prompt-file src/prompts/vignette_generation_direct_prompt.txt \
  --single-num-stories 10 \
  --base-url https://api.openai.com/v1 --model gpt-4.1 \
  --out-dir outputs/few_shot_direct_prompt
```

## 2. Vignette quality

Banned-term counts, SBERT pairwise similarity and self-BLEU-4:

```bash
python src/assess_dataset_quality.py --mode both
```

## 4. Ask the LLMs

Each run writes `<model>_results_epistemic_vignette.csv` and
`<model>_results_nonepistemic_vignette.csv`.

OpenAI models (gpt-4.1, gpt-4.1-nano, gpt-3.5-turbo):

```bash
python src/run_openai.py --model gpt-4.1 --trials 1
```

Ollama, local or cloud (gpt-oss-20b, gpt-oss-120b, deepseek-v3.1-671b-cloud, ...):

```bash
export OLLAMA_API_KEY=...   # only for hosted endpoints
python src/run_ollama.py --model-key gpt-oss-120b --trials 10
```

Hugging Face models on Modal GPUs (qwen2.5-7b/72b, llama-3.1-8b/70b, deepseek-r1-8b, gpt-oss):

```bash
pip install modal && modal setup
modal secret create huggingface-secret HF_TOKEN=<your token>
modal run src/run_modal_hf.py -- --model-key qwen2.5-72b-instruct --trials 10 --do-sample
```

Add `--limit 2` (OpenAI / Ollama) for a quick smoke test.

## 5. Code the answers

```bash
python src/decode_results.py
```

Coding: `condition` 0 = epistemic, 1 = non-epistemic; `binary` 0 = probabilistic, 1 = binary;
`directional` 0 = "decided whether", 1 = "decided to"; `believes` 0 = thinks, 1 = believes;
`certainty` -3..3. Rows with any missing code are dropped.

## 6. Statistics and figures

```bash
cd r_analysis
Rscript extract_results.r        # all models -> summary_results.csv
Rscript reg.r gpt-4.1            # one model: tables, models, pic/gpt-4.1.png
```

Model: `dv ~ condition + (1 | domain)`, logistic (glmer), plus a version with `certainty`.

## Layout

```
src/
  prompts/                       prompt templates (3 agents + direct prompt)
  synthetic_data_generation.py   vignette generation
  assess_dataset_quality.py      dataset quality report
  eval_common.py                 shared code for run_openai.py / run_ollama.py
  run_openai.py, run_ollama.py, run_modal_hf.py
  decode_results.py
r_analysis/                      R project (helpers.R, extract_results.r, reg.r, renv)
dataset/generated_vignettes_v2.json
outputs/
  multi_agent/, few_shot_direct_prompt/, quality_report_compare/
  model_eval/, model_eval_cloud/, model_eval_openai/   raw LLM answers
  LLM_response_decoded/                                coded answers (R input)
  epistemic_signature_replication/                     final figures (new/, old/ incl. human_study.png)
```
