# Arabic NLP — Fine-Tuned SLM with Real Data Pipeline

A small-language-model fine-tuned for Saudi-dialect Arabic sentiment classification, trained from a custom-built corpus (scraped → cleaned → versioned), with reproducible eval. Built to demonstrate end-to-end ownership of an Arabic NLP project — from raw data to a model card on Hugging Face Hub.

> Differentiator. Thousands of fine-tuning tutorials exist in English; doing it well on Arabic with a real ingestion pipeline is rare. Saudi/Gulf hiring markets specifically pay for Arabic NLP depth.

## Why this exists
1. **Saudi market signal.** NEOM, STC, Mozn, Lean, and Gulf banks hire for Arabic NLP specifically.
2. **Defensibility.** I can talk for 30 minutes about LoRA configs, eval design, base-model selection, data licensing, dialect-vs-MSA tradeoffs.
3. **HF Hub presence.** A model card and dataset card on Hugging Face is recruiter-discoverable.

## Architecture

```
news / social text  ─▶  scraper (scrapy/feedparser)
                            │
                            ▼
                    parquet corpus (DuckDB)
                            │
                            ▼
                    EDA + dataset card
                            │
                            ▼
   base model ─▶ LoRA fine-tune (PEFT) ─▶ checkpoints (W&B logged)
                            │
                            ▼
                eval (zero-shot baseline + significance tests)
                            │
                            ▼
                model card + Gradio demo on HF Hub
```

## Tech stack and why

| Layer | Pick | Why |
|---|---|---|
| Base model | Jais-mini 590M (or Qwen2-1.5B if Jais unavailable) | Arabic-strong; small enough to fine-tune on a free GPU |
| Fine-tune | PEFT / LoRA | 1% of params trainable; runs on a free Colab T4 |
| Tracking | Weights & Biases | Best for experimentation; HF integration |
| Corpus | scrapy + DuckDB + parquet | Lightweight, queryable, reproducible |
| Eval | macro-F1 + bootstrapped CIs | Statistical rigor; not just one number |
| Hosting | Hugging Face Hub + Gradio Spaces | Free, recruiter-discoverable |

## Quick start

```bash
pip install -r requirements.txt
python -m src.ingest.scrape configs/sources.yml
python -m src.train.finetune configs/lora.yml
python -m src.eval.run_eval data/test.parquet
```

## What's done in v0.1
- [x] Repo structure + README + LICENSE
- [x] Scraper skeleton (configurable sources)
- [x] LoRA training config + entry point
- [x] Eval module with bootstrap CIs
- [x] Tests for the data pipeline
- [x] Dockerfile + CI

## v0.1 zero-shot baseline (mDeBERTa-v3-XNLI on the 20-example seed)

`python -m src.eval.zero_shot_baseline data/seed_corpus.jsonl` runs
`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (CPU, ~500MB download) zero-shot on
the Saudi-context seed corpus and reports:

```
macro-F1 = 0.694    95% CI [0.503, 0.882]    n = 20
```

This is the number a fine-tuned LoRA adapter has to beat. The wide CI is honest
about what 20 examples can prove — the corpus growth path in `docs/ROADMAP.md`
targets ~10k labelled examples before the fine-tune comparison is statistically
meaningful.

## What's planned
See `docs/ROADMAP.md`. Notable: full Saudi-dialect tweet corpus (50k examples), model card + dataset card on HF Hub, Gradio demo space, LinkedIn write-up.

## License
- Code: MIT (see `LICENSE`)
- Data: per-source licenses; data card in `docs/DATA_CARD.md`
