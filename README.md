# Arabic NLP — Fine-Tuned SLM with Real Data Pipeline

An Arabic NLP fine-tuning project for Saudi-dialect Arabic text classification (3-class sentiment: negative / neutral / positive), built around a real data pipeline — RSS scraping, a versioned seed corpus, a zero-shot baseline with bootstrapped confidence intervals — and a LoRA fine-tuning config for `inceptionai/jais-590m` via Hugging Face Transformers + PEFT. Built to demonstrate end-to-end ownership of an Arabic NLP project — from raw data to a model card on Hugging Face Hub — not just calling a pretrained model's API.

## What it does

- Scrapes Arabic-language RSS sources (Al Jazeera Arabic, Asharq Al-Awsat) into a deduplicated parquet corpus (`src/ingest/scrape.py`).
- Establishes a zero-shot baseline before any fine-tuning: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` classifies the 20-example Saudi-context seed corpus (`data/seed_corpus.jsonl`) into positive/neutral/negative, with macro-F1 and a bootstrapped 95% confidence interval — the number a fine-tuned model has to beat.
- Defines a full LoRA fine-tuning config (`configs/lora.yml`): `inceptionai/jais-590m` base model, PEFT LoRA (rank 16, `q_proj`/`v_proj`, 3 epochs), 3-class sequence classification, tracked via Weights & Biases.
- Ships a reusable bootstrap-CI evaluation module (`src/eval/run_eval.py`) for macro-F1 with confidence intervals, once real test/prediction data exists.
- Serves a Gradio demo (`app.py`) for Hugging Face Spaces that classifies Arabic sentiment: falls back to the zero-shot baseline model today, and switches to a fine-tuned checkpoint automatically once `HF_MODEL_ID` is set.

**Current state, honestly:** the LoRA fine-tuning entry point (`src/train/finetune.py`) parses its config and is unit-tested, but the actual training step (`src/train/runner.py`) is a stub in this commit — it prints the training plan and exits unless `RUN_REAL_TRAIN=1` is set with a GPU available. No fine-tuned checkpoint has been trained yet; the zero-shot baseline is the only model-quality number that currently exists. See `docs/ROADMAP.md` for the real fine-tuning run as the v0.2 milestone.

## Architecture

```
news / social text  ─▶  RSS scraper (feedparser)
                            │
                            ▼
                    deduplicated parquet corpus
                            │
                            ▼
              zero-shot baseline (mDeBERTa-v3-XNLI)
              macro-F1 + bootstrap 95% CI  ◀── the number to beat
                            │
                            ▼
   Jais-590m ─▶ LoRA fine-tune (PEFT, config-driven) ─▶ checkpoints (W&B logged)
                            │
                            ▼
                bootstrap-CI eval vs. zero-shot baseline
                            │
                            ▼
                Gradio demo on HF Spaces (zero-shot today, fine-tuned once trained)
```

**Stack:** Hugging Face Transformers + `datasets` + PEFT (LoRA) for fine-tuning `inceptionai/jais-590m` for Arabic text classification, `feedparser` + `pandas`/`pyarrow` for corpus building, Weights & Biases for experiment tracking, scikit-learn for macro-F1 + bootstrap CIs, Gradio for the demo, Docker + GitHub Actions CI.

## How to run

```bash
# 1. Install
pip install -r requirements.txt

# 2. Build the corpus from RSS sources (writes data/raw.parquet)
python -m src.ingest.scrape configs/sources.yml

# 3. Run the zero-shot baseline on the seed corpus (real, working today)
python -m src.eval.zero_shot_baseline data/seed_corpus.jsonl

# 4. Fine-tuning entry point (parses configs/lora.yml, prints the training
#    plan; actual training gated behind RUN_REAL_TRAIN=1 + GPU)
python -m src.train.finetune configs/lora.yml

# 5. Run the Gradio demo locally (zero-shot until a fine-tuned model is published)
python app.py
```

Equivalent `make` targets: `make install`, `make scrape`, `make baseline`, `make finetune`, `make app`, `make test`.

## Results

```bash
python -m src.eval.zero_shot_baseline data/seed_corpus.jsonl
```

Zero-shot baseline (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, CPU, no fine-tuning) on the 20-example Saudi-context seed corpus:

```
macro-F1 = 0.694    95% CI [0.503, 0.882]    n = 20
```

This is the number a fine-tuned LoRA adapter has to beat. The wide CI is honest about what 20 examples can prove — `docs/ROADMAP.md` targets a ~50k-example corpus before a fine-tune-vs-baseline comparison is statistically meaningful.

## License

- Code: MIT (see `LICENSE`)
- Data: per-source licenses; data card in `docs/DATA_CARD.md`
