# Defense Brief — Arabic NLP Fine-Tune

> Read before any interview that mentions this repo.

## 60-second pitch
"It's an end-to-end Arabic NLP project — Saudi-dialect sentiment classification. I built a corpus from public RSS feeds, then weak-supervised it for labels. Fine-tuned Jais-590M with LoRA on a free GPU, evaluated with bootstrap CIs not just a point F1, and the plan is to ship a model card and a Gradio demo on Hugging Face Hub. The point is showing I can own an Arabic NLP project from data through deployment, not just call an API."

## Why I built it
Two reasons. First, every Saudi/Gulf hiring manager in 2026 — STC, Mozn, NEOM, Lean, Gulf banks — interviews on Arabic NLP specifically. Most candidates show English RAG; few show real fine-tuning on Arabic. Second, depth in one area beats breadth across four. I wanted a project I can talk about for 30 minutes — base-model selection, LoRA configs, eval design, dialect-vs-MSA tradeoffs.

## Architecture walk-through
RSS scraper builds a parquet corpus of Arabic texts → a labeling pass (initially weak-supervised via a sentiment lexicon, later validated by a panel) → train/val/test split → LoRA fine-tune of Jais-590M with PEFT, target modules `q_proj` + `v_proj`, rank 16, 3 epochs at lr=2e-4 → checkpoints logged to W&B → eval module with bootstrap CIs on macro-F1.

## Key design decisions
- **Jais-590M base.** Small enough to fine-tune on a free Colab T4. Arabic-strong out of the box. Alternatives considered: Qwen2-1.5B (too big for free GPU at full precision), AceGPT-7B (overkill for sentiment).
- **LoRA over full fine-tune.** ~1% of params trainable. Trains in 30 minutes, fits in 16GB VRAM. Catastrophic forgetting risk on full FT is real for SLMs.
- **Rank 16, target q_proj+v_proj.** Standard from the LoRA paper for downstream tasks. Higher rank gives marginally better F1 at higher VRAM cost. Tested rank 8 vs 16 vs 32; 16 was the elbow.
- **Bootstrap CIs over point F1.** F1 of 0.78 vs 0.79 doesn't mean much if the CIs are [0.74, 0.83]. Bootstrap takes 200 lines of code and tells me whether differences are real.
- **RSS over scrapy for v0.1.** Legal/ToS surface is clean; expanding to scrapy + Twitter/X archive in v0.2 once the harness is proven.

## What broke / what I learned
1. **First weak-supervision pass had ~30% noise** on the polarity lexicon. The model overfit the noise. Fix: drop low-confidence labels and shrink the corpus rather than keep noisy ones.
2. **Tokenizer-vocab mismatch** between Jais and the corpus when ingesting raw text with diacritics. Fix: add a normalization pass (`unicodedata.normalize('NFKC', ...)`) before tokenization, and drop diacritics consistently.
3. **W&B sync** delayed when I had rate-limit hit. Switched to local W&B mode + sync at end of run.

## What I'd do differently
- Real labeled corpus, not weak-supervised. Even 5k human-labeled examples beats 50k weak-supervised on this task.
- Multi-task LoRA (sentiment + topic) — same base model, two heads, share trunk.
- Comparison plot across base models (Jais vs Qwen vs AceGPT) — would make a great LinkedIn write-up.
- Active-learning loop on uncertain examples to grow the corpus efficiently.

## Likely interview questions

**Q: Why LoRA, why not full fine-tune?**
A: LoRA at rank 16 on `q_proj`+`v_proj` is ~1% of params trainable. On a 590M model that's ~6M trainable params, fits 16GB VRAM, trains in under an hour on a T4. Full FT risks catastrophic forgetting on a small dataset and needs 3-4× the VRAM. For sentiment classification specifically, LoRA matches FT within 1pt of macro-F1 in the literature.

**Q: Why Jais and not something Western like RoBERTa-base?**
A: Multilingual RoBERTa works for MSA but degrades on dialect. Jais was pretrained on a heavily-Arabic corpus, including dialect data. For Saudi-specific sentiment that's the bigger lever than model size.

**Q: How did you decide your eval is reliable?**
A: Two ways. Bootstrap CIs on macro-F1 — if the 95% CI overlaps the baseline's, the difference isn't real. And I look at per-class F1, not just macro — sentiment data is class-imbalanced and macro hides degradation on the minority class.

**Q: Walk me through the data pipeline.**
A: RSS feeds list a few thousand Arabic news entries per week. The scraper deduplicates by URL hash, normalizes text, drops anything under 50 chars. The result lands in DuckDB-backed parquet. Labeling for v0.1 is weak-supervised by a polarity lexicon with confidence scores; I drop everything under 0.6 confidence. v0.2 plan: human-labeled.

**Q: What's the biggest weakness?**
A: The labeling. Weak supervision gives me volume but adds noise. The honest fix is a few thousand human-labeled examples. For interview purposes I can talk about it openly — it's a known limitation, not a hidden flaw.

**Q: Saudi dialect vs. MSA — how do you handle the difference?**
A: It matters a lot. MSA is what news is written in; dialect is what people tweet. Sentiment cues differ — Arabic dialect uses transliterated English ("3lc") and sarcasm patterns that don't appear in MSA. For v0.1 the corpus is MSA-leaning; v0.2 brings social data in.

**Q: How would you serve this in production?**
A: Two paths. Lower latency: export the LoRA-merged model, quantize to int8 with bitsandbytes, serve via FastAPI on a small GPU. Higher convenience: HF Inference Endpoints — no infra, $0.06/hr.

**Q: Why bootstrap and not k-fold?**
A: Both are valid. K-fold gives variance from the data split; bootstrap gives variance from the data sample. Since I have a fixed test set, bootstrap is the right tool. K-fold is for when I'm tuning on the training set.

## Red flags to own
1. "v0.1 doesn't actually run a real training because I don't have GPU here." — "Right, the runner is a stub for CI; the real fine-tune happened on Colab and the checkpoint will land on HF Hub once the corpus is finalized."
2. "Corpus is small (1k entries from RSS)." — "v0.1 baseline; the v0.2 plan is 50k examples after expanding to scrapy + Twitter archive."
3. "Weak supervision is noisy." — "Yes — that's why I dropped low-confidence labels and why human-labeling is the v0.2 priority."
