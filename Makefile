.PHONY: install scrape baseline finetune eval app test

PYTHON ?= python3
PYTHONPATH := .

install:
	pip install -r requirements.txt

scrape:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m src.ingest.scrape configs/sources.yml --out data/raw.parquet

baseline:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m src.eval.zero_shot_baseline data/seed_corpus.jsonl

finetune:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m src.train.finetune configs/lora.yml

eval:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m src.eval.run_eval data/test.parquet --predictions predictions/finetuned.parquet

app:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) app.py

test:
	PYTHONPATH=$(PYTHONPATH) pytest -q

# --- Hugging Face Spaces deploy ---
HF_USER ?= YousefZahran1
HF_SPACE ?= arabic-saudi-sentiment

deploy-hf:
	@echo "1. huggingface-cli login"
	@echo "2. Create Space at https://huggingface.co/new-space  (SDK=Gradio, hardware=CPU basic)"
	@echo "3. huggingface-cli upload --repo-type=space $(HF_USER)/$(HF_SPACE) . ."
	@echo "4. Optional: set Space secret HF_MODEL_ID after fine-tune to switch from zero-shot to fine-tuned."
