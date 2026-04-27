#!/usr/bin/env bash
set -euo pipefail
GITHUB_USER="YousefZahran1"
REPO_NAME="arabic-nlp-finetune"
DESCRIPTION="LoRA fine-tuning pipeline for Saudi-dialect Arabic sentiment, with corpus build, bootstrap-CI eval, and HF Hub deploy."

if [ ! -d ".git" ]; then git init -q; git checkout -b main; fi
git config user.email "youssefzahran.y@gmail.com"
git config user.name  "Youssef Ibrahim"

git add README.md LICENSE .gitignore requirements.txt configs/
git commit -q -m "Initial scaffold: README, LICENSE, configs" || true

git add src/__init__.py src/ingest/
git commit -q -m "Add RSS-based corpus scraper" || true

git add src/train/
git commit -q -m "Add LoRA fine-tuning entry point + runner stub" || true

git add src/eval/
git commit -q -m "Add eval with bootstrap confidence intervals" || true

git add tests/
git commit -q -m "Add unit tests for eval and config loader" || true

git add Dockerfile docs/ .github/workflows/
git commit -q -m "Add Dockerfile, docs, and CI" || true

if command -v gh >/dev/null 2>&1; then
  gh repo create "$GITHUB_USER/$REPO_NAME" --public --description "$DESCRIPTION" --source=. --remote=origin --push
else
  echo "Add remote and push:"
  echo "  git remote add origin https://github.com/$GITHUB_USER/$REPO_NAME.git"
  echo "  git push -u origin main"
fi
